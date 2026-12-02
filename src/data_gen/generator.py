"""Calibrated Nigerian Synthetic Transaction & Insider-Fraud Dataset Generator.

Uses the anonymized statistical distributions in `calibration_profile.json`
(extracted from real Nigerian bank statements) to simulate diverse Nigerian
account personas and inject realistic fraud scenarios—including the
PIN-known insider/family card theft scenario.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Realistic Nigerian cities/LGAs with approximate centroids (lat, lon)
NIGERIAN_LOCATIONS: list[tuple[str, str, float, float]] = [
    ("Lagos", "Ikeja", 6.6018, 3.3515),
    ("Lagos", "Alimosho", 6.6104, 3.2836),
    ("Lagos", "Oshodi-Isolo", 6.5569, 3.3292),
    ("Lagos", "Agege", 6.6180, 3.3209),
    ("Lagos", "Surulere", 6.4969, 3.3556),
    ("Lagos", "Eti-Osa", 6.4589, 3.6015),
    ("Lagos", "Kosofe", 6.5936, 3.3941),
    ("Lagos", "Ikorodu", 6.6194, 3.5105),
    ("Ogun", "Berger-Ogun", 6.6458, 3.3742),
    ("Ogun", "Sango-Ota", 6.6989, 3.2356),
    ("FCT", "Wuse", 9.0765, 7.4694),
    ("FCT", "Garki", 9.0319, 7.4828),
    ("FCT", "Kubwa", 9.1538, 7.3220),
    ("Oyo", "Ibadan-North", 7.4196, 3.9035),
    ("Rivers", "Port-Harcourt", 4.8156, 7.0498),
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two coordinates."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


@dataclass(frozen=True)
class PersonaConfig:
    name: str
    share: float
    daily_tx_rate: float
    channel_weights: dict[str, float]
    active_hour_range: tuple[int, int]  # typical start/end hour
    new_terminal_prob: float
    guardian_shield_prob: float
    amount_scale: float


PERSONAS: list[PersonaConfig] = [
    PersonaConfig(
        name="RETIREE_ELDERLY",
        share=0.20,
        daily_tx_rate=0.45,
        channel_weights={"ATM_WDL": 0.42, "POS_SPEND": 0.30, "TRANSFER_OUT": 0.18, "BILLS_AIRTIME": 0.10},
        active_hour_range=(8, 17),
        new_terminal_prob=0.04,
        guardian_shield_prob=0.65,
        amount_scale=1.10,
    ),
    PersonaConfig(
        name="SALARY_EARNER",
        share=0.35,
        daily_tx_rate=1.15,
        channel_weights={"ATM_WDL": 0.14, "POS_SPEND": 0.28, "TRANSFER_OUT": 0.40, "BILLS_AIRTIME": 0.18},
        active_hour_range=(7, 21),
        new_terminal_prob=0.12,
        guardian_shield_prob=0.15,
        amount_scale=1.25,
    ),
    PersonaConfig(
        name="POS_AGENT_TRADER",
        share=0.20,
        daily_tx_rate=2.10,
        channel_weights={"ATM_WDL": 0.08, "POS_SPEND": 0.36, "TRANSFER_OUT": 0.46, "BILLS_AIRTIME": 0.10},
        active_hour_range=(7, 21),
        new_terminal_prob=0.18,
        guardian_shield_prob=0.10,
        amount_scale=1.40,
    ),
    PersonaConfig(
        name="DIGITAL_WALLET_YOUTH",
        share=0.25,
        daily_tx_rate=1.55,
        channel_weights={"ATM_WDL": 0.05, "POS_SPEND": 0.15, "TRANSFER_OUT": 0.50, "BILLS_AIRTIME": 0.30},
        active_hour_range=(9, 22),
        new_terminal_prob=0.15,
        guardian_shield_prob=0.08,
        amount_scale=0.80,
    ),
]


class NigerianDatasetGenerator:
    """Generates calibrated Nigerian transactions + realistic insider & card fraud."""

    def __init__(self, calibration_path: Path, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.profile = json.loads(calibration_path.read_text(encoding="utf-8"))
        self.baseline = self.profile["combined_baseline"]
        self.amount_params = self._extract_amount_params()
        self.hourly_weights = self._extract_hourly_weights()
        self.dow_weights = self._extract_dow_weights()
        self.terminals_by_lga = self._build_terminal_catalog()

    def _extract_amount_params(self) -> dict[str, tuple[float, float, float, float]]:
        dist = self.baseline.get("amount_distributions_ngn", {})
        defaults = {
            "ATM_WDL": (8.5, 0.75, 1000.0, 40000.0),
            "POS_SPEND": (7.9, 1.10, 500.0, 120000.0),
            "TRANSFER_OUT": (8.1, 1.25, 500.0, 250000.0),
            "BILLS_AIRTIME": (6.3, 1.15, 100.0, 25000.0),
        }
        out: dict[str, tuple[float, float, float, float]] = {}
        for ch, dflt in defaults.items():
            if ch in dist and dist[ch].get("count", 0) >= 10:
                c = dist[ch]
                # Clamp log_std slightly so extreme outliers don't distort synthetic tails
                log_m = float(c["log_mean"])
                log_s = float(min(1.35, max(0.55, c["log_std"])))
                lo = max(100.0, float(c.get("p10", dflt[2])) * 0.5)
                hi = max(lo * 5.0, float(c.get("p95", dflt[3])) * 2.5)
                out[ch] = (log_m, log_s, lo, hi)
            else:
                out[ch] = dflt
        return out

    def _extract_hourly_weights(self) -> np.ndarray:
        raw = self.baseline.get("hourly_debit_weights")
        if raw and len(raw) == 24 and sum(raw) > 0:
            arr = np.asarray(raw, dtype=float)
            return arr / arr.sum()
        arr = np.array([0.005]*6 + [0.02, 0.03, 0.05, 0.07, 0.08, 0.08, 0.08, 0.08, 0.07, 0.06, 0.06, 0.07, 0.07, 0.07, 0.05, 0.03, 0.015, 0.005])
        return arr / arr.sum()

    def _extract_dow_weights(self) -> np.ndarray:
        raw = self.baseline.get("day_of_week_debit_weights")
        if raw and len(raw) == 7 and sum(raw) > 0:
            arr = np.asarray(raw, dtype=float)
            return arr / arr.sum()
        return np.ones(7) / 7.0

    def _build_terminal_catalog(self) -> dict[str, list[dict[str, Any]]]:
        catalog: dict[str, list[dict[str, Any]]] = {}
        for state, lga, lat, lon in NIGERIAN_LOCATIONS:
            terms = []
            for i in range(12):
                ch_type = "ATM" if i < 4 else "POS"
                terms.append(
                    {
                        "terminal_id": f"{lga[:3].upper()}_{ch_type}_{i+1:03d}",
                        "terminal_type": ch_type,
                        "state": state,
                        "lga": lga,
                        "lat": lat + float(self.rng.normal(0.0, 0.012)),
                        "lon": lon + float(self.rng.normal(0.0, 0.012)),
                    }
                )
            catalog[lga] = terms
        return catalog

    def _sample_amount(self, channel: str, scale: float = 1.0) -> float:
        log_m, log_s, lo, hi = self.amount_params[channel]
        val = float(np.exp(self.rng.normal(log_m, log_s)) * scale)
        val = float(np.clip(val, lo, hi))
        if channel == "ATM_WDL":
            # Nigerian ATMs dispense in 500 or 1000 Naira multiples
            val = max(1000.0, round(val / 1000.0) * 1000.0)
        elif channel in ("POS_SPEND", "TRANSFER_OUT"):
            val = round(val / 50.0) * 50.0
        else:
            val = round(val / 10.0) * 10.0
        return float(max(100.0, val))

    def _sample_hour_for_persona(self, persona: PersonaConfig) -> int:
        lo_h, hi_h = persona.active_hour_range
        w = self.hourly_weights.copy()
        mask = np.zeros(24, dtype=float)
        mask[lo_h : hi_h + 1] = 1.0
        # Allow tiny 3% spillover outside normal window
        w = w * (0.03 + 0.97 * mask)
        w = w / w.sum()
        return int(self.rng.choice(24, p=w))

    def generate(
        self,
        n_customers: int = 1200,
        n_days: int = 90,
        fraud_customer_rate: float = 0.14,
    ) -> pd.DataFrame:
        """Generate calibrated legitimate and fraudulent Nigerian transactions."""
        start_date = datetime(2026, 8, 1, 0, 0, 0)
        persona_probs = np.array([p.share for p in PERSONAS])
        persona_probs /= persona_probs.sum()

        rows: list[dict[str, Any]] = []
        tx_counter = 1

        for cust_idx in range(1, n_customers + 1):
            cust_id = f"NG_CUST_{cust_idx:05d}"
            persona: PersonaConfig = PERSONAS[int(self.rng.choice(len(PERSONAS), p=persona_probs))]

            home_loc = NIGERIAN_LOCATIONS[int(self.rng.integers(0, len(NIGERIAN_LOCATIONS)))]
            home_state, home_lga, home_lat, home_lon = home_loc

            # Pick 1-2 nearby same-state LGAs as frequent work/market LGAs
            same_state_lgas = [loc[1] for loc in NIGERIAN_LOCATIONS if loc[0] == home_state]
            freq_lgas = list({home_lga} | set(self.rng.choice(same_state_lgas, size=min(2, len(same_state_lgas)), replace=False)))

            # Customer's preferred regular terminals (ATM & POS)
            candidate_terms = [t for lga in freq_lgas for t in self.terminals_by_lga[lga]]
            pref_count = 3 if persona.name == "RETIREE_ELDERLY" else 5
            pref_terms = [candidate_terms[i] for i in self.rng.choice(len(candidate_terms), size=min(pref_count, len(candidate_terms)), replace=False)]

            guardian_shield = int(self.rng.random() < persona.guardian_shield_prob)
            cust_scale = persona.amount_scale * float(self.rng.uniform(0.75, 1.35))
            channels = list(persona.channel_weights.keys())
            ch_probs = np.array(list(persona.channel_weights.values()), dtype=float)
            ch_probs /= ch_probs.sum()

            # 1) Generate legitimate baseline activity across n_days
            for day_offset in range(n_days):
                day_dt = start_date + timedelta(days=day_offset)
                dow_mult = float(self.dow_weights[day_dt.weekday()] * 7.0)
                # End-of-month payday boost (25th-30th)
                payday_mult = 1.35 if 25 <= day_dt.day <= 30 else 1.0
                expected_n = persona.daily_tx_rate * dow_mult * payday_mult
                n_today = int(self.rng.poisson(expected_n))

                for _ in range(n_today):
                    ch = str(self.rng.choice(channels, p=ch_probs))
                    hr = self._sample_hour_for_persona(persona)
                    minute = int(self.rng.integers(0, 60))
                    sec = int(self.rng.integers(0, 60))
                    ts = day_dt + timedelta(hours=hr, minutes=minute, seconds=sec)
                    amt = self._sample_amount(ch, scale=cust_scale)

                    if ch in ("ATM_WDL", "POS_SPEND"):
                        is_new_term = int(self.rng.random() < persona.new_terminal_prob)
                        if is_new_term:
                            target_lga = str(self.rng.choice(same_state_lgas))
                            term = self.terminals_by_lga[target_lga][int(self.rng.integers(0, 12))]
                        else:
                            term = pref_terms[int(self.rng.integers(0, len(pref_terms)))]
                    else:
                        # Mobile/USSD transfer initiated near home/frequent LGA
                        lga_pick = str(self.rng.choice(freq_lgas))
                        term = self.terminals_by_lga[lga_pick][int(self.rng.integers(0, 12))]
                        is_new_term = 0

                    dist_home = haversine_km(home_lat, home_lon, term["lat"], term["lon"])
                    is_new_lga = int(term["lga"] not in freq_lgas)

                    # Phone GPS telemetry: owner carries phone (0.01-0.35 km), 8% missing (no data/feature phone)
                    gps_avail = int(self.rng.random() > 0.08)
                    phone_dist = float(self.rng.uniform(0.01, 0.35)) if gps_avail else -1.0

                    rows.append(
                        {
                            "tx_id": f"TX_{tx_counter:07d}",
                            "customer_id": cust_id,
                            "persona": persona.name,
                            "timestamp": ts,
                            "channel": ch,
                            "amount_ngn": amt,
                            "pin_valid": 1,
                            "terminal_id": term["terminal_id"],
                            "terminal_lga": term["lga"],
                            "terminal_state": term["state"],
                            "terminal_lat": round(term["lat"], 5),
                            "terminal_lon": round(term["lon"], 5),
                            "home_lga": home_lga,
                            "distance_from_home_km": round(dist_home, 3),
                            "is_new_terminal": is_new_term,
                            "is_new_lga": is_new_lga,
                            "phone_gps_available": gps_avail,
                            "phone_terminal_distance_km": round(phone_dist, 3) if gps_avail else -1.0,
                            "guardian_shield_enabled": guardian_shield,
                            "is_fraud": 0,
                            "fraud_type": "NONE",
                        }
                    )
                    tx_counter += 1

            # 2) Inject realistic attack episode for selected victims (after day 21 so baseline exists)
            if self.rng.random() < fraud_customer_rate:
                attack_day = int(self.rng.integers(25, n_days - 2))
                attack_roll = self.rng.random()

                if attack_roll < 0.60:
                    # SCENARIO A: PIN-KNOWN INSIDER / FAMILY CARD THEFT (same state/nearby LGA, valid PIN!)
                    fraud_type = "PIN_KNOWN_INSIDER_THEFT"
                    # Attacker picks an unfamiliar terminal in the same state (2-18 km away)
                    other_lgas = [l for l in same_state_lgas if l != home_lga] or same_state_lgas
                    atk_lga = str(self.rng.choice(other_lgas))
                    atk_term = self.terminals_by_lga[atk_lga][int(self.rng.integers(0, 12))]

                    # Unusual hour relative to retiree/salary baseline (early morning or evening)
                    atk_hr = int(self.rng.choice([5, 6, 7, 19, 20, 21, 22]))
                    base_ts = start_date + timedelta(days=attack_day, hours=atk_hr, minutes=int(self.rng.integers(0, 50)))
                    burst_len = int(self.rng.integers(2, 5))

                    for b in range(burst_len):
                        ts = base_ts + timedelta(minutes=b * int(self.rng.integers(4, 14)))
                        ch = str(self.rng.choice(["ATM_WDL", "POS_SPEND"], p=[0.45, 0.55]))
                        amt = float(round(self._sample_amount(ch, scale=cust_scale) * self.rng.uniform(2.2, 5.5) / 1000.0) * 1000.0)
                        amt = float(np.clip(amt, 10000.0, 150000.0))

                        dist_home = haversine_km(home_lat, home_lon, atk_term["lat"], atk_term["lon"])
                        # Owner's phone remained at home (or feature-phone GPS missing 15% of time)
                        gps_avail = int(self.rng.random() > 0.15)
                        phone_dist = max(1.2, dist_home + float(self.rng.normal(0.0, 0.8))) if gps_avail else -1.0

                        rows.append(
                            {
                                "tx_id": f"TX_{tx_counter:07d}",
                                "customer_id": cust_id,
                                "persona": persona.name,
                                "timestamp": ts,
                                "channel": ch,
                                "amount_ngn": amt,
                                "pin_valid": 1,
                                "terminal_id": atk_term["terminal_id"],
                                "terminal_lga": atk_term["lga"],
                                "terminal_state": atk_term["state"],
                                "terminal_lat": round(atk_term["lat"], 5),
                                "terminal_lon": round(atk_term["lon"], 5),
                                "home_lga": home_lga,
                                "distance_from_home_km": round(dist_home, 3),
                                "is_new_terminal": 1,
                                "is_new_lga": int(atk_term["lga"] not in freq_lgas),
                                "phone_gps_available": gps_avail,
                                "phone_terminal_distance_km": round(phone_dist, 3) if gps_avail else -1.0,
                                "guardian_shield_enabled": guardian_shield,
                                "is_fraud": 1,
                                "fraud_type": fraud_type,
                            }
                        )
                        tx_counter += 1

                elif attack_roll < 0.85:
                    # SCENARIO B: CARD SKIMMING / IMPOSSIBLE TRAVEL (out-of-state clone)
                    fraud_type = "CARD_SKIMMING_CLONE"
                    far_locs = [loc for loc in NIGERIAN_LOCATIONS if loc[0] != home_state]
                    far_lga = far_locs[int(self.rng.integers(0, len(far_locs)))][1]
                    atk_term = self.terminals_by_lga[far_lga][int(self.rng.integers(0, 12))]
                    base_ts = start_date + timedelta(days=attack_day, hours=int(self.rng.integers(8, 22)), minutes=int(self.rng.integers(0, 55)))
                    for b in range(int(self.rng.integers(1, 4))):
                        ts = base_ts + timedelta(minutes=b * int(self.rng.integers(3, 12)))
                        ch = str(self.rng.choice(["ATM_WDL", "POS_SPEND"]))
                        amt = float(round(self.rng.uniform(20000.0, 100000.0) / 1000.0) * 1000.0)
                        dist_home = haversine_km(home_lat, home_lon, atk_term["lat"], atk_term["lon"])
                        gps_avail = int(self.rng.random() > 0.12)
                        phone_dist = max(25.0, dist_home + float(self.rng.normal(0.0, 3.0))) if gps_avail else -1.0

                        rows.append(
                            {
                                "tx_id": f"TX_{tx_counter:07d}",
                                "customer_id": cust_id,
                                "persona": persona.name,
                                "timestamp": ts,
                                "channel": ch,
                                "amount_ngn": amt,
                                "pin_valid": 1,
                                "terminal_id": atk_term["terminal_id"],
                                "terminal_lga": atk_term["lga"],
                                "terminal_state": atk_term["state"],
                                "terminal_lat": round(atk_term["lat"], 5),
                                "terminal_lon": round(atk_term["lon"], 5),
                                "home_lga": home_lga,
                                "distance_from_home_km": round(dist_home, 3),
                                "is_new_terminal": 1,
                                "is_new_lga": 1,
                                "phone_gps_available": gps_avail,
                                "phone_terminal_distance_km": round(phone_dist, 3) if gps_avail else -1.0,
                                "guardian_shield_enabled": guardian_shield,
                                "is_fraud": 1,
                                "fraud_type": fraud_type,
                            }
                        )
                        tx_counter += 1

                else:
                    # SCENARIO C: LATE-NIGHT DRAIN / SMURFING (00:00-04:45 AM)
                    fraud_type = "NIGHT_DRAIN_SMURFING"
                    atk_lga = str(self.rng.choice(same_state_lgas))
                    atk_term = self.terminals_by_lga[atk_lga][int(self.rng.integers(0, 12))]
                    base_ts = start_date + timedelta(days=attack_day, hours=int(self.rng.integers(0, 5)), minutes=int(self.rng.integers(0, 50)))
                    for b in range(int(self.rng.integers(2, 5))):
                        ts = base_ts + timedelta(minutes=b * int(self.rng.integers(2, 9)))
                        ch = str(self.rng.choice(["ATM_WDL", "POS_SPEND", "TRANSFER_OUT"], p=[0.4, 0.4, 0.2]))
                        amt = float(round(self.rng.uniform(15000.0, 95000.0) / 1000.0) * 1000.0)
                        dist_home = haversine_km(home_lat, home_lon, atk_term["lat"], atk_term["lon"])
                        gps_avail = int(self.rng.random() > 0.15)
                        phone_dist = max(0.8, dist_home) if gps_avail else -1.0

                        rows.append(
                            {
                                "tx_id": f"TX_{tx_counter:07d}",
                                "customer_id": cust_id,
                                "persona": persona.name,
                                "timestamp": ts,
                                "channel": ch,
                                "amount_ngn": amt,
                                "pin_valid": 1,
                                "terminal_id": atk_term["terminal_id"],
                                "terminal_lga": atk_term["lga"],
                                "terminal_state": atk_term["state"],
                                "terminal_lat": round(atk_term["lat"], 5),
                                "terminal_lon": round(atk_term["lon"], 5),
                                "home_lga": home_lga,
                                "distance_from_home_km": round(dist_home, 3),
                                "is_new_terminal": 1,
                                "is_new_lga": int(atk_term["lga"] not in freq_lgas),
                                "phone_gps_available": gps_avail,
                                "phone_terminal_distance_km": round(phone_dist, 3) if gps_avail else -1.0,
                                "guardian_shield_enabled": guardian_shield,
                                "is_fraud": 1,
                                "fraud_type": fraud_type,
                            }
                        )
                        tx_counter += 1

        df = pd.DataFrame(rows).sort_values(["timestamp", "customer_id"]).reset_index(drop=True)
        # Re-number tx_id chronologically
        df["tx_id"] = [f"TX_{i:07d}" for i in range(1, len(df) + 1)]
        return df
