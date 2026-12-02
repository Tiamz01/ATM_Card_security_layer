"""Chronological, leakage-free behavioral & velocity feature engineering."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data_gen.generator import haversine_km

FEATURE_COLUMNS: list[str] = [
    "log_amount",
    "amount_vs_user_median_ratio",
    "amount_zscore_user",
    "tx_count_15m",
    "tx_count_1h",
    "tx_count_24h",
    "amount_sum_1h",
    "amount_sum_24h",
    "minutes_since_last_tx",
    "implied_travel_speed_kmh",
    "hour_sin",
    "hour_cos",
    "hour_deviation_from_user_mean",
    "is_night_window",
    "is_card_present",
    "channel_shift_to_card",
    "is_new_terminal",
    "is_new_lga",
    "distance_from_home_km",
    "phone_gps_available",
    "phone_terminal_distance_km",
    "guardian_shield_enabled",
    "is_retiree_persona",
]

HUMAN_REASON_MAP: dict[str, str] = {
    "phone_terminal_distance_km": "Owner phone location differs from ATM/POS terminal",
    "phone_gps_available": "Owner phone telemetry unavailable at transaction time",
    "amount_vs_user_median_ratio": "Amount is elevated compared to customer's historical median",
    "amount_zscore_user": "Amount deviates strongly from customer's normal spending spread",
    "log_amount": "High Naira transaction value",
    "tx_count_15m": "Multiple rapid transactions within 15 minutes",
    "tx_count_1h": "High transaction burst count within 1 hour",
    "tx_count_24h": "Elevated 24-hour transaction frequency",
    "amount_sum_1h": "High cumulative Naira outflow in the last 1 hour",
    "amount_sum_24h": "High cumulative Naira outflow in the last 24 hours",
    "minutes_since_last_tx": "Very short gap since previous transaction",
    "implied_travel_speed_kmh": "Rapid geographic shift between terminals",
    "hour_deviation_from_user_mean": "Unusual time of day for this customer",
    "is_night_window": "Late-night / early-morning transaction window (00:00-05:59)",
    "is_new_terminal": "First-time / unfamiliar ATM or POS terminal",
    "is_new_lga": "Transaction outside customer's usual LGA",
    "distance_from_home_km": "Terminal distance from customer's home LGA",
    "channel_shift_to_card": "Unusual shift toward ATM/POS card channel",
    "guardian_shield_enabled": "Account has Guardian Shield high-sensitivity protection enabled",
    "is_retiree_persona": "Protected senior/retiree behavioral profile",
    "iso_anomaly_score": "Multi-dimensional behavioral anomaly (Isolation Forest)",
}


def _circular_hour_diff(h1: float, h2: float) -> float:
    diff = abs(h1 - h2) % 24.0
    return min(diff, 24.0 - diff)


@dataclass
class CustomerRollingState:
    """Streaming per-customer state shared between batch training and Phase 3 real-time scoring."""

    prior_amounts: list[float]
    prior_hours_sin: float
    prior_hours_cos: float
    prior_count: int
    prior_card_count: int
    last_ts_sec: float | None
    last_lat: float | None
    last_lon: float | None
    window_15m: deque[tuple[float, float]]
    window_1h: deque[tuple[float, float]]
    window_24h: deque[tuple[float, float]]
    seen_terminals: set[str]
    seen_lgas: set[str]

    @classmethod
    def empty(cls) -> "CustomerRollingState":
        return cls(
            prior_amounts=[],
            prior_hours_sin=0.0,
            prior_hours_cos=0.0,
            prior_count=0,
            prior_card_count=0,
            last_ts_sec=None,
            last_lat=None,
            last_lon=None,
            window_15m=deque(),
            window_1h=deque(),
            window_24h=deque(),
            seen_terminals=set(),
            seen_lgas=set(),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize rolling state to JSON-safe dictionary for Redis persistence."""
        return {
            "prior_amounts": self.prior_amounts[-120:],
            "prior_hours_sin": self.prior_hours_sin,
            "prior_hours_cos": self.prior_hours_cos,
            "prior_count": self.prior_count,
            "prior_card_count": self.prior_card_count,
            "last_ts_sec": self.last_ts_sec,
            "last_lat": self.last_lat,
            "last_lon": self.last_lon,
            "window_15m": list(self.window_15m),
            "window_1h": list(self.window_1h),
            "window_24h": list(self.window_24h),
            "seen_terminals": sorted(self.seen_terminals),
            "seen_lgas": sorted(self.seen_lgas),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CustomerRollingState":
        """Restore rolling state from Redis JSON dictionary."""
        return cls(
            prior_amounts=[float(x) for x in data.get("prior_amounts", [])],
            prior_hours_sin=float(data.get("prior_hours_sin", 0.0)),
            prior_hours_cos=float(data.get("prior_hours_cos", 0.0)),
            prior_count=int(data.get("prior_count", 0)),
            prior_card_count=int(data.get("prior_card_count", 0)),
            last_ts_sec=float(data["last_ts_sec"]) if data.get("last_ts_sec") is not None else None,
            last_lat=float(data["last_lat"]) if data.get("last_lat") is not None else None,
            last_lon=float(data["last_lon"]) if data.get("last_lon") is not None else None,
            window_15m=deque((float(t), float(a)) for t, a in data.get("window_15m", [])),
            window_1h=deque((float(t), float(a)) for t, a in data.get("window_1h", [])),
            window_24h=deque((float(t), float(a)) for t, a in data.get("window_24h", [])),
            seen_terminals=set(data.get("seen_terminals", [])),
            seen_lgas=set(data.get("seen_lgas", [])),
        )

    def _evict(self, now_sec: float) -> None:
        while self.window_15m and now_sec - self.window_15m[0][0] > 900.0:
            self.window_15m.popleft()
        while self.window_1h and now_sec - self.window_1h[0][0] > 3600.0:
            self.window_1h.popleft()
        while self.window_24h and now_sec - self.window_24h[0][0] > 86400.0:
            self.window_24h.popleft()

    def compute_features(self, tx: dict[str, Any]) -> dict[str, float]:
        """Compute strictly causal (prior-only) features for a single incoming transaction."""
        ts_sec = float(tx["ts_sec"])
        amt = float(tx["amount_ngn"])
        hour = float(tx["hour_float"])
        lat = float(tx["terminal_lat"])
        lon = float(tx["terminal_lon"])
        channel = str(tx["channel"])
        is_card = 1.0 if channel in ("ATM_WDL", "POS_SPEND") else 0.0

        self._evict(ts_sec)

        if self.prior_count > 0:
            arr = self.prior_amounts
            # Fast median/mean/std on bounded history (last 120 tx)
            recent = arr[-120:]
            med_amt = float(np.median(recent))
            mean_amt = float(np.mean(recent))
            std_amt = float(np.std(recent)) if len(recent) > 1 else max(1000.0, med_amt * 0.5)

            mean_angle = math.atan2(self.prior_hours_sin, self.prior_hours_cos)
            mean_hour = (mean_angle * 24.0 / (2.0 * math.pi)) % 24.0
            hour_dev = _circular_hour_diff(hour, mean_hour)
            card_share = self.prior_card_count / self.prior_count
            channel_shift = 1.0 if (is_card == 1.0 and self.prior_count >= 5 and card_share < 0.25) else 0.0
        else:
            med_amt = amt
            mean_amt = amt
            std_amt = max(1000.0, amt * 0.5)
            hour_dev = 0.0
            channel_shift = 0.0

        amt_ratio = amt / max(med_amt, 500.0)
        amt_z = (amt - mean_amt) / max(std_amt, 1000.0)

        if self.last_ts_sec is not None:
            mins_since = min(10080.0, max(0.0, (ts_sec - self.last_ts_sec) / 60.0))
            if self.last_lat is not None and self.last_lon is not None:
                dist_prev = haversine_km(self.last_lat, self.last_lon, lat, lon)
                speed_kmh = min(1200.0, dist_prev / max(mins_since / 60.0, 0.05))
            else:
                speed_kmh = 0.0
        else:
            mins_since = 10080.0
            speed_kmh = 0.0

        hr_rad = 2.0 * math.pi * hour / 24.0
        is_new_term = float(tx.get("is_new_terminal", 1 if str(tx["terminal_id"]) not in self.seen_terminals else 0))
        is_new_lga = float(tx.get("is_new_lga", 1 if str(tx["terminal_lga"]) not in self.seen_lgas else 0))

        return {
            "log_amount": math.log1p(max(0.0, amt)),
            "amount_vs_user_median_ratio": float(min(50.0, amt_ratio)),
            "amount_zscore_user": float(np.clip(amt_z, -5.0, 25.0)),
            "tx_count_15m": float(len(self.window_15m)),
            "tx_count_1h": float(len(self.window_1h)),
            "tx_count_24h": float(len(self.window_24h)),
            "amount_sum_1h": float(sum(x[1] for x in self.window_1h)),
            "amount_sum_24h": float(sum(x[1] for x in self.window_24h)),
            "minutes_since_last_tx": float(mins_since),
            "implied_travel_speed_kmh": float(speed_kmh),
            "hour_sin": math.sin(hr_rad),
            "hour_cos": math.cos(hr_rad),
            "hour_deviation_from_user_mean": float(hour_dev),
            "is_night_window": 1.0 if 0.0 <= hour < 6.0 else 0.0,
            "is_card_present": is_card,
            "channel_shift_to_card": channel_shift,
            "is_new_terminal": is_new_term,
            "is_new_lga": is_new_lga,
            "distance_from_home_km": float(tx["distance_from_home_km"]),
            "phone_gps_available": float(tx["phone_gps_available"]),
            "phone_terminal_distance_km": float(tx["phone_terminal_distance_km"]),
            "guardian_shield_enabled": float(tx["guardian_shield_enabled"]),
            "is_retiree_persona": 1.0 if str(tx.get("persona", "")) == "RETIREE_ELDERLY" else 0.0,
        }

    def update(self, tx: dict[str, Any]) -> None:
        """Commit transaction into customer's historical state AFTER feature extraction."""
        ts_sec = float(tx["ts_sec"])
        amt = float(tx["amount_ngn"])
        hour = float(tx["hour_float"])
        hr_rad = 2.0 * math.pi * hour / 24.0

        self.prior_amounts.append(amt)
        self.prior_hours_sin += math.sin(hr_rad)
        self.prior_hours_cos += math.cos(hr_rad)
        self.prior_count += 1
        if str(tx["channel"]) in ("ATM_WDL", "POS_SPEND"):
            self.prior_card_count += 1

        self.last_ts_sec = ts_sec
        self.last_lat = float(tx["terminal_lat"])
        self.last_lon = float(tx["terminal_lon"])

        self.window_15m.append((ts_sec, amt))
        self.window_1h.append((ts_sec, amt))
        self.window_24h.append((ts_sec, amt))
        self.seen_terminals.add(str(tx["terminal_id"]))
        self.seen_lgas.add(str(tx["terminal_lga"]))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly chronological causal behavioral features for the full dataset."""
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values(["timestamp", "customer_id", "tx_id"]).reset_index(drop=True)

    work["ts_sec"] = (work["timestamp"] - pd.Timestamp("1970-01-01")).dt.total_seconds()
    work["hour_float"] = work["timestamp"].dt.hour + work["timestamp"].dt.minute / 60.0

    states: dict[str, CustomerRollingState] = {}
    feat_rows: list[dict[str, float]] = []

    records = work.to_dict(orient="records")
    for row in records:
        cid = str(row["customer_id"])
        st = states.get(cid)
        if st is None:
            st = CustomerRollingState.empty()
            states[cid] = st
        feat_rows.append(st.compute_features(row))
        st.update(row)

    feat_df = pd.DataFrame(feat_rows, index=work.index)
    # Replace overlapping raw columns with causal engineered versions so column names stay unique
    work = work.drop(columns=[c for c in feat_df.columns if c in work.columns])
    return pd.concat([work, feat_df], axis=1)
