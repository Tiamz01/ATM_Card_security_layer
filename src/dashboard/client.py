"""Dual-mode backend client for the Streamlit UI (Live FastAPI HTTP or Embedded Scorer)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

from src.api.schemas import AuthorizationRequest, ChallengeResolutionRequest
from src.api.scorer import RealTimeFraudScorer
from src.api.state_store import InMemoryStateStore


NIGERIAN_TERMINAL_PRESETS: dict[str, dict[str, Any]] = {
    "IKE_ATM_001 (Ikeja, Lagos)": {
        "terminal_id": "IKE_ATM_001",
        "terminal_lga": "Ikeja",
        "terminal_state": "Lagos",
        "terminal_lat": 6.6018,
        "terminal_lon": 3.3515,
        "dist_home": 0.8,
    },
    "OSH_POS_007 (Oshodi-Isolo, Lagos)": {
        "terminal_id": "OSH_POS_007",
        "terminal_lga": "Oshodi-Isolo",
        "terminal_state": "Lagos",
        "terminal_lat": 6.5569,
        "terminal_lon": 3.3292,
        "dist_home": 7.5,
    },
    "AGE_ATM_002 (Agege, Lagos)": {
        "terminal_id": "AGE_ATM_002",
        "terminal_lga": "Agege",
        "terminal_state": "Lagos",
        "terminal_lat": 6.6180,
        "terminal_lon": 3.3209,
        "dist_home": 4.2,
    },
    "ETI_POS_009 (Lekki / Eti-Osa, Lagos)": {
        "terminal_id": "ETI_POS_009",
        "terminal_lga": "Eti-Osa",
        "terminal_state": "Lagos",
        "terminal_lat": 6.4589,
        "terminal_lon": 3.6015,
        "dist_home": 31.8,
    },
    "WUS_ATM_003 (Wuse, Abuja FCT)": {
        "terminal_id": "WUS_ATM_003",
        "terminal_lga": "Wuse",
        "terminal_state": "FCT",
        "terminal_lat": 9.0765,
        "terminal_lon": 7.4694,
        "dist_home": 530.0,
    },
}


class SentinelClient:
    """Talks to a running FastAPI server when reachable, or scores in-process seamlessly."""

    def __init__(self, api_url: str | None = None, bundle_path: Path | None = None) -> None:
        self.api_url = (api_url or "").rstrip("/")
        self.bundle_path = bundle_path or Path("artifacts/models/sentinel_bundle.joblib")
        self._embedded_scorer: RealTimeFraudScorer | None = None
        self.mode = "embedded"

        if self.api_url:
            try:
                r = requests.get(f"{self.api_url}/health", timeout=1.5)
                if r.status_code == 200:
                    self.mode = "api"
                    return
            except Exception:
                pass

        self._embedded_scorer = RealTimeFraudScorer(
            bundle_path=self.bundle_path,
            state_store=InMemoryStateStore(),
        )

    def health(self) -> dict[str, Any]:
        if self.mode == "api":
            return requests.get(f"{self.api_url}/health", timeout=3.0).json()
        assert self._embedded_scorer is not None
        return {
            "status": "ok",
            "model_version": self._embedded_scorer.model_version,
            "thresholds": {
                "t_challenge": self._embedded_scorer.t_challenge,
                "t_decline": self._embedded_scorer.t_decline,
            },
            "state_store": self._embedded_scorer.store.ping(),
        }

    def authorize(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.mode == "api":
            r = requests.post(f"{self.api_url}/v1/authorize", json=payload, timeout=5.0)
            r.raise_for_status()
            return r.json()
        assert self._embedded_scorer is not None
        req = AuthorizationRequest(**payload)
        return self._embedded_scorer.authorize(req).model_dump(mode="json")

    def respond_challenge(self, challenge_id: str, action: str, method: str) -> dict[str, Any]:
        body = {
            "challenge_id": challenge_id,
            "action": action,
            "verification_method": method,
        }
        if self.mode == "api":
            r = requests.post(f"{self.api_url}/v1/challenge/respond", json=body, timeout=5.0)
            r.raise_for_status()
            return r.json()
        assert self._embedded_scorer is not None
        res = self._embedded_scorer.resolve_challenge(ChallengeResolutionRequest(**body))
        if res is None:
            raise ValueError("Challenge ID not found or expired.")
        return res.model_dump(mode="json")

    def customer_state(self, customer_id: str) -> dict[str, Any]:
        if self.mode == "api":
            r = requests.get(f"{self.api_url}/v1/customers/{customer_id}/state", timeout=3.0)
            r.raise_for_status()
            return r.json()
        assert self._embedded_scorer is not None
        return self._embedded_scorer.get_customer_snapshot(customer_id).model_dump(mode="json")

    def unfreeze(self, customer_id: str) -> dict[str, Any]:
        if self.mode == "api":
            r = requests.post(f"{self.api_url}/v1/customers/{customer_id}/unfreeze", timeout=3.0)
            r.raise_for_status()
            return r.json()
        assert self._embedded_scorer is not None
        self._embedded_scorer.store.set_card_frozen(customer_id, False)
        return {"customer_id": customer_id, "card_frozen": False}

    def seed_retiree_baseline(self, customer_id: str, count: int = 5) -> list[dict[str, Any]]:
        """Send spaced legitimate daytime ATM withdrawals so recruiters can demo immediately."""
        base = datetime(2026, 11, 20, 11, 0, tzinfo=timezone.utc)
        results = []
        for i in range(count):
            payload = {
                "customer_id": customer_id,
                "persona": "RETIREE_ELDERLY",
                "channel": "ATM_WDL",
                "amount_ngn": 5000.0 if i % 2 == 0 else 10000.0,
                "pin_valid": True,
                "terminal_id": "IKE_ATM_001",
                "terminal_lga": "Ikeja",
                "terminal_state": "Lagos",
                "terminal_lat": 6.6018,
                "terminal_lon": 3.3515,
                "home_lga": "Ikeja",
                "distance_from_home_km": 0.8,
                "phone_gps_available": True,
                "phone_terminal_distance_km": 0.05,
                "guardian_shield_enabled": True,
                "timestamp": (base + timedelta(days=i * 2)).isoformat(),
            }
            results.append(self.authorize(payload))
        return results
