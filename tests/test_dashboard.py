"""Tests for Phase 4 dashboard backend client (embedded & preset flows)."""

from __future__ import annotations

from pathlib import Path

from src.dashboard.client import SentinelClient


def test_dashboard_client_embedded_end_to_end() -> None:
    client = SentinelClient(
        api_url="http://127.0.0.1:59999",  # unreachable -> falls back cleanly to embedded scorer
        bundle_path=Path("artifacts/models/sentinel_bundle.joblib"),
    )
    assert client.mode == "embedded"
    assert client.health()["status"] == "ok"

    cid = "DASH_PAPA_001"
    seeded = client.seed_retiree_baseline(cid, count=5)
    assert len(seeded) == 5
    assert all(r["decision"] == "APPROVE" for r in seeded)

    # Moderate anomaly -> STEP_UP_CHALLENGE (ISO 65)
    atk = client.authorize(
        {
            "customer_id": cid,
            "persona": "RETIREE_ELDERLY",
            "channel": "POS_SPEND",
            "amount_ngn": 25000.0,
            "pin_valid": True,
            "terminal_id": "OSH_POS_007",
            "terminal_lga": "Oshodi-Isolo",
            "terminal_state": "Lagos",
            "terminal_lat": 6.5569,
            "terminal_lon": 3.3292,
            "home_lga": "Ikeja",
            "distance_from_home_km": 7.5,
            "phone_gps_available": True,
            "phone_terminal_distance_km": 1.2,
            "guardian_shield_enabled": True,
            "timestamp": "2026-12-02T14:00:00Z",
        }
    )
    assert atk["decision"] == "STEP_UP_CHALLENGE"
    assert atk["iso8583_code"] == "65"
    assert atk["challenge_id"] is not None

    # Owner blocks card via USSD -> card freezes
    res = client.respond_challenge(atk["challenge_id"], "BLOCK_CARD", "USSD_CALLBACK")
    assert res["card_frozen"] is True
    assert client.customer_state(cid)["card_frozen"] is True

    # Unfreeze restores access
    assert client.unfreeze(cid)["card_frozen"] is False
