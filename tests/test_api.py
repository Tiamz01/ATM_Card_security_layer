"""Integration tests for Phase 3 FastAPI + StateStore scoring gateway."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app


def _retiree_payload(
    customer_id: str,
    ts: datetime,
    amount: float = 10000.0,
    terminal_id: str = "IKE_ATM_001",
    terminal_lga: str = "Ikeja",
    lat: float = 6.6018,
    lon: float = 3.3515,
    dist_home: float = 0.8,
    phone_dist: float = 0.05,
    channel: str = "ATM_WDL",
    pin_valid: bool = True,
    guardian: bool = True,
) -> dict:
    return {
        "customer_id": customer_id,
        "persona": "RETIREE_ELDERLY",
        "channel": channel,
        "amount_ngn": amount,
        "pin_valid": pin_valid,
        "terminal_id": terminal_id,
        "terminal_lga": terminal_lga,
        "terminal_state": "Lagos",
        "terminal_lat": lat,
        "terminal_lon": lon,
        "home_lga": "Ikeja",
        "distance_from_home_km": dist_home,
        "phone_gps_available": phone_dist >= 0,
        "phone_terminal_distance_km": phone_dist,
        "guardian_shield_enabled": guardian,
        "timestamp": ts.isoformat(),
    }


def test_health_and_invalid_pin() -> None:
    app = create_app(bundle_path=Path("artifacts/models/sentinel_bundle.joblib"), redis_url="")
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["state_store"]["backend"] == "memory"

        ts = datetime(2026, 9, 1, 11, 0, tzinfo=timezone.utc)
        resp = client.post("/v1/authorize", json=_retiree_payload("CUST_PIN_TEST", ts, pin_valid=False))
        assert resp.status_code == 200
        data = resp.json()
        assert data["decision"] == "DECLINE"
        assert data["iso8583_code"] == "55"


def test_legit_baseline_then_stolen_card_and_challenge_freeze() -> None:
    app = create_app(bundle_path=Path("artifacts/models/sentinel_bundle.joblib"), redis_url="")
    with TestClient(app) as client:
        cid = "PAPA_EMEKA_001"
        base_ts = datetime(2026, 9, 1, 11, 0, tzinfo=timezone.utc)

        # Build 6 normal daytime withdrawals
        for i in range(6):
            r = client.post(
                "/v1/authorize",
                json=_retiree_payload(cid, base_ts + timedelta(days=i * 2), amount=5000.0 if i % 2 == 0 else 10000.0),
            )
            assert r.status_code == 200
            d = r.json()
            assert d["decision"] == "APPROVE"
            assert d["iso8583_code"] == "00"
            assert d["latency_ms"] < 250.0

        # Check state persisted
        st = client.get(f"/v1/customers/{cid}/state")
        assert st.status_code == 200
        assert st.json()["prior_tx_count"] == 6

        # Stolen card + valid PIN triggers STEP_UP_CHALLENGE or DECLINE with SHAP reasons
        attack_ts = base_ts + timedelta(days=13, hours=10)
        atk_resp = client.post(
            "/v1/authorize",
            json=_retiree_payload(
                cid,
                attack_ts,
                amount=35000.0,
                terminal_id="OSH_POS_007",
                terminal_lga="Oshodi-Isolo",
                lat=6.5569,
                lon=3.3292,
                dist_home=7.5,
                phone_dist=3.5,
                channel="POS_SPEND",
            ),
        )
        assert atk_resp.status_code == 200
        atk = atk_resp.json()
        assert atk["decision"] in ("STEP_UP_CHALLENGE", "DECLINE")
        assert atk["iso8583_code"] in ("65", "59")
        assert len(atk["reasons"]) >= 1


def test_step_up_challenge_approve_and_block_lifecycle() -> None:
    app = create_app(bundle_path=Path("artifacts/models/sentinel_bundle.joblib"), redis_url="")
    with TestClient(app) as client:
        # Force a clean Step-Up Challenge window on the scorer to deterministically test challenge APIs
        app.state.scorer.t_challenge = 0.05
        app.state.scorer.t_decline = 1.01

        cid = "PAPA_CHALLENGE_TEST"
        base_ts = datetime(2026, 9, 1, 11, 0, tzinfo=timezone.utc)
        for i in range(4):
            client.post("/v1/authorize", json=_retiree_payload(cid, base_ts + timedelta(days=i)))

        # Unfamiliar terminal + distant phone triggers STEP_UP_CHALLENGE ("65")
        r1 = client.post(
            "/v1/authorize",
            json=_retiree_payload(
                cid,
                base_ts + timedelta(days=5, hours=9),
                amount=50000.0,
                terminal_id="OSH_POS_007",
                terminal_lga="Oshodi-Isolo",
                lat=6.5569,
                lon=3.3292,
                dist_home=7.5,
                phone_dist=6.0,
                channel="POS_SPEND",
            ),
        ).json()
        assert r1["decision"] == "STEP_UP_CHALLENGE"
        assert r1["iso8583_code"] == "65"
        assert "GUARDIAN_ALERT" in r1["challenge_channels"]

        # 1) Owner approves via App Biometrics -> ISO 00
        res_ok = client.post(
            "/v1/challenge/respond",
            json={"challenge_id": r1["challenge_id"], "action": "APPROVE", "verification_method": "APP_BIOMETRIC_PUSH"},
        )
        assert res_ok.status_code == 200
        assert res_ok.json()["iso8583_code"] == "00"

        # 2) Another alert -> owner blocks card via USSD -> freezes card ("59")
        r2 = client.post(
            "/v1/authorize",
            json=_retiree_payload(
                cid,
                base_ts + timedelta(days=6, hours=9),
                amount=75000.0,
                terminal_id="AGE_ATM_002",
                terminal_lga="Agege",
                lat=6.618,
                lon=3.3209,
                dist_home=9.0,
                phone_dist=8.0,
                channel="ATM_WDL",
            ),
        ).json()
        assert r2["decision"] == "STEP_UP_CHALLENGE"

        res_blk = client.post(
            "/v1/challenge/respond",
            json={"challenge_id": r2["challenge_id"], "action": "BLOCK_CARD", "verification_method": "USSD_CALLBACK"},
        )
        assert res_blk.status_code == 200
        assert res_blk.json()["card_frozen"] is True
        assert res_blk.json()["iso8583_code"] == "59"

        # Frozen card blocks even normal home ATM withdrawal
        retry = client.post("/v1/authorize", json=_retiree_payload(cid, base_ts + timedelta(days=6, hours=10)))
        assert retry.json()["card_frozen"] is True
        assert retry.json()["iso8583_code"] == "59"

        # Unfreeze restores card
        uf = client.post(f"/v1/customers/{cid}/unfreeze")
        assert uf.status_code == 200
        assert uf.json()["card_frozen"] is False
