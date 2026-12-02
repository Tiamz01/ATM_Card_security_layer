"""Unit tests for the calibrated Nigerian synthetic dataset generator."""

from __future__ import annotations

from pathlib import Path

from src.data_gen.generator import NigerianDatasetGenerator


def test_generator_produces_calibrated_insider_fraud() -> None:
    profile_path = Path("data/profiles/calibration_profile.json")
    gen = NigerianDatasetGenerator(profile_path, seed=123)
    df = gen.generate(n_customers=40, n_days=45, fraud_customer_rate=0.25)

    assert len(df) > 500
    expected_cols = {
        "tx_id",
        "customer_id",
        "persona",
        "timestamp",
        "channel",
        "amount_ngn",
        "pin_valid",
        "terminal_id",
        "terminal_lga",
        "terminal_state",
        "distance_from_home_km",
        "is_new_terminal",
        "phone_gps_available",
        "phone_terminal_distance_km",
        "guardian_shield_enabled",
        "is_fraud",
        "fraud_type",
    }
    assert expected_cols.issubset(set(df.columns))
    assert (df["pin_valid"] == 1).all()
    assert df["is_fraud"].sum() > 0
    assert "PIN_KNOWN_INSIDER_THEFT" in set(df["fraud_type"])
