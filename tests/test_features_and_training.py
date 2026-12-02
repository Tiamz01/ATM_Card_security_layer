"""Tests for strict causal feature engineering, dual-model training, and SHAP explanations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_gen.generator import NigerianDatasetGenerator
from src.features.engineer import FEATURE_COLUMNS, engineer_features
from src.models.trainer import train_and_evaluate


def test_feature_engineering_is_strictly_causal() -> None:
    """Appending a huge future fraud burst must not alter earlier transactions' features."""
    base = pd.DataFrame(
        [
            {
                "tx_id": "TX_1",
                "customer_id": "C1",
                "persona": "RETIREE_ELDERLY",
                "timestamp": "2026-08-10 10:00:00",
                "channel": "ATM_WDL",
                "amount_ngn": 5000.0,
                "pin_valid": 1,
                "terminal_id": "IKE_ATM_001",
                "terminal_lga": "Ikeja",
                "terminal_state": "Lagos",
                "terminal_lat": 6.60,
                "terminal_lon": 3.35,
                "home_lga": "Ikeja",
                "distance_from_home_km": 0.5,
                "is_new_terminal": 0,
                "is_new_lga": 0,
                "phone_gps_available": 1,
                "phone_terminal_distance_km": 0.05,
                "guardian_shield_enabled": 1,
                "is_fraud": 0,
                "fraud_type": "NONE",
            },
            {
                "tx_id": "TX_2",
                "customer_id": "C1",
                "persona": "RETIREE_ELDERLY",
                "timestamp": "2026-08-11 11:00:00",
                "channel": "POS_SPEND",
                "amount_ngn": 3000.0,
                "pin_valid": 1,
                "terminal_id": "IKE_POS_005",
                "terminal_lga": "Ikeja",
                "terminal_state": "Lagos",
                "terminal_lat": 6.60,
                "terminal_lon": 3.35,
                "home_lga": "Ikeja",
                "distance_from_home_km": 0.6,
                "is_new_terminal": 0,
                "is_new_lga": 0,
                "phone_gps_available": 1,
                "phone_terminal_distance_km": 0.08,
                "guardian_shield_enabled": 1,
                "is_fraud": 0,
                "fraud_type": "NONE",
            },
        ]
    )
    with_future = pd.concat(
        [
            base,
            pd.DataFrame(
                [
                    {
                        **base.iloc[1].to_dict(),
                        "tx_id": "TX_3",
                        "timestamp": "2026-08-11 11:05:00",
                        "amount_ngn": 150000.0,
                        "is_fraud": 1,
                        "fraud_type": "PIN_KNOWN_INSIDER_THEFT",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    f1 = engineer_features(base)[FEATURE_COLUMNS].iloc[:2]
    f2 = engineer_features(with_future)[FEATURE_COLUMNS].iloc[:2]
    pd.testing.assert_frame_equal(f1, f2)


def test_train_and_evaluate_end_to_end(tmp_path: Path) -> None:
    """Verify full train + evaluate + SHAP reason codes on a calibrated mini-dataset."""
    gen = NigerianDatasetGenerator(Path("data/profiles/calibration_profile.json"), seed=99)
    df = gen.generate(n_customers=120, n_days=65, fraud_customer_rate=0.25)
    ds_path = tmp_path / "mini.csv"
    df.to_csv(ds_path, index=False)

    bundle_path = tmp_path / "bundle.joblib"
    report_path = tmp_path / "report.json"
    report = train_and_evaluate(ds_path, bundle_path, report_path, seed=99)

    assert bundle_path.exists()
    assert report_path.exists()
    assert report["test_metrics"]["pr_auc"] > 0.50
    assert report["test_metrics"]["challenge_tier"]["fpr"] <= 0.03
    assert report["test_metrics"]["decline_tier"]["threshold"] > report["test_metrics"]["challenge_tier"]["threshold"]
    assert len(report["global_shap_top_features"]) == 10
    if report["sample_insider_theft_explanations"]:
        reasons = report["sample_insider_theft_explanations"][0]["top_reasons"]
        assert len(reasons) >= 1
        assert "reason" in reasons[0]
