"""Unit and integration tests for the cloud-portable SentinelPIN pipeline."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.pipeline.config import PipelineConfig
from src.pipeline.runner import run_pipeline


def test_pipeline_uses_precalibrated_profile_when_no_pdfs_mounted(tmp_path: Path) -> None:
    """Simulates cloud deployment where raw bank_stat PDFs are excluded for privacy."""
    src_profile = Path("data/profiles/calibration_profile.json")
    dst_profile = tmp_path / "data" / "profiles" / "calibration_profile.json"
    dst_profile.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_profile, dst_profile)

    cfg = PipelineConfig(
        root_dir=tmp_path,
        bank_stat_dir=tmp_path / "bank_stat",  # intentionally absent
        profile_path=dst_profile,
        synthetic_path=tmp_path / "data" / "synthetic" / "nigerian_transactions.csv",
        manifest_path=tmp_path / "data" / "pipeline_manifest.json",
        model_bundle_path=tmp_path / "artifacts" / "models" / "sentinel_bundle.joblib",
        report_path=tmp_path / "artifacts" / "reports" / "evaluation_report.json",
        customers=120,
        days=65,
        fraud_rate=0.25,
        seed=7,
        skip_pdf_if_missing=True,
    )

    manifest = run_pipeline(cfg, stages=("calibrate", "generate", "train", "verify"), force_recalibrate=False)

    assert manifest["results"]["calibrate"]["mode"] == "precalibrated_profile"
    assert manifest["results"]["generate"]["total_transactions"] > 200
    assert manifest["results"]["train"]["test_pr_auc"] >= 0.80
    assert manifest["results"]["verify"]["gates_passed"] is True
    assert manifest["results"]["verify"]["p95_single_tx_latency_ms"] < 250.0
    assert cfg.synthetic_path.exists()
    assert cfg.model_bundle_path.exists()
    assert cfg.report_path.exists()
    assert cfg.manifest_path.exists()
    loaded = json.loads(cfg.manifest_path.read_text(encoding="utf-8"))
    assert loaded["results"]["generate"]["fraud_transactions"] > 0


def test_pipeline_fails_clearly_when_both_pdfs_and_profile_missing(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        root_dir=tmp_path,
        bank_stat_dir=tmp_path / "bank_stat",
        profile_path=tmp_path / "data" / "profiles" / "calibration_profile.json",
        synthetic_path=tmp_path / "data" / "synthetic" / "nigerian_transactions.csv",
        manifest_path=tmp_path / "data" / "pipeline_manifest.json",
        model_bundle_path=tmp_path / "artifacts" / "models" / "sentinel_bundle.joblib",
        report_path=tmp_path / "artifacts" / "reports" / "evaluation_report.json",
        customers=10,
        days=10,
        fraud_rate=0.1,
        seed=1,
        skip_pdf_if_missing=True,
    )

    with pytest.raises(FileNotFoundError):
        run_pipeline(cfg, stages=("calibrate",))
