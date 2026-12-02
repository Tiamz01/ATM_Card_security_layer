"""Cloud-portable pipeline runner for SentinelPIN Phase 1 (and extensible for Phases 2-4)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import pandas as pd

from src.calibration.pdf_profiler import build_calibration_profile
from src.data_gen.generator import NigerianDatasetGenerator
from src.features.engineer import FEATURE_COLUMNS, CustomerRollingState
from src.models.trainer import MODEL_FEATURES, train_and_evaluate
from src.pipeline.config import PipelineConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("sentinelpin.pipeline")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_calibration_stage(cfg: PipelineConfig, force_recalibrate: bool = False) -> dict[str, Any]:
    """Calibrate statistical profile from bank PDFs, or reuse anonymized profile in cloud."""
    pdf_files = sorted(cfg.bank_stat_dir.rglob("*.pdf")) if cfg.bank_stat_dir.exists() else []

    if pdf_files and (force_recalibrate or not cfg.profile_path.exists()):
        logger.info("Running PDF calibration across %d statement(s) in %s", len(pdf_files), cfg.bank_stat_dir)
        profile = build_calibration_profile(cfg.bank_stat_dir, cfg.profile_path)
        return {
            "mode": "pdf_calibrated",
            "statement_count": profile["statement_count"],
            "combined_tx_count": profile["combined_baseline"]["tx_count"],
            "warnings": profile.get("warnings", []),
            "profile_path": str(cfg.profile_path),
            "profile_sha256": _sha256_file(cfg.profile_path),
        }

    if cfg.profile_path.exists() and (cfg.skip_pdf_if_missing or not pdf_files):
        profile = json.loads(cfg.profile_path.read_text(encoding="utf-8"))
        logger.info(
            "Using pre-calibrated anonymized profile at %s (statements=%s)",
            cfg.profile_path,
            profile.get("statement_count"),
        )
        return {
            "mode": "precalibrated_profile",
            "statement_count": profile.get("statement_count", 0),
            "combined_tx_count": profile.get("combined_baseline", {}).get("tx_count", 0),
            "warnings": [],
            "profile_path": str(cfg.profile_path),
            "profile_sha256": _sha256_file(cfg.profile_path),
        }

    raise FileNotFoundError(
        f"Cannot calibrate: no PDFs found in {cfg.bank_stat_dir} and no pre-calibrated profile at {cfg.profile_path}."
    )


def run_generation_stage(cfg: PipelineConfig) -> dict[str, Any]:
    """Generate calibrated Nigerian synthetic transactions + insider-fraud dataset."""
    if not cfg.profile_path.exists():
        raise FileNotFoundError(f"Calibration profile missing at {cfg.profile_path}; run calibrate stage first.")

    logger.info(
        "Generating synthetic dataset (customers=%d, days=%d, fraud_rate=%.2f, seed=%d)",
        cfg.customers,
        cfg.days,
        cfg.fraud_rate,
        cfg.seed,
    )
    cfg.synthetic_path.parent.mkdir(parents=True, exist_ok=True)
    gen = NigerianDatasetGenerator(cfg.profile_path, seed=cfg.seed)
    df = gen.generate(n_customers=cfg.customers, n_days=cfg.days, fraud_customer_rate=cfg.fraud_rate)
    df.to_csv(cfg.synthetic_path, index=False)

    fraud_df = df[df["is_fraud"] == 1]
    return {
        "synthetic_path": str(cfg.synthetic_path),
        "synthetic_sha256": _sha256_file(cfg.synthetic_path),
        "total_transactions": int(len(df)),
        "customers": int(df["customer_id"].nunique()),
        "fraud_transactions": int(len(fraud_df)),
        "fraud_rate_pct": round(len(fraud_df) / max(1, len(df)) * 100.0, 4),
        "fraud_exposure_ngn": round(float(fraud_df["amount_ngn"].sum()), 2),
        "fraud_breakdown": {str(k): int(v) for k, v in fraud_df["fraud_type"].value_counts().items()},
    }


def run_train_stage(cfg: PipelineConfig) -> dict[str, Any]:
    """Train dual-model fraud scorer (IsolationForest + LightGBM) and evaluate holdout."""
    if not cfg.synthetic_path.exists():
        raise FileNotFoundError(f"Synthetic dataset missing at {cfg.synthetic_path}; run generate stage first.")

    logger.info("Training & evaluating SentinelPIN dual-model scorer from %s", cfg.synthetic_path)
    report = train_and_evaluate(
        dataset_path=cfg.synthetic_path,
        model_bundle_path=cfg.model_bundle_path,
        report_path=cfg.report_path,
        seed=cfg.seed,
    )
    tm = report["test_metrics"]
    logger.info(
        "Test PR-AUC=%.4f | Challenge Recall=%.4f (FPR=%.4f) | Net Saved=₦%s",
        tm["pr_auc"],
        tm["challenge_tier"]["recall"],
        tm["challenge_tier"]["fpr"],
        f"{tm['business_impact_ngn']['net_naira_saved_ngn']:,.2f}",
    )
    return {
        "model_bundle_path": str(cfg.model_bundle_path),
        "model_bundle_sha256": _sha256_file(cfg.model_bundle_path),
        "report_path": str(cfg.report_path),
        "test_pr_auc": tm["pr_auc"],
        "test_roc_auc": tm["roc_auc"],
        "test_challenge_recall": tm["challenge_tier"]["recall"],
        "test_challenge_fpr": tm["challenge_tier"]["fpr"],
        "test_net_naira_saved_ngn": tm["business_impact_ngn"]["net_naira_saved_ngn"],
    }


def run_verify_stage(cfg: PipelineConfig) -> dict[str, Any]:
    """Verify trained model bundle, quality gates, and single-tx inference latency."""
    if not cfg.model_bundle_path.exists():
        raise FileNotFoundError(f"Model bundle missing at {cfg.model_bundle_path}; run train stage first.")
    if not cfg.report_path.exists():
        raise FileNotFoundError(f"Evaluation report missing at {cfg.report_path}; run train stage first.")

    bundle = joblib.load(cfg.model_bundle_path)
    report = json.loads(cfg.report_path.read_text(encoding="utf-8"))
    tm = report["test_metrics"]
    chal = tm["challenge_tier"]

    min_pr_auc = 0.85 if cfg.customers >= 500 else 0.75
    min_insider_recall = 0.90 if cfg.customers >= 500 else 0.75

    if bundle["t_decline"] <= bundle["t_challenge"]:
        raise RuntimeError("Model gate failed: decline threshold must exceed challenge threshold.")
    if tm["pr_auc"] < min_pr_auc:
        raise RuntimeError(f"Model gate failed: PR-AUC {tm['pr_auc']} < {min_pr_auc}")
    insider_rec = chal["recall_by_fraud_type"].get("PIN_KNOWN_INSIDER_THEFT", 0.0)
    if insider_rec < min_insider_recall:
        raise RuntimeError(f"Model gate failed: Insider-theft recall {insider_rec} < {min_insider_recall}")
    if chal["retiree_legit_fpr"] > 0.03:
        raise RuntimeError(f"Model gate failed: Retiree FPR {chal['retiree_legit_fpr']} > 0.03")

    # Benchmark single-transaction inference latency (LightGBM + IsolationForest)
    state = CustomerRollingState.empty()
    sample_tx = {
        "ts_sec": 1785582000.0,
        "amount_ngn": 60000.0,
        "hour_float": 6.25,
        "terminal_lat": 6.5569,
        "terminal_lon": 3.3292,
        "channel": "POS_SPEND",
        "terminal_id": "OSH_POS_007",
        "terminal_lga": "Oshodi-Isolo",
        "distance_from_home_km": 7.5,
        "phone_gps_available": 1,
        "phone_terminal_distance_km": 7.2,
        "guardian_shield_enabled": 1,
        "persona": "RETIREE_ELDERLY",
    }
    iso = bundle["iso_forest"]
    lgbm = bundle["lgbm_model"]
    latencies_ms: list[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        row_df = pd.DataFrame([state.compute_features(sample_tx)])[FEATURE_COLUMNS]
        row_df["iso_anomaly_score"] = -iso.score_samples(row_df[FEATURE_COLUMNS])
        _ = float(lgbm.predict_proba(row_df[MODEL_FEATURES])[:, 1][0])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latencies_ms.sort()
    p95_ms = round(latencies_ms[int(0.95 * (len(latencies_ms) - 1))], 2)
    logger.info(
        "Verification PASSED | PR-AUC=%.4f | InsiderRecall=%.4f | p95_latency=%.2f ms",
        tm["pr_auc"],
        insider_rec,
        p95_ms,
    )
    return {
        "gates_passed": True,
        "model_version": bundle.get("model_version"),
        "test_pr_auc": tm["pr_auc"],
        "insider_theft_recall": insider_rec,
        "retiree_legit_fpr": chal["retiree_legit_fpr"],
        "p95_single_tx_latency_ms": p95_ms,
    }


def run_pipeline(
    cfg: PipelineConfig,
    stages: Sequence[str] = ("calibrate", "generate", "train", "verify"),
    force_recalibrate: bool = False,
) -> dict[str, Any]:
    """Execute requested pipeline stages and persist an audit manifest."""
    results: dict[str, Any] = {}
    if "calibrate" in stages:
        results["calibrate"] = run_calibration_stage(cfg, force_recalibrate=force_recalibrate)
    if "generate" in stages:
        results["generate"] = run_generation_stage(cfg)
    if "train" in stages:
        results["train"] = run_train_stage(cfg)
    if "verify" in stages:
        results["verify"] = run_verify_stage(cfg)

    manifest = {
        "pipeline_version": "1.0",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "stages_executed": list(stages),
        "parameters": {
            "customers": cfg.customers,
            "days": cfg.days,
            "fraud_rate": cfg.fraud_rate,
            "seed": cfg.seed,
        },
        "results": results,
    }
    cfg.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Pipeline completed. Manifest written to %s", cfg.manifest_path)
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run SentinelPIN reproducible data pipeline.")
    default_stage = os.getenv("SENTINEL_STAGE", "all")
    parser.add_argument(
        "--stage",
        choices=["calibrate", "generate", "train", "verify", "all"],
        default=default_stage,
        help="Pipeline stage(s) to execute (defaults to SENTINEL_STAGE env var or 'all').",
    )
    parser.add_argument(
        "--force-recalibrate",
        action="store_true",
        help="Re-parse raw bank PDFs even if calibration_profile.json already exists.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional path to JSON pipeline config.")
    args = parser.parse_args(argv)

    cfg = PipelineConfig.load(config_file=args.config)
    stages = ("calibrate", "generate", "train", "verify") if args.stage == "all" else (args.stage,)
    run_pipeline(cfg, stages=stages, force_recalibrate=args.force_recalibrate)


if __name__ == "__main__":
    main()
