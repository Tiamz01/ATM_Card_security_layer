"""12-Factor configuration for the SentinelPIN pipeline.

Supports defaults from `config/pipeline.json` overridden by environment
variables (`SENTINEL_*`), making the pipeline portable across local runs,
Docker containers, Cloud Run, Render, Railway, and Kubernetes.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class PipelineConfig:
    """Resolved paths and simulation parameters for pipeline execution."""

    root_dir: Path
    bank_stat_dir: Path
    profile_path: Path
    synthetic_path: Path
    manifest_path: Path
    model_bundle_path: Path
    report_path: Path
    customers: int
    days: int
    fraud_rate: float
    seed: int
    skip_pdf_if_missing: bool

    @classmethod
    def load(cls, config_file: Path | None = None) -> "PipelineConfig":
        """Load config from JSON file (if present) and apply SENTINEL_* env overrides."""
        root_dir = Path(os.getenv("SENTINEL_ROOT", Path(__file__).resolve().parents[2])).resolve()
        cfg_path = config_file or (root_dir / "config" / "pipeline.json")

        file_data: dict = {}
        if cfg_path.exists():
            file_data = json.loads(cfg_path.read_text(encoding="utf-8"))

        def resolve_path(env_key: str, json_key: str, default_rel: str) -> Path:
            raw = os.getenv(env_key) or file_data.get(json_key) or default_rel
            p = Path(raw)
            return p if p.is_absolute() else (root_dir / p)

        return cls(
            root_dir=root_dir,
            bank_stat_dir=resolve_path("SENTINEL_BANK_STAT_DIR", "bank_stat_dir", "bank_stat"),
            profile_path=resolve_path("SENTINEL_PROFILE_PATH", "profile_path", "data/profiles/calibration_profile.json"),
            synthetic_path=resolve_path("SENTINEL_SYNTHETIC_PATH", "synthetic_path", "data/synthetic/nigerian_transactions.csv"),
            manifest_path=resolve_path("SENTINEL_MANIFEST_PATH", "manifest_path", "data/pipeline_manifest.json"),
            model_bundle_path=resolve_path("SENTINEL_MODEL_BUNDLE_PATH", "model_bundle_path", "artifacts/models/sentinel_bundle.joblib"),
            report_path=resolve_path("SENTINEL_REPORT_PATH", "report_path", "artifacts/reports/evaluation_report.json"),
            customers=int(os.getenv("SENTINEL_CUSTOMERS", file_data.get("customers", 1200))),
            days=int(os.getenv("SENTINEL_DAYS", file_data.get("days", 90))),
            fraud_rate=float(os.getenv("SENTINEL_FRAUD_RATE", file_data.get("fraud_rate", 0.14))),
            seed=int(os.getenv("SENTINEL_SEED", file_data.get("seed", 42))),
            skip_pdf_if_missing=_env_bool(
                "SENTINEL_SKIP_PDF_IF_MISSING",
                bool(file_data.get("skip_pdf_if_missing", True)),
            ),
        )
