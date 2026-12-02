"""CLI to calibrate SentinelPIN from local Nigerian bank statement PDFs.

Usage:
    python scripts/calibrate_from_statements.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration.pdf_profiler import build_calibration_profile


def main() -> None:
    statement_dir = ROOT / "bank_stat"
    output_path = ROOT / "data" / "profiles" / "calibration_profile.json"
    profile = build_calibration_profile(statement_dir, output_path)

    combined = profile["combined_baseline"]
    print(f"Calibrated from {profile['statement_count']} statement PDF(s) -> {output_path}")
    print(f"Combined transactions: {combined['tx_count']} (Debits: {combined['debit_count']}, Credits: {combined['credit_count']})")
    print("Debit channel mix:", combined.get("debit_channel_mix", {}))
    for arch in profile["account_archetypes"]:
        print(
            f"  - {arch['label']}: {arch['tx_count']} tx over {arch['span_days']} days "
            f"| mix={arch.get('debit_channel_mix', {})}"
        )


if __name__ == "__main__":
    main()
