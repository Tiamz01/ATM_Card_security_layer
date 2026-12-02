"""CLI to generate the calibrated Nigerian synthetic transaction & fraud dataset.

Usage:
    python scripts/generate_dataset.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_gen.generator import NigerianDatasetGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate calibrated Nigerian synthetic transaction dataset.")
    parser.add_argument("--customers", type=int, default=1200, help="Number of simulated Nigerian customers.")
    parser.add_argument("--days", type=int, default=90, help="Number of calendar days to simulate.")
    parser.add_argument("--fraud-rate", type=float, default=0.14, help="Fraction of customers experiencing an attack episode.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    profile_path = ROOT / "data" / "profiles" / "calibration_profile.json"
    output_path = ROOT / "data" / "synthetic" / "nigerian_transactions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    gen = NigerianDatasetGenerator(profile_path, seed=args.seed)
    df = gen.generate(n_customers=args.customers, n_days=args.days, fraud_customer_rate=args.fraud_rate)
    df.to_csv(output_path, index=False)

    fraud_df = df[df["is_fraud"] == 1]
    print(f"Generated {len(df):,} transactions across {df['customer_id'].nunique():,} customers -> {output_path}")
    print(f"Fraud transactions: {len(fraud_df):,} ({len(fraud_df)/len(df)*100:.2f}%), Total Fraud Exposure: ₦{fraud_df['amount_ngn'].sum():,.2f}")
    print("Fraud breakdown:", fraud_df["fraud_type"].value_counts().to_dict())
    print("Channel breakdown:", df["channel"].value_counts().to_dict())
    print("Persona breakdown:", df["persona"].value_counts().to_dict())


if __name__ == "__main__":
    main()
