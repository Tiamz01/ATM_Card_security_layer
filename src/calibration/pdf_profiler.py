"""Privacy-preserving statistical profiler for Nigerian bank statements.

Reads raw statement PDFs locally and outputs ONLY anonymized aggregate
distributions (channel mix, log-normal Naira amount parameters, hourly/weekly
cadence, payday inflow spikes, and burst velocity baselines) to JSON.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.calibration.bank_adapters import ParsedTransaction, parse_statement_pdf


def _amount_stats(values: list[float]) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=float)
    logs = np.log(np.clip(arr, 1.0, None))
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 2),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.percentile(arr, 50)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(np.max(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "log_mean": round(float(np.mean(logs)), 4),
        "log_std": round(float(np.std(logs, ddof=1)) if arr.size > 1 else 0.5, 4),
    }


def _summarize_transactions(txs: list[ParsedTransaction], label: str) -> dict[str, Any]:
    if not txs:
        return {"label": label, "tx_count": 0}

    df = pd.DataFrame(
        [
            {
                "ts": t.timestamp,
                "exact_time": t.has_exact_time,
                "direction": t.direction,
                "amount": t.amount_ngn,
                "category": t.category,
                "bank": t.source_bank,
            }
            for t in txs
        ]
    ).sort_values("ts")

    span_days = max(1, int((df["ts"].max() - df["ts"].min()).days) + 1)
    debits = df[df["direction"] == "DEBIT"]
    credits = df[df["direction"] == "CREDIT"]

    # Exclude tiny automated fees when profiling intentional customer debit behavior
    spend_debits = debits[debits["category"] != "BANK_FEES_LEVIES"]

    cat_counts = Counter(spend_debits["category"])
    total_spend = max(1, sum(cat_counts.values()))
    debit_channel_mix = {k: round(v / total_spend, 4) for k, v in sorted(cat_counts.items())}

    amount_by_category: dict[str, dict[str, float | int]] = {}
    for cat, grp in df.groupby("category"):
        amount_by_category[str(cat)] = _amount_stats(grp["amount"].tolist())

    # Daily debit velocity on active days
    daily_counts = spend_debits.assign(day=spend_debits["ts"].dt.date).groupby("day").size()
    daily_stats = (
        {
            "active_days": int(len(daily_counts)),
            "median_debits_per_active_day": float(np.median(daily_counts)),
            "p90_debits_per_active_day": float(np.percentile(daily_counts, 90)),
            "p95_debits_per_active_day": float(np.percentile(daily_counts, 95)),
            "max_debits_per_active_day": int(np.max(daily_counts)),
        }
        if len(daily_counts) > 0
        else {}
    )

    # Day-of-week debit weights (Mon=0 .. Sun=6)
    dow_counts = spend_debits["ts"].dt.dayofweek.value_counts().reindex(range(7), fill_value=0)
    dow_sum = max(1, int(dow_counts.sum()))
    dow_weights = [round(float(dow_counts.loc[d] / dow_sum), 4) for d in range(7)]

    # Day-of-month inflow weights (1..31)
    dom_counts = credits["ts"].dt.day.value_counts().reindex(range(1, 32), fill_value=0)
    dom_sum = max(1, int(dom_counts.sum()))
    dom_inflow_weights = {str(d): round(float(dom_counts.loc[d] / dom_sum), 4) for d in range(1, 32)}

    # Exact-time features (hourly profile & inter-transaction gap)
    exact_debits = spend_debits[spend_debits["exact_time"]]
    hourly_weights = None
    inter_tx_minutes = None
    if len(exact_debits) >= 20:
        hr_counts = exact_debits["ts"].dt.hour.value_counts().reindex(range(24), fill_value=0)
        hr_sum = max(1, int(hr_counts.sum()))
        hourly_weights = [round(float(hr_counts.loc[h] / hr_sum), 4) for h in range(24)]

        diffs_min = exact_debits["ts"].diff().dropna().dt.total_seconds() / 60.0
        diffs_min = diffs_min[diffs_min >= 0]
        if len(diffs_min) > 5:
            inter_tx_minutes = {
                "p10": round(float(np.percentile(diffs_min, 10)), 2),
                "p25": round(float(np.percentile(diffs_min, 25)), 2),
                "median": round(float(np.percentile(diffs_min, 50)), 2),
                "p75": round(float(np.percentile(diffs_min, 75)), 2),
                "p90": round(float(np.percentile(diffs_min, 90)), 2),
            }

    return {
        "label": label,
        "tx_count": int(len(df)),
        "debit_count": int(len(debits)),
        "credit_count": int(len(credits)),
        "span_days": span_days,
        "debits_per_calendar_day": round(len(spend_debits) / span_days, 3),
        "debit_channel_mix": debit_channel_mix,
        "daily_activity": daily_stats,
        "day_of_week_debit_weights": dow_weights,
        "day_of_month_inflow_weights": dom_inflow_weights,
        "hourly_debit_weights": hourly_weights,
        "inter_tx_minutes": inter_tx_minutes,
        "amount_distributions_ngn": amount_by_category,
    }


def build_calibration_profile(statement_dir: Path, output_path: Path) -> dict[str, Any]:
    """Scan all PDFs recursively in statement_dir and write anonymized calibration JSON."""
    pdf_files = sorted(statement_dir.rglob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {statement_dir}")

    all_txs: list[ParsedTransaction] = []
    archetypes: list[dict[str, Any]] = []
    warnings: list[str] = []

    for idx, pdf_path in enumerate(pdf_files, start=1):
        try:
            fmt, txs = parse_statement_pdf(pdf_path)
        except Exception as exc:
            warnings.append(f"Skipped unreadable PDF #{idx}: {type(exc).__name__}")
            continue

        if not txs:
            warnings.append(f"Skipped empty/scanned PDF #{idx} (detected format={fmt})")
            continue

        all_txs.extend(txs)
        # Use strictly anonymized archetype label (never filename or customer name)
        archetype_id = f"account_{idx:02d}_{fmt}"
        archetypes.append(_summarize_transactions(txs, label=archetype_id))

    if not all_txs:
        raise RuntimeError("No valid transactions extracted from any PDF in bank_stat/.")

    profile = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "privacy_guarantee": "PII-stripped aggregate statistical distributions only.",
        "statement_count": len(archetypes),
        "warnings": warnings,
        "combined_baseline": _summarize_transactions(all_txs, label="combined_nigerian_baseline"),
        "account_archetypes": archetypes,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile
