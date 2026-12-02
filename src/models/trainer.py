"""Training and business-aligned evaluation for SentinelPIN dual-model fraud engine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from src.features.engineer import FEATURE_COLUMNS, engineer_features
from src.models.explainer import FraudExplainer

MODEL_FEATURES: list[str] = [*FEATURE_COLUMNS, "iso_anomaly_score"]


@dataclass(frozen=True)
class ThresholdPolicy:
    t_challenge: float
    t_decline: float


def split_chronological(
    df_feat: pd.DataFrame,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically by timestamp quantiles to prevent future leakage."""
    t1 = df_feat["timestamp"].quantile(train_frac)
    t2 = df_feat["timestamp"].quantile(train_frac + val_frac)
    train_df = df_feat[df_feat["timestamp"] < t1].copy()
    val_df = df_feat[(df_feat["timestamp"] >= t1) & (df_feat["timestamp"] < t2)].copy()
    test_df = df_feat[df_feat["timestamp"] >= t2].copy()
    return train_df, val_df, test_df


def _tune_threshold_for_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float,
    min_threshold: float = 0.01,
) -> float:
    """Select the lowest probability threshold >= min_threshold whose legitimate FPR <= max_fpr."""
    legit_scores = np.sort(y_prob[y_true == 0])
    if legit_scores.size == 0:
        return max(0.5, min_threshold)
    q = float(np.clip(1.0 - max_fpr, 0.0, 1.0))
    thr = float(np.quantile(legit_scores, q))
    return float(np.clip(thr, min_threshold, 0.995))


def _evaluate_split(
    df_split: pd.DataFrame,
    y_prob: np.ndarray,
    policy: ThresholdPolicy,
    friction_cost_ngn: float = 250.0,
) -> dict[str, Any]:
    y_true = df_split["is_fraud"].to_numpy(dtype=int)
    amounts = df_split["amount_ngn"].to_numpy(dtype=float)

    pred_challenge = (y_prob >= policy.t_challenge).astype(int)
    pred_decline = (y_prob >= policy.t_decline).astype(int)

    legit_mask = y_true == 0
    fraud_mask = y_true == 1

    fpr_challenge = float(pred_challenge[legit_mask].mean()) if legit_mask.any() else 0.0
    fpr_decline = float(pred_decline[legit_mask].mean()) if legit_mask.any() else 0.0

    # Elderly / feature-phone fairness & friction checks
    retiree_legit = legit_mask & (df_split["persona"].to_numpy() == "RETIREE_ELDERLY")
    retiree_no_gps_legit = retiree_legit & (df_split["phone_gps_available"].to_numpy() == 0)

    retiree_fpr = float(pred_challenge[retiree_legit].mean()) if retiree_legit.any() else 0.0
    retiree_no_gps_fpr = float(pred_challenge[retiree_no_gps_legit].mean()) if retiree_no_gps_legit.any() else 0.0

    # Per-fraud-type recall at Step-Up Challenge threshold
    recall_by_type: dict[str, float] = {}
    for ftype in sorted(set(df_split.loc[fraud_mask, "fraud_type"].astype(str))):
        m = df_split["fraud_type"].to_numpy() == ftype
        recall_by_type[ftype] = round(float(pred_challenge[m].mean()), 4)

    gross_saved = float(amounts[fraud_mask & (pred_challenge == 1)].sum())
    total_fraud_ngn = float(amounts[fraud_mask].sum())
    false_challenges = int((legit_mask & (pred_challenge == 1)).sum())
    friction_cost = false_challenges * friction_cost_ngn
    net_saved = gross_saved - friction_cost

    return {
        "rows": int(len(df_split)),
        "fraud_count": int(fraud_mask.sum()),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if fraud_mask.any() else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if fraud_mask.any() else 0.0,
        "challenge_tier": {
            "threshold": round(policy.t_challenge, 4),
            "recall": round(float(recall_score(y_true, pred_challenge, zero_division=0)), 4),
            "precision": round(float(precision_score(y_true, pred_challenge, zero_division=0)), 4),
            "fpr": round(fpr_challenge, 4),
            "retiree_legit_fpr": round(retiree_fpr, 4),
            "retiree_no_gps_legit_fpr": round(retiree_no_gps_fpr, 4),
            "recall_by_fraud_type": recall_by_type,
        },
        "decline_tier": {
            "threshold": round(policy.t_decline, 4),
            "recall": round(float(recall_score(y_true, pred_decline, zero_division=0)), 4),
            "precision": round(float(precision_score(y_true, pred_decline, zero_division=0)), 4),
            "fpr": round(fpr_decline, 4),
        },
        "business_impact_ngn": {
            "total_fraud_exposure_ngn": round(total_fraud_ngn, 2),
            "gross_fraud_prevented_ngn": round(gross_saved, 2),
            "false_challenge_count": false_challenges,
            "friction_cost_ngn": round(friction_cost, 2),
            "net_naira_saved_ngn": round(net_saved, 2),
            "fraud_value_capture_pct": round(gross_saved / max(1.0, total_fraud_ngn) * 100.0, 2),
        },
    }


def train_and_evaluate(
    dataset_path: Path,
    model_bundle_path: Path,
    report_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Train IsolationForest + LightGBM on chronological splits and evaluate on future holdout."""
    raw_df = pd.read_csv(dataset_path)
    feat_df = engineer_features(raw_df)

    train_df, val_df, test_df = split_chronological(feat_df)
    if train_df["is_fraud"].sum() == 0 or val_df["is_fraud"].sum() == 0 or test_df["is_fraud"].sum() == 0:
        raise RuntimeError("Each chronological split (train/val/test) must contain positive fraud examples.")

    # 1) Unsupervised Isolation Forest fitted ONLY on legitimate Train transactions
    train_legit_X = train_df.loc[train_df["is_fraud"] == 0, FEATURE_COLUMNS]
    iso_forest = IsolationForest(
        n_estimators=150,
        contamination=0.015,
        random_state=seed,
        n_jobs=-1,
    )
    iso_forest.fit(train_legit_X)

    for split_df in (train_df, val_df, test_df):
        split_df["iso_anomaly_score"] = -iso_forest.score_samples(split_df[FEATURE_COLUMNS])

    X_train, y_train = train_df[MODEL_FEATURES], train_df["is_fraud"].to_numpy(dtype=int)
    X_val, y_val = val_df[MODEL_FEATURES], val_df["is_fraud"].to_numpy(dtype=int)
    X_test = test_df[MODEL_FEATURES]

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    # Moderate imbalance weight keeps probabilities well-separated without extreme over-prediction
    pos_weight = float(min(30.0, max(1.0, np.sqrt(neg_count / max(1, pos_count)))))

    lgbm = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        scale_pos_weight=pos_weight,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[early_stopping(stopping_rounds=40, verbose=False)],
    )

    val_prob = lgbm.predict_proba(X_val)[:, 1]
    test_prob = lgbm.predict_proba(X_test)[:, 1]

    # Tune two-tier Nigerian bank response thresholds on Validation ONLY
    t_challenge = _tune_threshold_for_fpr(y_val, val_prob, max_fpr=0.005, min_threshold=0.08)
    t_decline = _tune_threshold_for_fpr(y_val, val_prob, max_fpr=0.0005, min_threshold=0.65)
    if t_decline <= t_challenge:
        t_decline = min(0.995, t_challenge + 0.25)
    policy = ThresholdPolicy(t_challenge=t_challenge, t_decline=t_decline)

    val_metrics = _evaluate_split(val_df, val_prob, policy)
    test_metrics = _evaluate_split(test_df, test_prob, policy)

    # SHAP explainability
    explainer = FraudExplainer(lgbm, MODEL_FEATURES)
    shap_sample = X_test.sample(n=min(1500, len(X_test)), random_state=seed)
    global_shap = explainer.global_importance(shap_sample, top_k=10)

    sample_cases: list[dict[str, Any]] = []
    insider_idx = test_df.index[test_df["fraud_type"] == "PIN_KNOWN_INSIDER_THEFT"].tolist()[:3]
    for idx in insider_idx:
        pos = test_df.index.get_loc(idx)
        row_features = X_test.iloc[[pos]]
        sample_cases.append(
            {
                "tx_id": str(test_df.loc[idx, "tx_id"]),
                "persona": str(test_df.loc[idx, "persona"]),
                "channel": str(test_df.loc[idx, "channel"]),
                "amount_ngn": float(test_df.loc[idx, "amount_ngn"]),
                "risk_score": round(float(test_prob[pos]), 4),
                "top_reasons": explainer.explain_row(row_features, top_k=3),
            }
        )

    model_bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_version": "2.0.0",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "feature_columns": FEATURE_COLUMNS,
            "model_features": MODEL_FEATURES,
            "iso_forest": iso_forest,
            "lgbm_model": lgbm,
            "t_challenge": policy.t_challenge,
            "t_decline": policy.t_decline,
        },
        model_bundle_path,
    )

    report = {
        "model_version": "2.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_sizes": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "global_shap_top_features": global_shap,
        "sample_insider_theft_explanations": sample_cases,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
