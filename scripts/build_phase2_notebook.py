"""Build the Phase 2 breakdown notebook (`notebooks/02_feature_engineering_and_ml.ipynb`)."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def build_notebook(output_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md("""
# SentinelPIN — Phase 2: Behavioral Feature Engineering, Dual-Model ML & SHAP Explainability

**Problem:** Traditional Nigerian bank fraud rules fail on **authorized-credential fraud**—for example, when a family member steals a physical ATM card and **already knows the valid PIN (`pin_valid = 1`)**. Because ATM/POS hardware encrypts PIN blocks inside the terminal HSM before ISO 8583 messages reach the bank, the issuing bank never sees keystroke dynamics.

**Solution:** Model each customer's personal behavioral baseline (typical amount, active hours, preferred terminals/LGAs), real-time burst velocity, and phone-to-terminal co-location, then score incoming transactions with a **Dual-Model Engine** (`IsolationForest` novelty + `LightGBM` risk scorer) and explain every alert via **SHAP reason codes**.
""")

    code("""
from pathlib import Path
import sys
import warnings
warnings.filterwarnings("ignore")

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier, early_stopping
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.features.engineer import FEATURE_COLUMNS, CustomerRollingState, engineer_features
from src.models.trainer import (
    MODEL_FEATURES,
    ThresholdPolicy,
    _evaluate_split,
    _tune_threshold_for_fpr,
    split_chronological,
)
from src.models.explainer import FraudExplainer

plt.rcParams["figure.figsize"] = (9, 4)
plt.rcParams["axes.grid"] = True
print(f"Project Root: {ROOT}")
""")

    md("""
## 1. Load Calibrated Nigerian Synthetic Dataset & Inspect Class Imbalance

The dataset in `data/synthetic/nigerian_transactions.csv` was calibrated from real anonymized Nigerian bank statement distributions (GTBank, OPay, PalmPay, Wema/ALAT). Notice that **every single transaction—legitimate and fraudulent—has `pin_valid == 1`**, forcing the model to learn behavioral context rather than PIN failures.
""")

    code("""
df = pd.read_csv(ROOT / "data" / "synthetic" / "nigerian_transactions.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

print(f"Total transactions: {len(df):,}")
print(f"Unique customers:   {df['customer_id'].nunique():,}")
print(f"Date range:         {df['timestamp'].min()} -> {df['timestamp'].max()}")
print(f"PIN valid == 1 (%): {(df['pin_valid'] == 1).mean() * 100:.2f}%")
print(f"Fraud rate (%):     {df['is_fraud'].mean() * 100:.3f}% ({df['is_fraud'].sum():,} fraud rows)")

fraud_summary = (
    df[df["is_fraud"] == 1]
    .groupby("fraud_type")
    .agg(count=("tx_id", "count"), total_exposure_ngn=("amount_ngn", "sum"), median_ngn=("amount_ngn", "median"))
    .sort_values("count", ascending=False)
)
display(fraud_summary)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fraud_summary["count"].plot(kind="bar", ax=axes[0], color=["#d9534f", "#f0ad4e", "#5bc0de"])
axes[0].set_title("Injected Fraud Counts by Attack Type")
axes[0].set_ylabel("Transactions")
axes[0].tick_params(axis="x", rotation=15)

(fraud_summary["total_exposure_ngn"] / 1e6).plot(kind="bar", ax=axes[1], color=["#c9302c", "#ec971f", "#31b0d5"])
axes[1].set_title("Total Fraud Exposure (Million NGN)")
axes[1].set_ylabel("₦ Millions")
axes[1].tick_params(axis="x", rotation=15)
plt.tight_layout()
plt.show()
""")

    md("""
## 2. Strictly Causal Feature Engineering (Zero Future Leakage)

[`engineer_features`](src/features/engineer.py) sorts transactions chronologically per customer and uses [`CustomerRollingState`](src/features/engineer.py) to compute **23 strictly prior-only features** across 4 signal families:
1. **Amount vs. Personal Baseline:** `log_amount`, `amount_vs_user_median_ratio`, `amount_zscore_user`
2. **Rolling Velocity Bursts:** `tx_count_15m`, `tx_count_1h`, `tx_count_24h`, `amount_sum_1h`, `amount_sum_24h`, `minutes_since_last_tx`
3. **Temporal Rhythm:** `hour_sin`, `hour_cos`, `hour_deviation_from_user_mean`, `is_night_window`
4. **Spatial, Channel & Phone Co-Location:** `implied_travel_speed_kmh`, `is_card_present`, `channel_shift_to_card`, `is_new_terminal`, `is_new_lga`, `distance_from_home_km`, `phone_gps_available`, `phone_terminal_distance_km` (`-1.0` when feature phone/GPS is off), `guardian_shield_enabled`, `is_retiree_persona`
""")

    code("""
feat_df = engineer_features(df)
print(f"Engineered feature matrix shape: {feat_df[FEATURE_COLUMNS].shape}")

key_cols = [
    "amount_ngn",
    "amount_vs_user_median_ratio",
    "tx_count_1h",
    "hour_deviation_from_user_mean",
    "is_new_terminal",
    "distance_from_home_km",
    "phone_terminal_distance_km",
    "implied_travel_speed_kmh",
]
comparison = feat_df.groupby("fraud_type")[key_cols].median().T
display(comparison.round(2))
""")

    md("""
## 3. Strict Chronological Train / Validation / Test Split

We **never** split fraud data randomly—doing so leaks future behavioral patterns backward. Instead, [`split_chronological`](src/models/trainer.py) partitions along the timeline:
- **Train (65%):** Early timeline used to fit `IsolationForest` and `LightGBM`
- **Validation (15%):** Middle timeline used for early stopping and tuning the two-tier decision thresholds
- **Test (20%):** Future hold-out timeline never touched until final evaluation
""")

    code("""
train_df, val_df, test_df = split_chronological(feat_df, train_frac=0.65, val_frac=0.15)
split_summary = pd.DataFrame(
    {
        "split": ["Train (65%)", "Validation (15%)", "Test Holdout (20%)"],
        "rows": [len(train_df), len(val_df), len(test_df)],
        "fraud_count": [int(train_df["is_fraud"].sum()), int(val_df["is_fraud"].sum()), int(test_df["is_fraud"].sum())],
        "start_time": [train_df["timestamp"].min(), val_df["timestamp"].min(), test_df["timestamp"].min()],
        "end_time": [train_df["timestamp"].max(), val_df["timestamp"].max(), test_df["timestamp"].max()],
    }
)
display(split_summary)
""")

    md("""
## 4. Dual-Model Engine: Isolation Forest + LightGBM

1. **Stage A (Unsupervised Novelty):** Fit `IsolationForest` **only on legitimate (`is_fraud == 0`) training rows** to compute `iso_anomaly_score = -score_samples(X)`. This catches zero-day behavioral combinations even before supervised rules see them.
2. **Stage B (Supervised Scorer):** Train `LGBMClassifier` on all 23 behavioral features + `iso_anomaly_score` (`24` features total) with early stopping on Validation `average_precision` (PR-AUC).
""")

    code("""
seed = 42
train_legit_X = train_df.loc[train_df["is_fraud"] == 0, FEATURE_COLUMNS]
iso_forest = IsolationForest(n_estimators=150, contamination=0.015, random_state=seed, n_jobs=-1)
iso_forest.fit(train_legit_X)

for s in (train_df, val_df, test_df):
    s["iso_anomaly_score"] = -iso_forest.score_samples(s[FEATURE_COLUMNS])

# Plot IsolationForest anomaly score separation on Test Holdout
fig, ax = plt.subplots(figsize=(9, 4))
test_legit_iso = test_df.loc[test_df["is_fraud"] == 0, "iso_anomaly_score"]
test_fraud_iso = test_df.loc[test_df["is_fraud"] == 1, "iso_anomaly_score"]
ax.hist(test_legit_iso, bins=50, density=True, alpha=0.6, label="Legitimate", color="#337ab7")
ax.hist(test_fraud_iso, bins=30, density=True, alpha=0.65, label="Fraud (All Types)", color="#d9534f")
ax.set_title("Stage A: IsolationForest Anomaly Score Distribution (Test Holdout)")
ax.set_xlabel("iso_anomaly_score (higher = more unusual)")
ax.legend()
plt.tight_layout()
plt.show()

X_train, y_train = train_df[MODEL_FEATURES], train_df["is_fraud"].to_numpy(dtype=int)
X_val, y_val = val_df[MODEL_FEATURES], val_df["is_fraud"].to_numpy(dtype=int)
X_test, y_test = test_df[MODEL_FEATURES], test_df["is_fraud"].to_numpy(dtype=int)

neg_count = int((y_train == 0).sum())
pos_count = int((y_train == 1).sum())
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
print(f"LightGBM best iteration: {lgbm.best_iteration_} | pos_weight={pos_weight:.2f}")
""")

    md("""
## 5. Two-Tier Nigerian Bank Threshold Policy & Business Evaluation

Instead of one blunt threshold, SentinelPIN tunes two policy tiers on **Validation** and evaluates untouched on **Test**:
- **Tier 1 (`t_challenge`):** Hold debit & trigger App Biometric Push / USSD Confirmation / Guardian Shield (`FPR <= 0.5%`, floor `0.08`).
- **Tier 2 (`t_decline`):** Auto-Decline & Soft-Lock Card for extreme-confidence attacks (`FPR <= 0.05%`, floor `0.65`).
""")

    code("""
val_prob = lgbm.predict_proba(X_val)[:, 1]
test_prob = lgbm.predict_proba(X_test)[:, 1]

t_challenge = _tune_threshold_for_fpr(y_val, val_prob, max_fpr=0.005, min_threshold=0.08)
t_decline = _tune_threshold_for_fpr(y_val, val_prob, max_fpr=0.0005, min_threshold=0.65)
if t_decline <= t_challenge:
    t_decline = min(0.995, t_challenge + 0.25)
policy = ThresholdPolicy(t_challenge=t_challenge, t_decline=t_decline)

test_metrics = _evaluate_split(test_df, test_prob, policy)
print(f"Policy Thresholds -> Step-Up Challenge: {policy.t_challenge:.4f} | Hard Decline: {policy.t_decline:.4f}")
print(f"Test ROC-AUC: {test_metrics['roc_auc']:.4f} | Test PR-AUC: {test_metrics['pr_auc']:.4f}")
print("Recall by Attack Type:", test_metrics["challenge_tier"]["recall_by_fraud_type"])
print(
    f"Retiree Legit FPR: {test_metrics['challenge_tier']['retiree_legit_fpr']:.4f} "
    f"| Retiree No-GPS Legit FPR: {test_metrics['challenge_tier']['retiree_no_gps_legit_fpr']:.4f}"
)
print("Business Impact (NGN):", test_metrics["business_impact_ngn"])

# Plot Precision-Recall, ROC, and Challenge Confusion Matrix
prec, rec, _ = precision_recall_curve(y_test, test_prob)
fpr, tpr, _ = roc_curve(y_test, test_prob)
cm = confusion_matrix(y_test, (test_prob >= policy.t_challenge).astype(int))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(rec, prec, lw=2, color="#2b6cb0")
axes[0].set_title(f"Precision-Recall Curve (PR-AUC={test_metrics['pr_auc']:.4f})")
axes[0].set_xlabel("Recall")
axes[0].set_ylabel("Precision")

axes[1].plot(fpr, tpr, lw=2, color="#2f855a")
axes[1].plot([0, 1], [0, 1], "--", color="gray", lw=1)
axes[1].set_title(f"ROC Curve (ROC-AUC={test_metrics['roc_auc']:.4f})")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")

im = axes[2].imshow(cm, cmap="Blues")
axes[2].set_title(f"Challenge Tier Confusion Matrix (thr={policy.t_challenge:.2f})")
axes[2].set_xticks([0, 1], ["Pred Legit", "Pred Challenge"])
axes[2].set_yticks([0, 1], ["True Legit", "True Fraud"])
for i in range(2):
    for j in range(2):
        axes[2].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black", fontweight="bold")
plt.tight_layout()
plt.show()
""")

    md("""
## 6. SHAP Explainability (CBN & Fraud Analyst Reason Codes)

Nigerian banks cannot simply block a customer's money without an audit trail. [`FraudExplainer`](src/models/explainer.py) uses `shap.TreeExplainer` to quantify each feature's risk contribution globally and per alert.
""")

    code("""
explainer = FraudExplainer(lgbm, MODEL_FEATURES)
shap_sample = X_test.sample(n=min(1500, len(X_test)), random_state=seed)
global_shap = pd.DataFrame(explainer.global_importance(shap_sample, top_k=10))
display(global_shap)

fig, ax = plt.subplots(figsize=(9, 4.5))
top_plot = global_shap.iloc[::-1]
ax.barh(top_plot["feature"], top_plot["mean_abs_shap"], color="#4a5568")
ax.set_title("Top 10 Global SHAP Risk Drivers (Test Sample)")
ax.set_xlabel("Mean |SHAP impact|")
plt.tight_layout()
plt.show()

print("Sample PIN_KNOWN_INSIDER_THEFT Explanations from Hold-Out Test:")
insider_idx = test_df.index[test_df["fraud_type"] == "PIN_KNOWN_INSIDER_THEFT"].tolist()[:3]
for idx in insider_idx:
    pos = test_df.index.get_loc(idx)
    print(f"\\n{test_df.loc[idx, 'tx_id']} | {test_df.loc[idx, 'persona']} | {test_df.loc[idx, 'channel']} | ₦{test_df.loc[idx, 'amount_ngn']:,.0f} | Risk={test_prob[pos]:.4f}")
    for r in explainer.explain_row(X_test.iloc[[pos]], top_k=3):
        print(f"   -> {r['reason']} (value={r['value']}, shap={r['shap_impact']:+.2f})")
""")

    md("""
## 7. Live Replay: "Father's ATM Card Stolen by Spouse (Valid PIN)"

Finally, we replay the exact real-world scenario with a simulated `RETIREE_ELDERLY` account:
- **Case 1:** Father withdraws `₦10,000` at his usual ATM with his phone beside him (`GPS ON`).
- **Case 2:** Father withdraws `₦10,000` at his usual ATM using a feature phone / no mobile data (`GPS OFF`).
- **Case 3:** Someone steals the card, knows the valid PIN, and withdraws `₦60,000` at an unfamiliar POS terminal `7.5 km` away at `06:15 AM` while the father's phone stays at home.
""")

    code("""
state = CustomerRollingState.empty()
base_ts = 1785582000.0
for d in range(10):
    state.update({
        "ts_sec": base_ts + d * 86400 * 3,
        "amount_ngn": 5000.0 if d % 2 == 0 else 10000.0,
        "hour_float": 11.0,
        "terminal_lat": 6.6018,
        "terminal_lon": 3.3515,
        "channel": "ATM_WDL",
        "terminal_id": "IKE_ATM_001",
        "terminal_lga": "Ikeja",
        "distance_from_home_km": 0.8,
        "phone_gps_available": 1,
        "phone_terminal_distance_km": 0.05,
        "guardian_shield_enabled": 1,
        "persona": "RETIREE_ELDERLY",
    })

cases = [
    ("Case 1 (Legit Owner, GPS ON)", {
        "ts_sec": base_ts + 31 * 86400, "amount_ngn": 10000.0, "hour_float": 11.5,
        "terminal_lat": 6.6018, "terminal_lon": 3.3515, "channel": "ATM_WDL",
        "terminal_id": "IKE_ATM_001", "terminal_lga": "Ikeja", "distance_from_home_km": 0.8,
        "phone_gps_available": 1, "phone_terminal_distance_km": 0.04,
        "guardian_shield_enabled": 1, "persona": "RETIREE_ELDERLY",
    }),
    ("Case 2 (Legit Owner, GPS OFF)", {
        "ts_sec": base_ts + 31 * 86400, "amount_ngn": 10000.0, "hour_float": 11.5,
        "terminal_lat": 6.6018, "terminal_lon": 3.3515, "channel": "ATM_WDL",
        "terminal_id": "IKE_ATM_001", "terminal_lga": "Ikeja", "distance_from_home_km": 0.8,
        "phone_gps_available": 0, "phone_terminal_distance_km": -1.0,
        "guardian_shield_enabled": 1, "persona": "RETIREE_ELDERLY",
    }),
    ("Case 3 (Stolen Card + Valid PIN)", {
        "ts_sec": base_ts + 31 * 86400 - 18000, "amount_ngn": 60000.0, "hour_float": 6.25,
        "terminal_lat": 6.5569, "terminal_lon": 3.3292, "channel": "POS_SPEND",
        "terminal_id": "OSH_POS_007", "terminal_lga": "Oshodi-Isolo", "distance_from_home_km": 7.5,
        "phone_gps_available": 1, "phone_terminal_distance_km": 7.2,
        "guardian_shield_enabled": 1, "persona": "RETIREE_ELDERLY",
    }),
]

for name, tx in cases:
    feats = state.compute_features(tx)
    row_df = pd.DataFrame([feats])[FEATURE_COLUMNS]
    row_df["iso_anomaly_score"] = -iso_forest.score_samples(row_df[FEATURE_COLUMNS])
    prob = float(lgbm.predict_proba(row_df[MODEL_FEATURES])[:, 1][0])
    decision = "DECLINE" if prob >= policy.t_decline else ("STEP_UP_CHALLENGE" if prob >= policy.t_challenge else "APPROVE")
    print(f"{name}: risk={prob:.4f} -> {decision}")
    if decision != "APPROVE":
        for r in explainer.explain_row(row_df[MODEL_FEATURES], top_k=3):
            print(f"   - {r['reason']} (impact={r['shap_impact']:+.2f})")
""")

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote notebook -> {output_path}")


if __name__ == "__main__":
    build_notebook(Path(__file__).resolve().parents[1] / "notebooks" / "02_feature_engineering_and_ml.ipynb")
