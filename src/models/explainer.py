"""SHAP explainability translating LightGBM risk drivers into Nigerian bank reason codes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from src.features.engineer import HUMAN_REASON_MAP


class FraudExplainer:
    """Produces human-readable reason codes for CBN audit and fraud analyst review."""

    def __init__(self, lgbm_model: Any, feature_columns: list[str]) -> None:
        self.feature_columns = feature_columns
        self.explainer = shap.TreeExplainer(lgbm_model)

    def explain_row(self, row_df: pd.DataFrame, top_k: int = 3) -> list[dict[str, Any]]:
        """Return top_k positive risk drivers for a single-row DataFrame."""
        shap_vals = self.explainer.shap_values(row_df[self.feature_columns])
        # Handle binary classifier output variants in different SHAP/LightGBM versions
        if isinstance(shap_vals, list):
            vals = np.asarray(shap_vals[-1], dtype=float)[0]
        else:
            arr = np.asarray(shap_vals, dtype=float)
            vals = arr[0, :, 1] if arr.ndim == 3 else arr[0]

        contributions = []
        for idx, feat in enumerate(self.feature_columns):
            impact = float(vals[idx])
            if impact <= 0:
                continue
            contributions.append(
                {
                    "feature": feat,
                    "value": round(float(row_df.iloc[0][feat]), 4),
                    "shap_impact": round(impact, 4),
                    "reason": HUMAN_REASON_MAP.get(feat, feat),
                }
            )

        contributions.sort(key=lambda x: x["shap_impact"], reverse=True)
        return contributions[:top_k]

    def global_importance(self, X_sample: pd.DataFrame, top_k: int = 10) -> list[dict[str, Any]]:
        """Compute mean absolute SHAP importance across a sample DataFrame."""
        shap_vals = self.explainer.shap_values(X_sample[self.feature_columns])
        if isinstance(shap_vals, list):
            arr = np.asarray(shap_vals[-1], dtype=float)
        else:
            raw = np.asarray(shap_vals, dtype=float)
            arr = raw[:, :, 1] if raw.ndim == 3 else raw

        mean_abs = np.mean(np.abs(arr), axis=0)
        ranking = [
            {
                "feature": feat,
                "mean_abs_shap": round(float(mean_abs[i]), 4),
                "description": HUMAN_REASON_MAP.get(feat, feat),
            }
            for i, feat in enumerate(self.feature_columns)
        ]
        ranking.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
        return ranking[:top_k]
