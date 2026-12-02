"""Real-time scoring engine combining causal features, IsolationForest, LightGBM, and SHAP."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.api.schemas import (
    ISO8583_CODES,
    AuthorizationRequest,
    AuthorizationResponse,
    ChallengeResolutionRequest,
    ChallengeResolutionResponse,
    CustomerStateResponse,
    RiskReason,
)
from src.api.state_store import StateStore
from src.features.engineer import FEATURE_COLUMNS, CustomerRollingState
from src.models.explainer import FraudExplainer
from src.models.trainer import MODEL_FEATURES


def _request_to_tx_dict(req: AuthorizationRequest, state: CustomerRollingState) -> dict[str, Any]:
    ts = req.timestamp
    ts_sec = ts.timestamp()
    hour_float = ts.hour + ts.minute / 60.0
    is_new_term = 0 if req.terminal_id in state.seen_terminals else 1
    is_new_lga = 0 if req.terminal_lga in state.seen_lgas else 1
    return {
        "ts_sec": ts_sec,
        "amount_ngn": req.amount_ngn,
        "hour_float": hour_float,
        "terminal_lat": req.terminal_lat,
        "terminal_lon": req.terminal_lon,
        "channel": req.channel,
        "terminal_id": req.terminal_id,
        "terminal_lga": req.terminal_lga,
        "distance_from_home_km": req.distance_from_home_km,
        "is_new_terminal": is_new_term,
        "is_new_lga": is_new_lga,
        "phone_gps_available": 1 if req.phone_gps_available else 0,
        "phone_terminal_distance_km": req.phone_terminal_distance_km if req.phone_gps_available else -1.0,
        "guardian_shield_enabled": 1 if req.guardian_shield_enabled else 0,
        "persona": req.persona,
    }


class RealTimeFraudScorer:
    """Sub-50ms authorization scorer backed by sentinel_bundle.joblib and StateStore."""

    def __init__(self, bundle_path: Path, state_store: StateStore) -> None:
        if not bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found at {bundle_path}. Run training first.")
        bundle = joblib.load(bundle_path)
        self.model_version: str = str(bundle.get("model_version", "2.0.0"))
        self.iso_forest = bundle["iso_forest"]
        self.lgbm_model = bundle["lgbm_model"]
        self.t_challenge: float = float(bundle["t_challenge"])
        self.t_decline: float = float(bundle["t_decline"])
        self.explainer = FraudExplainer(self.lgbm_model, MODEL_FEATURES)
        self.store = state_store

    def authorize(self, req: AuthorizationRequest) -> AuthorizationResponse:
        t0 = time.perf_counter()
        tx_id = req.tx_id or f"SW_{uuid.uuid4().hex[:10].upper()}"

        if not req.pin_valid:
            code, desc = ISO8583_CODES["INVALID_PIN"]
            return AuthorizationResponse(
                tx_id=tx_id,
                customer_id=req.customer_id,
                decision="DECLINE",
                iso8583_code=code,
                iso8583_description=desc,
                risk_score=1.0,
                iso_anomaly_score=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                model_version=self.model_version,
            )

        if self.store.is_card_frozen(req.customer_id):
            code, desc = ISO8583_CODES["CARD_FROZEN"]
            return AuthorizationResponse(
                tx_id=tx_id,
                customer_id=req.customer_id,
                decision="DECLINE",
                iso8583_code=code,
                iso8583_description=desc,
                risk_score=1.0,
                iso_anomaly_score=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                card_frozen=True,
                model_version=self.model_version,
            )

        state = self.store.get_customer_state(req.customer_id)
        tx_dict = _request_to_tx_dict(req, state)
        feats = state.compute_features(tx_dict)

        row_df = pd.DataFrame([feats])[FEATURE_COLUMNS]
        iso_score = float(-self.iso_forest.score_samples(row_df[FEATURE_COLUMNS])[0])
        row_df["iso_anomaly_score"] = iso_score
        risk_prob = float(self.lgbm_model.predict_proba(row_df[MODEL_FEATURES])[:, 1][0])

        # Guardian Shield lowers step-up tolerance slightly for vulnerable/protected accounts
        effective_challenge_thr = self.t_challenge * (0.75 if req.guardian_shield_enabled else 1.0)

        if risk_prob >= self.t_decline:
            decision = "DECLINE"
            reasons = [RiskReason(**r) for r in self.explainer.explain_row(row_df[MODEL_FEATURES], top_k=3)]
            challenge_id = None
            challenge_channels: list[str] = []
        elif risk_prob >= effective_challenge_thr:
            decision = "STEP_UP_CHALLENGE"
            reasons = [RiskReason(**r) for r in self.explainer.explain_row(row_df[MODEL_FEATURES], top_k=3)]
            challenge_id = f"CHL_{uuid.uuid4().hex[:10].upper()}"
            challenge_channels = ["APP_BIOMETRIC_PUSH", "USSD_CALLBACK_*999#"]
            if req.guardian_shield_enabled:
                challenge_channels.append("GUARDIAN_ALERT")
            self.store.save_challenge(
                challenge_id,
                {"tx_id": tx_id, "customer_id": req.customer_id, "tx_dict": tx_dict},
                ttl_seconds=300,
            )
        else:
            decision = "APPROVE"
            reasons = []
            challenge_id = None
            challenge_channels = []
            if req.update_state_on_approve:
                state.update(tx_dict)
                self.store.save_customer_state(req.customer_id, state)

        code, desc = ISO8583_CODES[decision]
        return AuthorizationResponse(
            tx_id=tx_id,
            customer_id=req.customer_id,
            decision=decision,
            iso8583_code=code,
            iso8583_description=desc,
            risk_score=round(risk_prob, 4),
            iso_anomaly_score=round(iso_score, 4),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            challenge_id=challenge_id,
            challenge_channels=challenge_channels,
            reasons=reasons,
            card_frozen=False,
            model_version=self.model_version,
        )

    def resolve_challenge(self, req: ChallengeResolutionRequest) -> ChallengeResolutionResponse | None:
        pending = self.store.pop_challenge(req.challenge_id)
        if not pending:
            return None

        customer_id = str(pending["customer_id"])
        tx_id = str(pending["tx_id"])

        if req.action == "APPROVE":
            state = self.store.get_customer_state(customer_id)
            state.update(pending["tx_dict"])
            self.store.save_customer_state(customer_id, state)
            code, desc = ISO8583_CODES["APPROVE"]
            return ChallengeResolutionResponse(
                challenge_id=req.challenge_id,
                tx_id=tx_id,
                customer_id=customer_id,
                final_decision="APPROVE",
                iso8583_code=code,
                iso8583_description=f"{desc} via {req.verification_method}",
                card_frozen=False,
            )

        self.store.set_card_frozen(customer_id, True)
        code, desc = ISO8583_CODES["CARD_FROZEN"]
        return ChallengeResolutionResponse(
            challenge_id=req.challenge_id,
            tx_id=tx_id,
            customer_id=customer_id,
            final_decision="DECLINE",
            iso8583_code=code,
            iso8583_description=desc,
            card_frozen=True,
        )

    def get_customer_snapshot(self, customer_id: str) -> CustomerStateResponse:
        state = self.store.get_customer_state(customer_id)
        state._evict(time.time())
        return CustomerStateResponse(
            customer_id=customer_id,
            card_frozen=self.store.is_card_frozen(customer_id),
            prior_tx_count=state.prior_count,
            seen_terminals_count=len(state.seen_terminals),
            seen_lgas=sorted(state.seen_lgas),
            tx_count_1h=len(state.window_1h),
            tx_count_24h=len(state.window_24h),
            amount_sum_24h=round(float(sum(x[1] for x in state.window_24h)), 2),
        )
