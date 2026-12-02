"""FastAPI application exposing SentinelPIN real-time authorization & step-up endpoints."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from src.api.schemas import (
    AuthorizationRequest,
    AuthorizationResponse,
    ChallengeResolutionRequest,
    ChallengeResolutionResponse,
    CustomerStateResponse,
)
from src.api.scorer import RealTimeFraudScorer
from src.api.state_store import create_state_store
from src.pipeline.config import PipelineConfig


def create_app(bundle_path: Path | None = None, redis_url: str | None = None) -> FastAPI:
    """Create configured FastAPI instance (cleanly testable without global side effects)."""
    cfg = PipelineConfig.load()
    resolved_bundle = bundle_path or Path(os.getenv("SENTINEL_MODEL_BUNDLE_PATH", cfg.model_bundle_path))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = create_state_store(redis_url=redis_url)
        app.state.store = store
        app.state.scorer = RealTimeFraudScorer(bundle_path=resolved_bundle, state_store=store)
        yield

    app = FastAPI(
        title="SentinelPIN Real-Time Authorization Gateway",
        description=(
            "Sub-50ms behavioral fraud scoring and step-up verification API for Nigerian "
            "ATM/POS card-present and mobile channels."
        ),
        version="3.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        scorer: RealTimeFraudScorer = app.state.scorer
        return {
            "status": "ok",
            "model_version": scorer.model_version,
            "thresholds": {"t_challenge": scorer.t_challenge, "t_decline": scorer.t_decline},
            "state_store": app.state.store.ping(),
        }

    @app.post("/v1/authorize", response_model=AuthorizationResponse)
    def authorize_transaction(payload: AuthorizationRequest) -> AuthorizationResponse:
        scorer: RealTimeFraudScorer = app.state.scorer
        return scorer.authorize(payload)

    @app.post("/v1/challenge/respond", response_model=ChallengeResolutionResponse)
    def respond_to_challenge(payload: ChallengeResolutionRequest) -> ChallengeResolutionResponse:
        scorer: RealTimeFraudScorer = app.state.scorer
        res = scorer.resolve_challenge(payload)
        if res is None:
            raise HTTPException(status_code=404, detail="Challenge ID not found or expired.")
        return res

    @app.get("/v1/customers/{customer_id}/state", response_model=CustomerStateResponse)
    def get_customer_state(customer_id: str) -> CustomerStateResponse:
        scorer: RealTimeFraudScorer = app.state.scorer
        return scorer.get_customer_snapshot(customer_id)

    @app.post("/v1/customers/{customer_id}/unfreeze")
    def unfreeze_card(customer_id: str) -> dict[str, Any]:
        app.state.store.set_card_frozen(customer_id, False)
        return {"customer_id": customer_id, "card_frozen": False}

    return app


app = create_app()
