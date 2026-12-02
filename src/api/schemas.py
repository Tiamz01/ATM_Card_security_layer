"""Pydantic v2 request/response contracts and ISO 8583 mappings for SentinelPIN API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

ChannelType = Literal["ATM_WDL", "POS_SPEND", "TRANSFER_OUT", "BILLS_AIRTIME"]
PersonaType = Literal["RETIREE_ELDERLY", "SALARY_EARNER", "POS_AGENT_TRADER", "DIGITAL_WALLET_YOUTH"]
DecisionType = Literal["APPROVE", "STEP_UP_CHALLENGE", "DECLINE"]


ISO8583_CODES: dict[str, tuple[str, str]] = {
    "APPROVE": ("00", "Approved or completed successfully"),
    "STEP_UP_CHALLENGE": ("65", "Additional customer authentication required (Step-Up Hold)"),
    "DECLINE": ("59", "Suspected fraud — debit declined and soft-lock triggered"),
    "INVALID_PIN": ("55", "Incorrect PIN"),
    "CARD_FROZEN": ("59", "Card frozen by owner — transaction blocked"),
}


class AuthorizationRequest(BaseModel):
    """Simulated ATM/POS/Switch authorization payload entering the issuer bank."""

    tx_id: str | None = Field(default=None, description="Optional switch transaction reference")
    customer_id: str = Field(..., examples=["NG_CUST_00042"])
    persona: PersonaType = Field(default="RETIREE_ELDERLY")
    channel: ChannelType = Field(default="ATM_WDL")
    amount_ngn: float = Field(..., gt=0.0, examples=[60000.0])
    pin_valid: bool = Field(default=True)
    terminal_id: str = Field(..., examples=["OSH_POS_007"])
    terminal_lga: str = Field(..., examples=["Oshodi-Isolo"])
    terminal_state: str = Field(default="Lagos")
    terminal_lat: float = Field(..., examples=[6.5569])
    terminal_lon: float = Field(..., examples=[3.3292])
    home_lga: str = Field(default="Ikeja")
    distance_from_home_km: float = Field(..., ge=0.0, examples=[7.5])
    phone_gps_available: bool = Field(default=True)
    phone_terminal_distance_km: float = Field(default=-1.0, description="-1.0 when owner phone GPS is unavailable")
    guardian_shield_enabled: bool = Field(default=False)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    update_state_on_approve: bool = Field(default=True)


class RiskReason(BaseModel):
    feature: str
    value: float
    shap_impact: float
    reason: str


class AuthorizationResponse(BaseModel):
    tx_id: str
    customer_id: str
    decision: DecisionType
    iso8583_code: str
    iso8583_description: str
    risk_score: float
    iso_anomaly_score: float
    latency_ms: float
    challenge_id: str | None = None
    challenge_channels: list[str] = Field(default_factory=list)
    reasons: list[RiskReason] = Field(default_factory=list)
    card_frozen: bool = False
    model_version: str


class ChallengeResolutionRequest(BaseModel):
    challenge_id: str
    action: Literal["APPROVE", "BLOCK_CARD"]
    verification_method: Literal["APP_BIOMETRIC_PUSH", "USSD_CALLBACK", "GUARDIAN_APPROVAL"] = "APP_BIOMETRIC_PUSH"


class ChallengeResolutionResponse(BaseModel):
    challenge_id: str
    tx_id: str
    customer_id: str
    final_decision: Literal["APPROVE", "DECLINE"]
    iso8583_code: str
    iso8583_description: str
    card_frozen: bool


class CustomerStateResponse(BaseModel):
    customer_id: str
    card_frozen: bool
    prior_tx_count: int
    seen_terminals_count: int
    seen_lgas: list[str]
    tx_count_1h: int
    tx_count_24h: int
    amount_sum_24h: float
