"""SentinelPIN Phase 4 Interactive Demo Dashboard (ATM/POS + Owner Phone + Fraud Analyst)."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dashboard.client import NIGERIAN_TERMINAL_PRESETS, SentinelClient

st.set_page_config(
    page_title="SentinelPIN — Nigerian Card Fraud & Step-Up Engine",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_client() -> SentinelClient:
    api_url = os.getenv("SENTINEL_API_URL", "http://localhost:8000")
    return SentinelClient(
        api_url=api_url,
        bundle_path=ROOT / "artifacts" / "models" / "sentinel_bundle.joblib",
    )


def load_eval_report() -> dict | None:
    p = ROOT / "artifacts" / "reports" / "evaluation_report.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _init_session() -> None:
    defaults = {
        "history": [],
        "last_response": None,
        "pending_challenge": None,
        "customer_id": "PAPA_EMEKA_001",
        "persona": "RETIREE_ELDERLY",
        "channel": "ATM_WDL",
        "amount_ngn": 10000.0,
        "terminal_label": "IKE_ATM_001 (Ikeja, Lagos)",
        "pin_valid": True,
        "phone_gps": True,
        "phone_dist": 0.05,
        "guardian": True,
        "tx_hour": 11,
        "tx_min": 0,
        "naira_protected": 0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset(
    channel: str,
    amount: float,
    terminal_label: str,
    phone_gps: bool,
    phone_dist: float,
    hour: int,
    minute: int,
    pin_valid: bool = True,
) -> None:
    st.session_state["channel"] = channel
    st.session_state["amount_ngn"] = amount
    st.session_state["terminal_label"] = terminal_label
    st.session_state["phone_gps"] = phone_gps
    st.session_state["phone_dist"] = phone_dist
    st.session_state["tx_hour"] = hour
    st.session_state["tx_min"] = minute
    st.session_state["pin_valid"] = pin_valid


def _record_tx(resp: dict, req_payload: dict) -> None:
    st.session_state["last_response"] = resp
    if resp["decision"] in ("STEP_UP_CHALLENGE", "DECLINE"):
        st.session_state["naira_protected"] += float(req_payload["amount_ngn"])
    if resp["decision"] == "STEP_UP_CHALLENGE" and resp.get("challenge_id"):
        st.session_state["pending_challenge"] = {
            "challenge_id": resp["challenge_id"],
            "tx_id": resp["tx_id"],
            "customer_id": resp["customer_id"],
            "amount_ngn": req_payload["amount_ngn"],
            "terminal_id": req_payload["terminal_id"],
            "terminal_lga": req_payload["terminal_lga"],
            "channels": resp.get("challenge_channels", []),
            "risk_score": resp["risk_score"],
        }
    st.session_state["history"].insert(
        0,
        {
            "tx_id": resp["tx_id"],
            "customer_id": resp["customer_id"],
            "channel": req_payload["channel"],
            "terminal": f"{req_payload['terminal_id']} ({req_payload['terminal_lga']})",
            "amount_ngn": req_payload["amount_ngn"],
            "decision": resp["decision"],
            "iso8583": resp["iso8583_code"],
            "risk_score": resp["risk_score"],
            "latency_ms": resp["latency_ms"],
        },
    )


def main() -> None:
    _init_session()
    client = get_client()
    health = client.health()
    report = load_eval_report()

    st.title("🛡️ SentinelPIN — Nigerian Card Fraud & Step-Up Authorization Engine")
    st.caption(
        "Stopping authorized-credential ATM/POS theft (stolen card + valid PIN) via behavioral baselines, "
        "rolling velocity, phone co-location, and inclusive App/USSD step-up holds."
    )

    # Top KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Engine Mode", "FastAPI Live" if client.mode == "api" else "Embedded Scorer")
    k2.metric("State Store", health["state_store"]["backend"].upper())
    if report:
        tm = report["test_metrics"]
        k3.metric("Hold-Out PR-AUC", f"{tm['pr_auc']:.4f}")
        k4.metric(
            "Insider-Theft Recall",
            f"{tm['challenge_tier']['recall_by_fraud_type'].get('PIN_KNOWN_INSIDER_THEFT', 0)*100:.1f}%",
        )
    else:
        k3.metric("Challenge Threshold", f"{health['thresholds']['t_challenge']:.2f}")
        k4.metric("Decline Threshold", f"{health['thresholds']['t_decline']:.2f}")
    k5.metric("Session Naira Protected", f"₦{st.session_state['naira_protected']:,.0f}")

    # Sidebar: Quick Demo Scenarios
    with st.sidebar:
        st.header("🎯 1-Click Demo Scenarios")
        cid = st.text_input("Active Customer ID", key="customer_id")

        if st.button("1. Seed Papa Emeka's Baseline (5 Normal Tx)", use_container_width=True, type="primary"):
            seeded = client.seed_retiree_baseline(cid, count=5)
            for s in seeded:
                st.session_state["history"].insert(
                    0,
                    {
                        "tx_id": s["tx_id"],
                        "customer_id": cid,
                        "channel": "ATM_WDL",
                        "terminal": "IKE_ATM_001 (Ikeja)",
                        "amount_ngn": 10000.0,
                        "decision": s["decision"],
                        "iso8583": s["iso8583_code"],
                        "risk_score": s["risk_score"],
                        "latency_ms": s["latency_ms"],
                    },
                )
            st.success(f"Seeded 5 legitimate ATM withdrawals for {cid}.")

        st.divider()
        st.subheader("Load Attack / Edge-Case Presets")
        if st.button("✅ Legit Owner (Home ATM, GPS ON)", use_container_width=True):
            _apply_preset("ATM_WDL", 10000.0, "IKE_ATM_001 (Ikeja, Lagos)", True, 0.05, 11, 30)
        if st.button("📵 Feature Phone Owner (GPS OFF)", use_container_width=True):
            _apply_preset("ATM_WDL", 10000.0, "IKE_ATM_001 (Ikeja, Lagos)", False, -1.0, 11, 30)
        if st.button("⚠️ Stolen Card + Valid PIN (Step-Up Hold)", use_container_width=True):
            _apply_preset("POS_SPEND", 25000.0, "OSH_POS_007 (Oshodi-Isolo, Lagos)", True, 1.2, 14, 0)
        if st.button("🚨 5:15 AM Drain Attack (Hard Decline)", use_container_width=True):
            _apply_preset("POS_SPEND", 65000.0, "OSH_POS_007 (Oshodi-Isolo, Lagos)", True, 7.2, 5, 15)
        if st.button("✈️ Out-of-State Clone (Abuja)", use_container_width=True):
            _apply_preset("ATM_WDL", 80000.0, "WUS_ATM_003 (Wuse, Abuja FCT)", True, 530.0, 13, 20)

        st.divider()
        if st.button("🔓 Unfreeze Customer Card", use_container_width=True):
            client.unfreeze(cid)
            st.info(f"Card unfrozen for {cid}.")

    # Main 2-column Simulator: Left = ATM/POS Switch, Right = Owner's Phone + State
    col_atm, col_phone = st.columns([1.25, 1.0])

    with col_atm:
        st.subheader("🏧 1. ATM / POS Terminal Switch")
        with st.form("authorize_form"):
            c1, c2 = st.columns(2)
            persona = c1.selectbox(
                "Customer Persona",
                ["RETIREE_ELDERLY", "SALARY_EARNER", "POS_AGENT_TRADER", "DIGITAL_WALLET_YOUTH"],
                key="persona",
            )
            channel = c2.selectbox(
                "Channel",
                ["ATM_WDL", "POS_SPEND", "TRANSFER_OUT", "BILLS_AIRTIME"],
                key="channel",
            )

            c3, c4 = st.columns(2)
            amount = c3.number_input("Amount (₦)", min_value=100.0, max_value=500000.0, step=1000.0, key="amount_ngn")
            terminal_label = c4.selectbox("Terminal & LGA", list(NIGERIAN_TERMINAL_PRESETS.keys()), key="terminal_label")

            c5, c6, c7 = st.columns(3)
            pin_valid = c5.checkbox("PIN Valid (HSM Verified)", key="pin_valid")
            phone_gps = c6.checkbox("Phone GPS Available", key="phone_gps")
            guardian = c7.checkbox("Guardian Shield On", key="guardian")

            c8, c9, c10 = st.columns(3)
            phone_dist = c8.number_input(
                "Phone-to-Terminal Dist (km)",
                min_value=-1.0,
                max_value=1000.0,
                step=0.5,
                key="phone_dist",
                help="Use -1.0 when phone GPS is unavailable.",
            )
            tx_hour = c9.number_input("Hour (0-23)", min_value=0, max_value=23, key="tx_hour")
            tx_min = c10.number_input("Minute (0-59)", min_value=0, max_value=59, key="tx_min")

            submitted = st.form_submit_button("💳 Send ISO 8583 Authorization", use_container_width=True, type="primary")

        if submitted:
            term = NIGERIAN_TERMINAL_PRESETS[terminal_label]
            tx_ts = datetime(2026, 12, 2, int(tx_hour), int(tx_min), 0, tzinfo=timezone.utc)
            req_payload = {
                "customer_id": st.session_state["customer_id"],
                "persona": persona,
                "channel": channel,
                "amount_ngn": float(amount),
                "pin_valid": bool(pin_valid),
                "terminal_id": term["terminal_id"],
                "terminal_lga": term["terminal_lga"],
                "terminal_state": term["terminal_state"],
                "terminal_lat": term["terminal_lat"],
                "terminal_lon": term["terminal_lon"],
                "home_lga": "Ikeja",
                "distance_from_home_km": term["dist_home"],
                "phone_gps_available": bool(phone_gps),
                "phone_terminal_distance_km": float(phone_dist) if phone_gps else -1.0,
                "guardian_shield_enabled": bool(guardian),
                "timestamp": tx_ts.isoformat(),
            }
            resp = client.authorize(req_payload)
            _record_tx(resp, req_payload)

        last = st.session_state.get("last_response")
        if last:
            dec = last["decision"]
            banner = f"ISO {last['iso8583_code']} — {dec} | Risk: {last['risk_score']:.4f} | Latency: {last['latency_ms']} ms"
            if dec == "APPROVE":
                st.success(f"✅ {banner} ({last['iso8583_description']})")
            elif dec == "STEP_UP_CHALLENGE":
                st.warning(f"⚠️ {banner} — Challenge ID: `{last['challenge_id']}`")
            else:
                st.error(f"🛑 {banner} ({last['iso8583_description']})")

    with col_phone:
        st.subheader("📱 2. Owner Phone / USSD `*999#` Challenge")
        pending = st.session_state.get("pending_challenge")
        if pending:
            st.warning(
                f"**Pending Hold (`{pending['challenge_id']}`)**\n\n"
                f"Attempted debit of **₦{pending['amount_ngn']:,.0f}** at **{pending['terminal_id']} ({pending['terminal_lga']})**.\n\n"
                f"Channels dispatched: `{', '.join(pending['channels'])}`"
            )
            method = st.selectbox(
                "Owner Verification Channel",
                ["APP_BIOMETRIC_PUSH", "USSD_CALLBACK", "GUARDIAN_APPROVAL"],
            )
            b1, b2 = st.columns(2)
            if b1.button("✅ Yes, It's Me (Approve)", use_container_width=True):
                res = client.respond_challenge(pending["challenge_id"], "APPROVE", method)
                st.session_state["pending_challenge"] = None
                st.success(f"Approved! ISO {res['iso8583_code']} — {res['iso8583_description']}")
            if b2.button("🛑 No! Freeze Card Now", use_container_width=True, type="primary"):
                res = client.respond_challenge(pending["challenge_id"], "BLOCK_CARD", method)
                st.session_state["pending_challenge"] = None
                st.error(f"Card Frozen! ISO {res['iso8583_code']} — Future withdrawals blocked.")
        else:
            st.info("No pending Step-Up Challenge. Trigger a moderate anomaly (or 3 rapid withdrawals) to see the live phone/USSD prompt.")

        st.markdown("#### Customer Rolling State (Redis / Memory)")
        snap = client.customer_state(st.session_state["customer_id"])
        s1, s2, s3 = st.columns(3)
        s1.metric("Prior Approved Tx", snap["prior_tx_count"])
        s2.metric("Seen Terminals", snap["seen_terminals_count"])
        s3.metric("Card Frozen", "YES 🔒" if snap["card_frozen"] else "NO")
        st.caption(f"Seen LGAs: {', '.join(snap['seen_lgas']) or 'None yet'} | 1h Tx Count: {snap['tx_count_1h']}")

    # Bottom Analyst Console: SHAP Explainability + Audit Table + Holdout Benchmark
    st.divider()
    st.subheader("🔍 3. Bank Fraud Analyst Console (SHAP Explainability & Switch Audit Log)")

    c_shap, c_log = st.columns([1.0, 1.25])
    with c_shap:
        if last and last.get("reasons"):
            reasons_df = pd.DataFrame(last["reasons"])
            fig = px.bar(
                reasons_df.iloc[::-1],
                x="shap_impact",
                y="reason",
                orientation="h",
                title=f"SHAP Risk Drivers for {last['tx_id']}",
                labels={"shap_impact": "Log-Odds SHAP Impact (+)", "reason": ""},
                color="shap_impact",
                color_continuous_scale="Reds",
            )
            fig.update_layout(height=300, showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Flagged transactions (`STEP_UP_CHALLENGE` or `DECLINE`) display their plain-English SHAP reason breakdown here.")

    with c_log:
        if st.session_state["history"]:
            hist_df = pd.DataFrame(st.session_state["history"])
            st.dataframe(hist_df, use_container_width=True, height=300)
        else:
            st.info("No transactions sent yet. Click **Seed Papa Emeka's Baseline** in the sidebar to begin.")

    if report:
        with st.expander("📊 Hold-Out Model Benchmark (29,774 Future Test Transactions)"):
            tm = report["test_metrics"]
            st.json(
                {
                    "roc_auc": tm["roc_auc"],
                    "pr_auc": tm["pr_auc"],
                    "challenge_tier": tm["challenge_tier"],
                    "decline_tier": tm["decline_tier"],
                    "business_impact_ngn": tm["business_impact_ngn"],
                }
            )


if __name__ == "__main__":
    main()
