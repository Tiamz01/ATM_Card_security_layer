"""Unit tests for Nigerian narration classification and amount parsing."""

from __future__ import annotations

from src.calibration.bank_adapters import _parse_amount, classify_nigerian_narration


def test_parse_amount_handles_naira_and_signs() -> None:
    assert _parse_amount("₦4,892,719.22") == 4892719.22
    assert _parse_amount("+50,000.00") == 50000.0
    assert _parse_amount("-1,500.00") == 1500.0
    assert _parse_amount("0.00") is None
    assert _parse_amount("") is None


def test_classify_nigerian_channels() -> None:
    assert classify_nigerian_narration("ATM WDL GTB IKEJA", "DEBIT") == "ATM_WDL"
    assert classify_nigerian_narration("ATM WD RCH 01-Jan-2024@AKOWONJO", "DEBIT") == "BANK_FEES_LEVIES"
    assert classify_nigerian_narration("POS PUR JUSTRITE SUPERMARKET", "DEBIT") == "POS_SPEND"
    assert classify_nigerian_narration("ALAT NIP TRANSFER TO OPAY- JOHN DOE", "DEBIT") == "TRANSFER_OUT"
    assert classify_nigerian_narration("VAT ALAT NIP TRANSFER", "DEBIT") == "BANK_FEES_LEVIES"
    assert classify_nigerian_narration("Top up Airtime", "DEBIT") == "BILLS_AIRTIME"
    assert classify_nigerian_narration("Received from AISHAT", "CREDIT") == "TRANSFER_IN"
    assert classify_nigerian_narration("VATCHARGES", "DEBIT") == "BANK_FEES_LEVIES"
    assert classify_nigerian_narration("UNBLOCK/LIEN LIFT FROM POS/WEB WEB PUR Google", "DEBIT") == "POS_SPEND"
    assert classify_nigerian_narration("Transfer from SOMEONE", "DEBIT", explicit_channel="POS") == "POS_SPEND"
    assert classify_nigerian_narration("OPay | AirTime Commission", "CREDIT") == "TRANSFER_IN"
    assert _parse_amount(".50") == 0.50
    assert _parse_amount("--") is None
