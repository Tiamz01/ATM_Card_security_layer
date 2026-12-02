"""Bank-specific and generic PDF statement adapters for Nigerian banks.

Supported dedicated adapters:
- PalmPay (table extraction, exact timestamps)
- OPay (word-coordinate extraction, exact timestamps + channel column)
- Wema Bank / ALAT (word-coordinate extraction, wrapped DD-Mon- / YYYY dates)
- GTBank (multi-page table extraction)
- Generic Nigerian statement fallback

All adapters extract ONLY structured, anonymized transaction events
(timestamp/date, direction, amount_ngn, category, has_exact_time) and
never retain customer names, account numbers, BVN, or counterparty PII.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pdfplumber


@dataclass(frozen=True)
class ParsedTransaction:
    """Normalized, PII-free transaction record extracted from a statement."""

    timestamp: datetime
    has_exact_time: bool
    direction: str  # "DEBIT" or "CREDIT"
    amount_ngn: float
    category: str
    source_bank: str


_WEMA_DATE_PREFIX_RE = re.compile(r"^(\d{1,2}-[A-Za-z]{3}-)$")
_WEMA_YEAR_RE = re.compile(r"^(20\d{2})$")
_PALMPAY_DT_RE = re.compile(r"^(\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}:\d{2}\s+(?:AM|PM))$")
_GTB_DATE_RE = re.compile(r"^(\d{1,2}-[A-Za-z]{3}-\d{4})$")
_OPAY_DATE_TOKEN_RE = re.compile(r"^\d{1,2}$")
_OPAY_MONTH_RE = re.compile(r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)$")
_OPAY_TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2}$")


def _parse_amount(raw: str | None) -> float | None:
    if not raw:
        return None
    cleaned = raw.replace("₦", "").replace("NGN", "").replace(",", "").strip()
    if cleaned in ("--", "-", ""):
        return None
    cleaned = cleaned.lstrip("+").strip()
    if cleaned.startswith("-"):
        cleaned = cleaned[1:].strip()
    try:
        val = float(cleaned)
        return val if val > 0 else None
    except ValueError:
        return None


def classify_nigerian_narration(narration: str, direction: str, explicit_channel: str | None = None) -> str:
    """Map raw Nigerian bank narration (+ optional channel tag) to a PII-free category."""
    text = (narration or "").lower()
    chan = (explicit_channel or "").strip().lower()

    if any(
        k in text
        for k in (
            "vat ",
            "vat-",
            "vatcharges",
            "comm ",
            "commission",
            "stamp dut",
            "emtl",
            "sms alert",
            "levy",
            "card maint",
            "charge",
            "charges",
            "wd rch",
            "atm wd rch",
            "remote chg",
            "fee",
        )
    ):
        # OPay sometimes says "AirTime Commission" on CREDIT (cashback)
        if direction == "CREDIT" and "commission" in text:
            return "TRANSFER_IN"
        return "BANK_FEES_LEVIES"

    if chan == "atm" or any(k in text for k in ("atm wd", "atm trf", "atm/", "atm wdl", "cash withdrawal", "cwdr")):
        return "TRANSFER_IN" if direction == "CREDIT" else "ATM_WDL"

    if any(
        k in text
        for k in (
            "airtime",
            "mobile data",
            "dataalat",
            "data ",
            "top up",
            "electricity",
            "ikedc",
            "ekedc",
            "aedc",
            "ibedc",
            "dstv",
            "gotv",
            "startimes",
            "cable",
            "bet",
            "recharge",
            "utility",
        )
    ):
        return "BILLS_AIRTIME"

    if chan == "pos" or re.search(r"\bpos\b", text) or any(
        k in text
        for k in (
            "pos/",
            "pos pur",
            "pos/web",
            "web pur",
            "web/",
            "card payment",
            "justrite",
            "supermarket",
            "mart",
            "store",
            "pharmacy",
            "merchant",
            "paystack",
            "flutterwave",
            "moniepoint",
        )
    ):
        if direction == "CREDIT":
            return "TRANSFER_IN"
        if "nip transfer to" not in text and "transfer to" not in text:
            return "POS_SPEND"
        if chan == "pos":
            return "POS_SPEND"

    if any(k in text for k in ("auto deduct", "installment", "loan", "interest", "spend and save", "stash", "flexi", "cashbox", "owealth")):
        return "LOAN_SAVINGS"

    if direction == "CREDIT":
        return "TRANSFER_IN"

    if any(k in text for k in ("nip", "transfer to", "send to", "trf", "sent to", "outward", "bank transfer", "transfer")):
        return "TRANSFER_OUT"

    return "POS_SPEND" if "pos" in text else "OTHER_DEBIT"


def detect_bank_format(pdf_path: Path) -> str:
    """Inspect page 0 structural headers to identify which Nigerian bank statement adapter to use."""
    with pdfplumber.open(pdf_path) as pdf:
        if not pdf.pages:
            return "generic"
        first_text = (pdf.pages[0].extract_text() or "").lower()

    if "money in (ngn)" in first_text and "money out (ngn)" in first_text:
        return "palmpay"
    if "trans. time" in first_text and "balance after(₦)" in first_text:
        return "opay"
    if ("trans. date" in first_text and "originating branch" in first_text) or "guaranty trust bank" in first_text:
        return "gtb"
    if ("credit(₦)" in first_text and "debit(₦)" in first_text) and "balance after(₦)" not in first_text:
        return "wema"
    if "wema bank" in first_text or "alat by wema" in first_text:
        return "wema"
    return "generic"


def parse_palmpay_pdf(pdf_path: Path) -> list[ParsedTransaction]:
    """Parse PalmPay PDF statement using table extraction (exact timestamps preserved)."""
    records: list[ParsedTransaction] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables() or []:
                for row in table:
                    cells = [re.sub(r"\s+", " ", str(c)).strip() for c in row if c and str(c).strip()]
                    if len(cells) < 3:
                        continue
                    dt_match = _PALMPAY_DT_RE.match(cells[0])
                    if not dt_match:
                        continue
                    ts = datetime.strptime(dt_match.group(1), "%m/%d/%Y %I:%M:%S %p")
                    narration = cells[1]

                    direction, amount = None, None
                    for token in cells[2:]:
                        if token.startswith("+"):
                            amt = _parse_amount(token)
                            if amt:
                                direction, amount = "CREDIT", amt
                                break
                        elif token.startswith("-"):
                            amt = _parse_amount(token)
                            if amt:
                                direction, amount = "DEBIT", amt
                                break

                    if direction and amount:
                        records.append(
                            ParsedTransaction(
                                timestamp=ts,
                                has_exact_time=True,
                                direction=direction,
                                amount_ngn=amount,
                                category=classify_nigerian_narration(narration, direction),
                                source_bank="palmpay",
                            )
                        )
    return records


def _find_opay_column_bounds(words: list[dict]) -> dict[str, tuple[float, float]] | None:
    """Locate OPay table columns dynamically from the header row."""
    debit_word = next((w for w in words if w["text"].lower().startswith("debit(")), None)
    if not debit_word:
        return None

    header_y = debit_word["top"]
    header_words = [w for w in words if abs(w["top"] - header_y) <= 5.0]

    hx: dict[str, float] = {}
    for w in header_words:
        t = w["text"].lower()
        if t == "description":
            hx["desc"] = w["x0"]
        elif t.startswith("debit("):
            hx["debit"] = w["x0"]
        elif t.startswith("credit("):
            hx["credit"] = w["x0"]
        elif t == "balance":
            hx["balance"] = w["x0"]
        elif t == "channel":
            hx["channel"] = w["x0"]
        elif t == "reference":
            hx["ref"] = w["x0"]

    if not {"desc", "debit", "credit", "balance", "channel"}.issubset(hx):
        return None
    if not (hx["desc"] < hx["debit"] < hx["credit"] < hx["balance"] < hx["channel"]):
        return None

    return {
        "trans_time": (0.0, hx["desc"] - 48.0),
        "desc": (hx["desc"] - 4.0, hx["debit"] - 8.0),
        "debit": (hx["debit"] - 10.0, hx["credit"] - 6.0),
        "credit": (hx["credit"] - 10.0, hx["balance"] - 6.0),
        "channel": (hx["channel"] - 12.0, hx.get("ref", hx["channel"] + 60.0) - 20.0),
    }


def parse_opay_pdf(pdf_path: Path) -> list[ParsedTransaction]:
    """Parse OPay PDF statement using word-coordinate anchoring (exact timestamps + Channel)."""
    records: list[ParsedTransaction] = []
    default_bounds = {
        "trans_time": (0.0, 118.0),
        "desc": (158.0, 282.0),
        "debit": (282.0, 325.0),
        "credit": (325.0, 366.0),
        "channel": (408.0, 470.0),
    }
    last_bounds = default_bounds

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            words = page.extract_words() or []
            if not words:
                continue

            bounds = _find_opay_column_bounds(words) or last_bounds
            last_bounds = bounds

            # Anchor each transaction on HH:MM:SS in the Trans. Time column
            time_anchors = [
                w
                for w in words
                if w["x0"] < bounds["trans_time"][1] and _OPAY_TIME_RE.match(w["text"])
            ]
            time_anchors.sort(key=lambda w: w["top"])

            for idx, anchor in enumerate(time_anchors):
                prev_top = time_anchors[idx - 1]["top"] if idx > 0 else anchor["top"] - 40.0
                next_top = time_anchors[idx + 1]["top"] if idx + 1 < len(time_anchors) else anchor["top"] + 40.0

                y_min = max(anchor["top"] - 20.0, (prev_top + anchor["top"]) / 2.0)
                y_max = min(anchor["top"] + 20.0, (anchor["top"] + next_top) / 2.0)

                # Words strictly on the timestamp row (+/- 3pt) for date + amounts + channel
                row_words = [w for w in words if abs(w["top"] - anchor["top"]) <= 3.5]
                date_tokens = [
                    w["text"]
                    for w in sorted(row_words, key=lambda x: x["x0"])
                    if w["x0"] < bounds["trans_time"][1] and w["x1"] < anchor["x0"] + 1.0
                ]
                # Expect DD Mon YYYY before HH:MM:SS
                if len(date_tokens) < 3:
                    continue
                date_str = f"{' '.join(date_tokens[-3:])} {anchor['text']}"
                try:
                    ts = datetime.strptime(date_str, "%d %b %Y %H:%M:%S")
                except ValueError:
                    continue

                debit_vals = [
                    _parse_amount(w["text"])
                    for w in row_words
                    if bounds["debit"][0] <= w["x0"] < bounds["debit"][1]
                ]
                credit_vals = [
                    _parse_amount(w["text"])
                    for w in row_words
                    if bounds["credit"][0] <= w["x0"] < bounds["credit"][1]
                ]
                debit_amt = next((v for v in debit_vals if v is not None), None)
                credit_amt = next((v for v in credit_vals if v is not None), None)

                if debit_amt and not credit_amt:
                    direction, amount = "DEBIT", debit_amt
                elif credit_amt and not debit_amt:
                    direction, amount = "CREDIT", credit_amt
                else:
                    continue

                channel_tokens = [
                    w["text"]
                    for w in row_words
                    if bounds["channel"][0] <= w["x0"] < bounds["channel"][1]
                ]
                explicit_channel = " ".join(channel_tokens)

                block_words = [w for w in words if y_min <= w["top"] <= y_max]
                desc_words = [
                    w["text"]
                    for w in sorted(block_words, key=lambda x: (round(x["top"], 1), x["x0"]))
                    if bounds["desc"][0] <= w["x0"] < bounds["desc"][1]
                ]
                narration = " ".join(desc_words)

                records.append(
                    ParsedTransaction(
                        timestamp=ts,
                        has_exact_time=True,
                        direction=direction,
                        amount_ngn=amount,
                        category=classify_nigerian_narration(narration, direction, explicit_channel=explicit_channel),
                        source_bank="opay",
                    )
                )
    return records


def parse_gtb_pdf(pdf_path: Path) -> list[ParsedTransaction]:
    """Parse GTBank PDF statement via table extraction."""
    records: list[ParsedTransaction] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables() or []:
                for row in table:
                    if not row or len(row) < 8:
                        continue
                    date_cell = re.sub(r"\s+", " ", str(row[0] or "")).strip()
                    m = _GTB_DATE_RE.match(date_cell)
                    if not m:
                        continue
                    try:
                        ts = datetime.strptime(m.group(1), "%d-%b-%Y")
                    except ValueError:
                        continue

                    debit_amt = _parse_amount(str(row[3] or ""))
                    credit_amt = _parse_amount(str(row[4] or ""))
                    narration = re.sub(r"\s+", " ", str(row[7] or "")).strip()

                    if debit_amt and not credit_amt:
                        direction, amount = "DEBIT", debit_amt
                    elif credit_amt and not debit_amt:
                        direction, amount = "CREDIT", credit_amt
                    else:
                        continue

                    records.append(
                        ParsedTransaction(
                            timestamp=ts,
                            has_exact_time=False,
                            direction=direction,
                            amount_ngn=amount,
                            category=classify_nigerian_narration(narration, direction),
                            source_bank="gtb",
                        )
                    )
    return records


def _find_wema_column_bounds(words: list[dict]) -> dict[str, tuple[float, float]] | None:
    """Locate Credit, Debit, Balance x-coordinates dynamically from page headers."""
    header_x: dict[str, float] = {}
    for w in words:
        txt = w["text"].lower()
        if "credit(" in txt:
            header_x["credit"] = w["x0"]
        elif "debit(" in txt:
            header_x["debit"] = w["x0"]
        elif "balance(" in txt:
            header_x["balance"] = w["x0"]

    if not {"credit", "debit", "balance"}.issubset(header_x):
        return None

    credit_start = header_x["credit"] - 22.0
    debit_start = (header_x["credit"] + header_x["debit"]) / 2.0 + 4.0
    balance_start = (header_x["debit"] + header_x["balance"]) / 2.0 + 4.0
    return {
        "details": (120.0, credit_start),
        "credit": (credit_start, debit_start),
        "debit": (debit_start, balance_start),
        "balance": (balance_start, 9999.0),
    }


def parse_wema_pdf(pdf_path: Path) -> list[ParsedTransaction]:
    """Parse Wema Bank / ALAT PDF statement via word-coordinate column slicing."""
    records: list[ParsedTransaction] = []
    default_bounds = {
        "details": (120.0, 410.0),
        "credit": (410.0, 472.0),
        "debit": (472.0, 524.0),
        "balance": (524.0, 9999.0),
    }
    last_bounds = default_bounds

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            words = page.extract_words() or []
            if not words:
                continue

            bounds = _find_wema_column_bounds(words) or last_bounds
            last_bounds = bounds

            date_anchors = [
                w for w in words if w["x0"] < 60.0 and _WEMA_DATE_PREFIX_RE.match(w["text"])
            ]
            date_anchors.sort(key=lambda w: w["top"])

            for idx, anchor in enumerate(date_anchors):
                y_min = anchor["top"] - 2.0
                y_max = date_anchors[idx + 1]["top"] - 2.0 if idx + 1 < len(date_anchors) else anchor["top"] + 26.0
                block_words = [w for w in words if y_min <= w["top"] < y_max]

                year_tokens = [
                    w["text"]
                    for w in block_words
                    if w["x0"] < 60.0 and _WEMA_YEAR_RE.match(w["text"])
                ]
                if not year_tokens:
                    continue

                date_str = f"{anchor['text']}{year_tokens[0]}"
                try:
                    ts = datetime.strptime(date_str, "%d-%b-%Y")
                except ValueError:
                    continue

                narration_words = [
                    w["text"]
                    for w in sorted(block_words, key=lambda x: (round(x["top"], 1), x["x0"]))
                    if bounds["details"][0] <= w["x0"] < bounds["details"][1]
                ]
                narration = " ".join(narration_words)

                credit_vals = [
                    _parse_amount(w["text"])
                    for w in block_words
                    if bounds["credit"][0] <= w["x0"] < bounds["credit"][1]
                ]
                debit_vals = [
                    _parse_amount(w["text"])
                    for w in block_words
                    if bounds["debit"][0] <= w["x0"] < bounds["debit"][1]
                ]

                credit_amt = next((v for v in credit_vals if v is not None), None)
                debit_amt = next((v for v in debit_vals if v is not None), None)

                if debit_amt and not credit_amt:
                    direction, amount = "DEBIT", debit_amt
                elif credit_amt and not debit_amt:
                    direction, amount = "CREDIT", credit_amt
                elif debit_amt and credit_amt:
                    direction, amount = ("DEBIT", debit_amt) if debit_amt >= credit_amt else ("CREDIT", credit_amt)
                else:
                    continue

                records.append(
                    ParsedTransaction(
                        timestamp=ts,
                        has_exact_time=False,
                        direction=direction,
                        amount_ngn=amount,
                        category=classify_nigerian_narration(narration, direction),
                        source_bank="wema",
                    )
                )
    return records


def parse_generic_pdf(pdf_path: Path, source_label: str = "generic") -> list[ParsedTransaction]:
    """Best-effort generic Nigerian statement table parser for additional banks."""
    records: list[ParsedTransaction] = []
    date_formats = ("%d/%m/%Y", "%d-%m-%Y", "%d-%b-%Y", "%Y-%m-%d", "%d %b %Y")

    def try_parse_date(val: str) -> tuple[datetime | None, bool]:
        s = val.strip()
        for fmt in ("%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y %I:%M:%S %p", "%d %b %Y %H:%M:%S"):
            try:
                return datetime.strptime(s, fmt), True
            except ValueError:
                pass
        for fmt in date_formats:
            try:
                return datetime.strptime(s.split()[0], fmt), False
            except ValueError:
                pass
        return None, False

    with pdfplumber.open(pdf_path) as pdf:
        col_map: dict[str, int] = {}
        for page in pdf.pages:
            for table in page.extract_tables() or []:
                for row in table:
                    norm = [re.sub(r"\s+", " ", str(c or "")).strip() for c in row]
                    low = [c.lower() for c in norm]
                    if any("date" in c or "time" in c for c in low) and any(
                        k in " ".join(low) for k in ("debit", "credit", "withdrawal", "deposit", "amount")
                    ):
                        col_map = {}
                        for i, h in enumerate(low):
                            if ("date" in h or "time" in h) and "date" not in col_map:
                                col_map["date"] = i
                            elif any(k in h for k in ("narration", "detail", "description", "remark")):
                                col_map["narration"] = i
                            elif any(k in h for k in ("debit", "withdrawal", "money out")):
                                col_map["debit"] = i
                            elif any(k in h for k in ("credit", "deposit", "money in")):
                                col_map["credit"] = i
                        continue

                    if "date" not in col_map or col_map["date"] >= len(norm):
                        continue

                    ts, exact = try_parse_date(norm[col_map["date"]])
                    if not ts:
                        continue

                    narr = norm[col_map["narration"]] if "narration" in col_map and col_map["narration"] < len(norm) else ""
                    deb = _parse_amount(norm[col_map["debit"]]) if "debit" in col_map and col_map["debit"] < len(norm) else None
                    cred = _parse_amount(norm[col_map["credit"]]) if "credit" in col_map and col_map["credit"] < len(norm) else None

                    if deb:
                        records.append(ParsedTransaction(ts, exact, "DEBIT", deb, classify_nigerian_narration(narr, "DEBIT"), source_label))
                    elif cred:
                        records.append(ParsedTransaction(ts, exact, "CREDIT", cred, classify_nigerian_narration(narr, "CREDIT"), source_label))
    return records


def parse_statement_pdf(pdf_path: Path) -> tuple[str, list[ParsedTransaction]]:
    """Auto-detect Nigerian bank PDF layout and return anonymized ParsedTransactions."""
    fmt = detect_bank_format(pdf_path)
    if fmt == "palmpay":
        return fmt, parse_palmpay_pdf(pdf_path)
    if fmt == "opay":
        return fmt, parse_opay_pdf(pdf_path)
    if fmt == "gtb":
        return fmt, parse_gtb_pdf(pdf_path)
    if fmt == "wema":
        return fmt, parse_wema_pdf(pdf_path)
    return fmt, parse_generic_pdf(pdf_path, source_label=fmt)
