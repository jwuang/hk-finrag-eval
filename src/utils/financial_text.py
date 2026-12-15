"""Financial amount, unit, scale and refusal text parsing helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from decimal import Decimal

_CURRENCY = r"(?:HK\$|US\$|[$£€¥]|USD|HKD|GBP|EUR|RMB|CNY|JPY|dollars?)"
_SCALE = r"(?:thousands?|millions?|billions?|trillions?|mn|mm|bn|[kmbt])"
_RATIO = r"(?:percentage\s+points?|per\s*cents?|basis\s+points?|bps?|pp|%|times|[x×])"
_UNIT = rf"(?:{_RATIO}|{_CURRENCY}(?:\s*{_SCALE})?|{_SCALE}(?:\s*{_CURRENCY})?)"
_NUMBER = r"(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?"
_AMOUNT = re.compile(
    rf"(?<![\w.])(?P<paren>\(\s*)?(?:(?P<sign>[+-])\s*)?"
    # Bare, case-sensitive 3M names the issuer. A currency on either side disambiguates an amount.
    rf"(?!(?-i:3M)\b(?!\s*{_CURRENCY}(?!\w)))(?:(?P<currency>{_CURRENCY})\s*)?"
    rf"(?P<inner>[+-]?)(?P<number>{_NUMBER})(?:\s*(?P<unit>{_UNIT}))?(?!\w)"
    rf"(?(paren)\s*\)(?:\s*(?P<outer_unit>{_UNIT})(?!\w))?)",
    re.IGNORECASE,
)
_YEAR = r"(?:19|20)\d{2}"
_REFERENCE = re.compile(
    r"\[[^\[\]\n]+,\s*pp?\.\s*\d+(?:\s*[-–,]\s*\d+)*\s*\]"
    r"|\b(?:pages?|pp?\.)\s*\d+(?:\s*(?:[-–,]|and)\s*\d+)*\b"
    rf"|\b(?:FY\s*|(?:fiscal(?:\s+year)?|year|in|for|Q[1-4])\s+){_YEAR}\b(?!\s*{_UNIT}(?!\w))"
    rf"|\b{_YEAR}\b(?=\s+(?:(?:annual|interim|financial)\s+)?(?:report|filing|Q[1-4])\b)",
    re.IGNORECASE,
)
_ANSWER_BREAK = re.compile(
    r"(?<=[.!?])\s+|[;\n]+|[, (]+(?=(?:calculated|computed|derived)\s+(?:as|by|from)\b"
    r"|(?:using|based on)\b)",
    re.IGNORECASE,
)
_UNIT_MENTION = re.compile(rf"(?<![\w'’]){_UNIT}(?![\w'’])", re.IGNORECASE)
_SCALE_TOKEN = re.compile(
    rf"(?<![a-z])(?:{_CURRENCY}\s*)?(?P<scale>{_SCALE})(?:\s*{_CURRENCY})?(?![a-z])",
    re.IGNORECASE,
)
_SCALE_NAMES = {
    "k": "thousand",
    "m": "million",
    "mn": "million",
    "mm": "million",
    "b": "billion",
    "bn": "billion",
    "t": "trillion",
}
_SCALE_POWER = {"thousand": 3, "million": 6, "billion": 9, "trillion": 12}
_CURRENCY_NAMES = {
    "$": "USD",
    "us$": "USD",
    "usd": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "hk$": "HKD",
    "hkd": "HKD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "rmb": "RMB",
    "cny": "CNY",
    "¥": "JPY",
    "jpy": "JPY",
}
_RATIO_NAMES = {
    "per cent": "%",
    "percent": "%",
    "per cents": "%",
    "percents": "%",
    "pp": "percentage points",
    "percentage point": "percentage points",
    "basis point": "bps",
    "basis points": "bps",
    "bp": "bps",
    "×": "x",
    "times": "x",
}

_REFUSAL = re.compile(
    r"\b(?:abstain(?:ed)?|unanswerable|undisclosed|unavailable|unknown|n/a"
    r"|no\b[^.!?;,\n]*?\b(?:is|are|was|were)\s+(?:explicitly\s+)?disclosed"
    r"|(?:insufficient|(?:not|isn['’]t|aren['’]t) enough|no(?: relevant)?)\s+"
    r"(?:information|context|evidence|data|"
    r"details|figures?|basis|disclosure|answer)"
    r"|(?:cannot|can['’]t|could not|couldn['’]t|unable to)\s+(?:be\s+)?"
    r"(?:answer|determin|find|found|calculat|infer|confirm|verify|ascertain|provid|tell)\w*"
    r"|(?:not|doesn['’]t|didn['’]t|isn['’]t|wasn['’]t)\s+(?:explicitly\s+)?"
    r"(?:disclos|provid|report|state|specif|mention|contain|includ|availab|found|given|known)\w*"
    r"|not in (?:the )?(?:(?:provided|supplied|available|retrieved) )?(?:context|report|filing)"
    r"|(?:don['’]t|do not)\s+(?:know|have (?:the |that |this )?(?:data|information)))\b",
    re.IGNORECASE,
)
_SPELLED_FIGURE = re.compile(
    rf"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    rf"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
    rf"fifty|sixty|seventy|eighty|ninety|hundred)\s+(?:hundred|{_SCALE}|{_RATIO}|{_CURRENCY})(?!\w)",
    re.IGNORECASE,
)


def _unit_parts(unit: str | None) -> tuple[str, str]:
    """Canonical unit and scale, retaining unfamiliar units for dimension checks."""
    label = (unit or "").strip().casefold()
    scale = ""
    match = _SCALE_TOKEN.search(label)
    if match:
        name = match["scale"].rstrip("s")
        scale = _SCALE_NAMES.get(name, name)
        start, end = match.span("scale")
        label = label[:start] + " " + label[end:]
    words = label.split()
    if words and all(word in _CURRENCY_NAMES for word in words):
        # "$1 million dollars" names USD twice.
        label = " ".join(dict.fromkeys(_CURRENCY_NAMES[word] for word in words))
    else:
        label = " ".join(words)
    return _RATIO_NAMES.get(label, label), scale


def _answer_text(text: str) -> str:
    return _REFERENCE.sub(" ", text).replace("−", "-").replace("**", "")


def _amounts(text: str) -> Iterator[tuple[float, str | None]]:
    for match in _AMOUNT.finditer(text):
        if match["sign"] and match["inner"]:
            continue
        value = float(match["number"].replace(",", ""))
        if not math.isfinite(value):
            continue
        if match["paren"] or "-" in (match["sign"], match["inner"]):
            value = -value
        raw_unit = " ".join(filter(None, (match["currency"], match["unit"], match["outer_unit"])))
        unit = " ".join(filter(None, _unit_parts(raw_unit))) or None
        yield value, unit


def _select_amount(
    text: str, preferred_value: float | None = None, *, prefer_dimensionless: bool = False
) -> tuple[float | None, str | None]:
    for clause in _ANSWER_BREAK.split(text):
        candidates = [
            amount
            for amount in _amounts(clause)
            if preferred_value is None or amount[0] == preferred_value
        ]
        if not candidates:
            continue
        if prefer_dimensionless:
            for amount in candidates:
                if amount[1] in (None, "x"):
                    return amount
        return next((a for a in candidates if a[1]), candidates[0])
    return None, None


def parse_numeric_and_unit(text: str) -> tuple[float | None, str | None]:
    """Read the first answer clause before considering figures in its explanation."""
    return _select_amount(_answer_text(text))


def _scaled_amount(value: float, unit: str | None) -> tuple[Decimal, str]:
    dimension, scale = _unit_parts(unit)
    power = _SCALE_POWER.get(scale, 0)
    if dimension == "bps":
        power -= 2
    if dimension in ("bps", "percentage points"):
        dimension = "%"
    elif dimension == "RMB":
        dimension = "CNY"
    return Decimal(str(value)).scaleb(power), dimension or "number"


def normalize_unit_scale(value: float, unit: str | None) -> tuple[float, str]:
    """Express an amount in base units, with rates measured in percentage points."""
    amount, dimension = _scaled_amount(value, unit)
    return float(amount), dimension


def is_clean_refusal(pred_abstained: bool, pred_text: str) -> bool:
    """Recognize flagged or textual abstentions and reject answers that supply figures."""
    answer = _answer_text(pred_text)
    if not (pred_abstained or _REFUSAL.search(answer)):
        return False
    return not (_AMOUNT.search(answer) or _SPELLED_FIGURE.search(answer))
