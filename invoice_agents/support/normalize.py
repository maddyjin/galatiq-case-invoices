"""Normalization for messy invoice text: OCR damage, typos, and loose formats.

Acme's invoices arrive as scans and hand-edited exports, so the same field shows
up as `Due Date:`, `Due Dt:`, or `DUE:`, and digits come back from OCR with
letter O standing in for zero. Everything here is deterministic and unit-tested,
which keeps the LLM responsible for judgement rather than for string cleanup.

Design note on item matching: we canonicalize aggressively on *shape*
(`Widget A` -> `WidgetA`) but never fuzzy-match across distinct identifiers.
`WidgetC` is 86% similar to `WidgetA` by edit distance; silently resolving it
would invent a purchase that never happened. Near misses are surfaced as
suggestions on the finding instead, and a human decides.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

# --------------------------------------------------------------------------
# OCR repair
# --------------------------------------------------------------------------

# Runs of characters that could plausibly be a mangled number. Letters that OCR
# commonly substitutes for digits are included so we can detect and repair them.
_NUMERIC_RUN = re.compile(r"[0-9OolI,.\-/]{2,}")
_OCR_DIGIT_SUBS = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1"})


def repair_ocr(text: str) -> str:
    """Repair digit/letter confusion inside numeric runs only.

    `26-Jan-2O26` -> `26-Jan-2026` and `$3,500.O0` -> `$3,500.00`, while leaving
    prose untouched. A run is only repaired when it already contains a digit and
    at least one suspect letter, so words and table rules pass through unchanged.
    """

    def _fix(match: re.Match[str]) -> str:
        run = match.group(0)
        if not any(ch.isdigit() for ch in run):
            return run
        if not any(ch in "OolI" for ch in run):
            return run

        # A suspect letter that opens the run directly after another letter is
        # part of a word, not a mangled digit: `PO-20260115` and `ISO-9001` keep
        # their letter O. `Jan-2O26` is unaffected, because that run opens on the
        # hyphen rather than on the O.
        if run[0] in "OolI":
            start = match.start()
            if start > 0 and match.string[start - 1].isalpha():
                return run

        return run.translate(_OCR_DIGIT_SUBS)

    return _NUMERIC_RUN.sub(_fix, text)


# --------------------------------------------------------------------------
# Item names
# --------------------------------------------------------------------------


def item_key(name: str) -> str:
    """Collapse an item name to a match key: lowercase, alphanumerics only.

    `Widget A`, `WidgetA`, and `widget-a` all key to `widgeta`. Distinct product
    codes stay distinct: `WidgetC` keys to `widgetc`, never matching `widgeta`.
    """
    return re.sub(r"[^a-z0-9]", "", name.lower())


def canonicalize_item(name: str, catalog_names: list[str]) -> str | None:
    """Resolve a source item name to a catalog name, or None if genuinely unknown.

    Matching is exact on the normalized key. Deliberately no fuzzy fallback --
    see the module docstring.
    """
    key = item_key(name)
    for candidate in catalog_names:
        if item_key(candidate) == key:
            return candidate
    return None


def suggest_items(name: str, catalog_names: list[str], limit: int = 2, cutoff: float = 0.75) -> list[str]:
    """Nearest catalog names, for surfacing 'did you mean' on an unknown item.

    Returns several candidates rather than one because ties are common and real:
    `WidgetC` is exactly as close to `WidgetA` as to `WidgetB`, and presenting a
    single arbitrary winner would imply a confidence the edit distance doesn't
    support. Advisory only -- never used to rewrite an invoice.
    """
    keys = {item_key(c): c for c in catalog_names}
    matches = difflib.get_close_matches(item_key(name), list(keys), n=limit, cutoff=cutoff)
    return [keys[m] for m in matches]


def normalize_invoice_number(value: str | None) -> str:
    """Render `1002`, `INV 1012`, or `INV-1010` all as `INV-1002` form.

    Applied to every extraction path. The ledger keys on this value, so an engine
    that returns a bare number would silently defeat duplicate detection.
    """
    if not value:
        return ""
    digits = re.search(r"\d{3,}", str(value))
    return f"INV-{digits.group(0)}" if digits else str(value).strip()


# --------------------------------------------------------------------------
# Money and quantities
# --------------------------------------------------------------------------

_MONEY_CLEAN = re.compile(r"[^\d.\-]")


def parse_money(raw: str | float | int | None) -> float | None:
    """Parse `$15,000.00`, `1500`, or `(250.00)` into a float. None if unparseable.

    Parenthesized amounts are read as negative, matching accounting convention.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)

    text = repair_ocr(str(raw)).strip()
    if not text:
        return None

    negative = text.startswith("(") and text.endswith(")")
    cleaned = _MONEY_CLEAN.sub("", text)
    # A stray trailing hyphen (from a table rule) would break float().
    cleaned = cleaned.rstrip("-")
    if not cleaned or cleaned in {"-", "."}:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return -value if negative else value


def parse_quantity(raw: str | int | float | None) -> int | None:
    """Parse a quantity, preserving sign so negative quantities can be flagged."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return int(raw)

    text = repair_ocr(str(raw)).strip()
    match = re.search(r"-?\d+", text)
    return int(match.group(0)) if match else None


# --------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%m/%d/%y",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%b %d %Y",
    "%b %d, %Y",
    "%B %d %Y",
    "%B %d, %Y",
    "%d %b %Y",
    "%d %B %Y",
    "%Y/%m/%d",
)

# Terms that appear where a date should be but carry no resolvable date.
_NON_DATE_TERMS = {
    "immediate",
    "immediately",
    "on receipt",
    "upon receipt",
    "due on receipt",
    "asap",
    "tbd",
    "n/a",
    "none",
    "",
}


def parse_date(raw: str | None, reference: str | date | None = None) -> str | None:
    """Normalize a date string to ISO `YYYY-MM-DD`, or None if it is not a date.

    Handles every format in the sample set plus relative expressions
    ("yesterday"), which resolve against `reference`. That the source *used* a
    relative expression is reported separately by validation, which reads the
    raw document -- a document cannot state a real deadline that way.
    """
    if raw is None:
        return None

    if isinstance(reference, str):
        ref = datetime.strptime(reference, "%Y-%m-%d").date()
    else:
        ref = reference or date.today()

    text = repair_ocr(str(raw)).strip().strip(".,")
    lowered = text.lower()

    if lowered in _NON_DATE_TERMS:
        return None

    relative_offsets = {"yesterday": -1, "today": 0, "tomorrow": 1}
    if lowered in relative_offsets:
        return (ref + timedelta(days=relative_offsets[lowered])).isoformat()

    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue

    return None


def parse_terms_days(terms: str | None) -> int | None:
    """Extract the day count from payment terms, e.g. `Net 30` -> 30."""
    if not terms:
        return None
    match = re.search(r"net\s*(\d+)", terms, re.IGNORECASE)
    return int(match.group(1)) if match else None


def days_between(start_iso: str | None, end_iso: str | None) -> int | None:
    """Whole days from `start_iso` to `end_iso`, or None if either is missing."""
    if not start_iso or not end_iso:
        return None
    try:
        start = datetime.strptime(start_iso, "%Y-%m-%d").date()
        end = datetime.strptime(end_iso, "%Y-%m-%d").date()
    except ValueError:
        return None
    return (end - start).days


# --------------------------------------------------------------------------
# Vendors
# --------------------------------------------------------------------------

_FORMERLY = re.compile(r"\(\s*(?:formerly|f/k/a|fka)\s+(?P<name>[^)]+?)\s*\)", re.IGNORECASE)
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class VendorName:
    display: str
    key: str
    former: str | None = None
    former_key: str | None = None


def vendor_key(name: str) -> str:
    """Match key for vendor comparison: lowercased, punctuation and spacing normalized."""
    cleaned = _WS.sub(" ", re.sub(r"[.,]", "", name.lower())).strip()
    return cleaned


def normalize_vendor(raw: str | None) -> VendorName:
    """Split a vendor string into its current name and any former name.

    `QuickShip Distributers (formerly FastShip Ltd.)` yields both, so a vendor
    that rebranded still resolves against Acme's vendor master.
    """
    if not raw:
        return VendorName(display="", key="")

    text = _WS.sub(" ", str(raw).replace("\n", " ")).strip()
    former = None
    match = _FORMERLY.search(text)
    if match:
        former = match.group("name").strip()
        text = _FORMERLY.sub("", text).strip()

    display = text.strip(" -,")
    return VendorName(
        display=display,
        key=vendor_key(display),
        former=former,
        former_key=vendor_key(former) if former else None,
    )


def contains_pressure_language(text: str | None, phrases: tuple[str, ...]) -> list[str]:
    """Return which fraud-associated phrases appear in `text`."""
    if not text:
        return []
    lowered = text.lower()
    return [phrase for phrase in phrases if phrase in lowered]
