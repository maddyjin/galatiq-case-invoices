"""Reading invoices out of whatever format they arrived in.

Two responsibilities:

1. `read_source` turns a file into a `RawDocument` -- always text, plus a parsed
   dict when the format carries real structure (JSON/XML/CSV).
2. `structured_to_invoice` / `text_to_invoice` turn that into an `Invoice`
   deterministically, with no model in the loop.

Why bother with a deterministic parser when an LLM is available: JSON and XML
already *are* structured, so spending a model call to re-read them adds latency,
cost, and a hallucination surface for no gain. For unstructured text this parser
is the offline fallback and, more usefully, an independent second opinion the
ingest step can diff its own extraction against.
"""

from __future__ import annotations

import csv
import io
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import Invoice, LineItem, SourceFormat
from .normalize import normalize_invoice_number, parse_date, parse_money, parse_quantity, repair_ocr

# --------------------------------------------------------------------------
# Raw document
# --------------------------------------------------------------------------


@dataclass
class RawDocument:
    path: Path
    source_format: SourceFormat
    text: str
    structured: dict[str, Any] | None = None
    read_notes: list[str] = field(default_factory=list)

    @property
    def is_structured(self) -> bool:
        return self.structured is not None


_EXT_FORMATS = {
    ".pdf": SourceFormat.PDF,
    ".txt": SourceFormat.TXT,
    ".json": SourceFormat.JSON,
    ".csv": SourceFormat.CSV,
    ".xml": SourceFormat.XML,
}


def read_source(path: Path | str) -> RawDocument:
    """Read any supported invoice file into text plus optional structure."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Invoice not found: {path}")

    fmt = _EXT_FORMATS.get(path.suffix.lower(), SourceFormat.UNKNOWN)
    notes: list[str] = []

    if fmt is SourceFormat.PDF:
        text = _read_pdf(path, notes)
        return RawDocument(path, fmt, text, None, notes)

    text = path.read_text(encoding="utf-8", errors="replace")

    if fmt is SourceFormat.JSON:
        try:
            return RawDocument(path, fmt, text, json.loads(text), notes)
        except json.JSONDecodeError as exc:
            notes.append(f"JSON did not parse ({exc.msg}); falling back to text extraction")
            return RawDocument(path, fmt, text, None, notes)

    if fmt is SourceFormat.XML:
        try:
            return RawDocument(path, fmt, text, _xml_to_dict(ET.fromstring(text)), notes)
        except ET.ParseError as exc:
            notes.append(f"XML did not parse ({exc}); falling back to text extraction")
            return RawDocument(path, fmt, text, None, notes)

    if fmt is SourceFormat.CSV:
        parsed = _read_csv(text, notes)
        return RawDocument(path, fmt, text, parsed, notes)

    return RawDocument(path, fmt, text, None, notes)


def _read_pdf(path: Path, notes: list[str]) -> str:
    """Extract text from a PDF, preferring pdfplumber and falling back to PyMuPDF."""
    try:
        import pdfplumber

        with pdfplumber.open(str(path)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        text = "\n".join(pages).strip()
        if text:
            return text
        notes.append("pdfplumber returned no text; retrying with PyMuPDF")
    except Exception as exc:  # noqa: BLE001 - any reader failure should fall through
        notes.append(f"pdfplumber failed ({exc}); retrying with PyMuPDF")

    try:
        import fitz  # PyMuPDF

        with fitz.open(str(path)) as doc:
            return "\n".join(page.get_text() for page in doc).strip()
    except Exception as exc:  # noqa: BLE001
        notes.append(f"PyMuPDF failed ({exc}); no text could be extracted")
        return ""


def _xml_to_dict(element: ET.Element) -> dict[str, Any]:
    """Convert an XML element tree to nested dicts, repeating tags becoming lists."""
    result: dict[str, Any] = {}
    for child in element:
        value: Any = _xml_to_dict(child) if len(child) else (child.text or "").strip()
        if child.tag in result:
            existing = result[child.tag]
            if isinstance(existing, list):
                existing.append(value)
            else:
                result[child.tag] = [existing, value]
        else:
            result[child.tag] = value
    return result


# --------------------------------------------------------------------------
# CSV: two different shapes appear in the sample set
# --------------------------------------------------------------------------

_KV_HEADERS = {("field", "value"), ("key", "value")}


def _read_csv(text: str, notes: list[str]) -> dict[str, Any] | None:
    """Parse either the key/value or the tabular CSV layout used by Acme's vendors."""
    rows = [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]
    if not rows:
        notes.append("CSV was empty")
        return None

    header = tuple(cell.strip().lower() for cell in rows[0][:2])
    if header in _KV_HEADERS:
        return _read_kv_csv(rows[1:])
    return _read_tabular_csv(rows, notes)


def _read_kv_csv(rows: list[list[str]]) -> dict[str, Any]:
    """Key/value CSV where `item`/`quantity`/`unit_price` repeat per line item.

    `csv.DictReader` collapses repeated keys and would silently drop every line
    item but the last, so the rows are walked in order instead.
    """
    data: dict[str, Any] = {"line_items": []}
    pending: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal pending
        if pending:
            data["line_items"].append(pending)
            pending = None

    for row in rows:
        if len(row) < 2:
            continue
        key, value = row[0].strip().lower(), row[1].strip()
        if key == "item":
            flush()
            pending = {"item": value}
        elif key in {"quantity", "qty"} and pending is not None:
            pending["quantity"] = value
        elif key in {"unit_price", "price", "unit price"} and pending is not None:
            pending["unit_price"] = value
        elif key in {"amount", "line_total", "line total"} and pending is not None:
            pending["amount"] = value
        else:
            data[key.replace(" ", "_")] = value
    flush()
    return data


_SUMMARY_LABELS = {"subtotal": "subtotal", "tax": "tax_amount", "total": "total", "shipping": "shipping"}


def _read_tabular_csv(rows: list[list[str]], notes: list[str]) -> dict[str, Any]:
    """Tabular CSV with one row per line item and trailing summary rows."""
    header = [cell.strip().lower() for cell in rows[0]]

    def col(*names: str) -> int | None:
        for name in names:
            if name in header:
                return header.index(name)
        return None

    idx = {
        "invoice_number": col("invoice number", "invoice_number", "invoice"),
        "vendor": col("vendor", "supplier"),
        "date": col("date", "invoice date"),
        "due_date": col("due date", "due_date"),
        "item": col("item", "description", "product"),
        "quantity": col("qty", "quantity"),
        "unit_price": col("unit price", "unit_price", "rate", "price"),
        "amount": col("line total", "amount", "line_total"),
    }

    data: dict[str, Any] = {"line_items": []}

    def cell(row: list[str], key: str) -> str:
        position = idx[key]
        if position is None or position >= len(row):
            return ""
        return row[position].strip()

    for row in rows[1:]:
        item = cell(row, "item")
        identifier = cell(row, "invoice_number")

        # Summary rows leave the identity columns blank and carry a label such as
        # "Subtotal:" in one of the trailing cells.
        if not identifier and not item:
            label_cells = [c.strip().lower().rstrip(":") for c in row if c.strip()]
            values = [c for c in row if c.strip()]
            if len(values) >= 2:
                label = label_cells[0]
                for prefix, target in _SUMMARY_LABELS.items():
                    if label.startswith(prefix):
                        data[target] = values[-1]
                        break
            continue

        for key in ("invoice_number", "vendor", "date", "due_date"):
            value = cell(row, key)
            if value and key not in data:
                data[key] = value

        if item:
            data["line_items"].append(
                {
                    "item": item,
                    "quantity": cell(row, "quantity"),
                    "unit_price": cell(row, "unit_price"),
                    "amount": cell(row, "amount"),
                }
            )

    if not data["line_items"]:
        notes.append("No line items recovered from tabular CSV")
    return data


# --------------------------------------------------------------------------
# Structured dict -> Invoice
# --------------------------------------------------------------------------


def _first(data: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in data and data[key] not in (None, ""):
            return data[key]
    return None


def _vendor_name(value: Any) -> str:
    """Vendors appear as a bare string or as an object with a `name`."""
    if isinstance(value, dict):
        return str(value.get("name") or "").strip()
    return str(value or "").strip()


def structured_to_invoice(data: dict[str, Any], reference_date: str | None = None) -> Invoice:
    """Map a parsed JSON/XML/CSV payload onto the `Invoice` model.

    Handles the shape differences across the sample set: XML nests under
    `header`/`totals`, JSON puts the vendor in an object, CSV flattens everything.
    """
    # XML wraps identity fields in <header> and money in <totals>.
    merged: dict[str, Any] = {}
    for section in ("header", "totals", "summary"):
        nested = data.get(section)
        if isinstance(nested, dict):
            merged.update(nested)
    merged.update({k: v for k, v in data.items() if k not in {"header", "totals", "summary"}})

    raw_items = merged.get("line_items") or merged.get("items") or []
    if isinstance(raw_items, dict):
        # XML with a single <item> child collapses to a dict.
        inner = raw_items.get("item", raw_items)
        raw_items = inner if isinstance(inner, list) else [inner]

    line_items: list[LineItem] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        name = str(_first(entry, "item", "name", "description", "product") or "").strip()
        quantity = parse_quantity(_first(entry, "quantity", "qty"))
        price = parse_money(_first(entry, "unit_price", "price", "rate"))
        if not name or quantity is None:
            continue
        line_items.append(
            LineItem(
                item=name,
                quantity=quantity,
                unit_price=price if price is not None else 0.0,
                amount=parse_money(_first(entry, "amount", "line_total", "total")),
                note=(str(entry["note"]).strip() if entry.get("note") else None),
            )
        )

    invoice_date = parse_date(_first(merged, "date", "invoice_date", "issue_date"), reference_date)
    due_date = parse_date(_first(merged, "due_date", "due"), reference_date)

    return Invoice(
        invoice_number=str(_first(merged, "invoice_number", "invoice", "number") or "").strip(),
        vendor=_vendor_name(_first(merged, "vendor", "supplier", "vendor_name")),
        invoice_date=invoice_date,
        due_date=due_date,
        line_items=line_items,
        subtotal=parse_money(merged.get("subtotal")),
        tax_amount=parse_money(_first(merged, "tax_amount", "tax")),
        shipping=parse_money(_first(merged, "shipping", "freight")),
        total=parse_money(_first(merged, "total", "total_amount", "amount_due")),
        currency=str(merged.get("currency") or "USD").strip().upper() or "USD",
        payment_terms=(str(merged["payment_terms"]).strip() if merged.get("payment_terms") else None),
        notes=(str(merged["notes"]).strip() if merged.get("notes") else None),
        revision=(str(merged["revision"]).strip() if merged.get("revision") else None),
    )


# --------------------------------------------------------------------------
# Free text -> Invoice
# --------------------------------------------------------------------------

# Label aliases in priority order; the first group to match wins. "vendor" beats
# "from" so an email header (`From: billing@...`) loses to the real vendor line.
_LABEL_FIELDS: list[tuple[str, tuple[str, ...]]] = [
    ("invoice_number", ("invoice number", "invoice no", "invoice #", "inv no", "inv #", "inv", "invoice")),
    ("due_date", ("due date", "due dt", "due")),
    ("invoice_date", ("invoice date", "date", "dt")),
    ("vendor", ("vendor", "vndr", "supplier", "bill from", "from")),
    ("total", ("total amount", "grand total", "total", "amount due", "balance due", "amt")),
    ("subtotal", ("subtotal", "sub total")),
    ("tax_amount", ("sales tax", "tax")),
    ("shipping", ("shipping", "freight")),
    ("payment_terms", ("payment terms", "pymnt terms", "terms")),
    ("notes", ("notes", "note")),
]

# Every alias, longest first, so `due date` wins over `date` and `grand total`
# over `total`. An optional parenthetical is allowed between the label and the
# colon to absorb headings like `Tax (5%):`.
_ALL_ALIASES = sorted(
    {alias for _, aliases in _LABEL_FIELDS for alias in aliases}, key=len, reverse=True
)
_LABEL_TOKEN = re.compile(
    r"(?<!\w)(?P<label>" + "|".join(re.escape(a) for a in _ALL_ALIASES) + r")(?!\w)\s*(?:\([^)]*\))?\s*:",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")

# Words that head a totals row rather than a product row.
_NOT_ITEMS = {
    "subtotal", "sub total", "total", "tax", "sales tax", "shipping", "freight",
    "amount", "qty", "quantity", "description", "item", "balance", "terms",
    "payment terms", "notes", "date", "due", "vendor", "invoice", "rate", "price",
    "unit price", "bill to", "from", "to", "attn", "subject", "hi", "thank you",
}

# `WidgetA  qty: 10  unit price: $250.00`  /  `GadgetX  qty 20  @ $750 ea`
_ITEM_QTY_LABELLED = re.compile(
    r"^\s*(?P<name>[A-Za-z][\w \-.]*?)\s+qty:?\s*(?P<qty>-?\d+)\s+(?:unit\s*price|price|@)\s*:?\s*\$?(?P<price>[\d,.]+)",
    re.IGNORECASE,
)
# `- SuperGizmo       x12     $400.00 each`. The quantity marker must be attached
# to its digits (`x12`, never `X 12`) so a product named `Gadget X` isn't read as
# `Gadget` with a quantity.
_ITEM_X_QTY = re.compile(
    r"^\s*[-*•]?\s*(?P<name>[A-Za-z][\w \-.]*?)\s+x(?P<qty>-?\d+)(?!\w)\s+\$?(?P<price>[\d,.]+)",
    re.IGNORECASE,
)
# `WidgetA     8      $250.00     $2,000.00` (columnar table row). Single-space
# separation is allowed because PDF text extraction collapses column padding.
# The trailing group absorbs per-line qualifiers such as `Volume discount`.
_ITEM_TABLE = re.compile(
    r"^\s*(?P<name>[A-Za-z][\w \-.()]*?)\s+(?P<qty>-?\d+)\s+\$?(?P<price>[\d,.]+)\s+\$?(?P<amount>[\d,.]+)"
    r"(?:\s+(?P<note>[A-Za-z][\w \-]*?))?\s*$"
)

_CURRENCY_HINTS = (("EUR", ("eur", "€")), ("GBP", ("gbp", "£")), ("USD", ("usd", "$")))


def _detect_currency(text: str) -> str:
    lowered = text.lower()
    for code, hints in _CURRENCY_HINTS:
        if any(hint in lowered for hint in hints):
            return code
    return "USD"


# Alias -> (field, priority rank), precomputed so alias resolution is a lookup.
_ALIAS_FIELDS: dict[str, tuple[str, int]] = {}
for _field_name, _field_aliases in _LABEL_FIELDS:
    for _rank, _alias in enumerate(_field_aliases):
        _ALIAS_FIELDS.setdefault(_alias, (_field_name, _rank))


def _split_label_segments(line: str) -> list[tuple[str, str]]:
    """Split a line into every `label: value` pair it contains.

    PDF text extraction merges what were separate columns onto one line, so
    `Vendor: Atlas Industrial Supply Due: 2026-03-24` has to yield two fields
    rather than a vendor whose name swallowed the due date.
    """
    matches = list(_LABEL_TOKEN.finditer(line))
    segments: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
        segments.append((match.group("label").lower(), line[match.end() : end].strip()))
    return segments


def _extract_labelled_fields(lines: list[str]) -> dict[str, str]:
    """Pull `Label: value` pairs, honoring alias priority and line continuations."""
    found: dict[str, tuple[int, str]] = {}

    for position, line in enumerate(lines):
        segments = _split_label_segments(line)
        for index, (alias, value) in enumerate(segments):
            mapping = _ALIAS_FIELDS.get(alias)
            if mapping is None:
                continue
            field_name, rank = mapping

            # A parenthesized following line continues the value, as in
            # `FROM: QuickShip Distributers` / `(formerly FastShip Ltd.)`.
            if index == len(segments) - 1 and position + 1 < len(lines):
                nxt = lines[position + 1].strip()
                if nxt.startswith("(") and nxt.endswith(")"):
                    value = f"{value} {nxt}"

            if not value:
                continue
            if field_name == "vendor" and _EMAIL.search(value):
                continue  # an email address is not a vendor name

            existing = found.get(field_name)
            if existing is None or rank < existing[0]:
                found[field_name] = (rank, value)

    return {name: value for name, (_, value) in found.items()}


def _extract_line_items(lines: list[str]) -> list[LineItem]:
    """Recover line items by trying each known row layout against every line."""
    items: list[LineItem] = []

    for line in lines:
        if not line.strip():
            continue
        for pattern in (_ITEM_QTY_LABELLED, _ITEM_X_QTY, _ITEM_TABLE):
            match = pattern.match(line)
            if not match:
                continue

            name = match.group("name").strip(" -.")
            if name.lower() in _NOT_ITEMS or len(name) < 2:
                break

            quantity = parse_quantity(match.group("qty"))
            price = parse_money(match.group("price"))
            if quantity is None or price is None:
                break

            groups = match.groupdict()
            amount = parse_money(groups["amount"]) if groups.get("amount") else None
            note = groups["note"].strip() if groups.get("note") else None

            # A trailing qualifier such as "(rush order)" is a note, not part of
            # the product identity -- keeping them merged would fragment the SKU.
            qualifier = re.search(r"\(([^)]+)\)\s*$", name)
            if qualifier:
                note = qualifier.group(1).strip()
                name = name[: qualifier.start()].strip()

            items.append(
                LineItem(item=name, quantity=quantity, unit_price=price, amount=amount, note=note)
            )
            break

    return items


def text_to_invoice(text: str, reference_date: str | None = None) -> Invoice:
    """Parse an invoice out of free text (TXT bodies, emails, PDF extractions)."""
    repaired = repair_ocr(text)
    lines = repaired.splitlines()

    fields = _extract_labelled_fields(lines)
    items = _extract_line_items(lines)

    # `INVOICE #INV-1010` puts the number in a heading rather than a labelled row.
    number = fields.get("invoice_number", "")
    if not number:
        heading = re.search(r"invoice\s*#\s*([A-Za-z]*[-\s]?\d{3,})", repaired, re.IGNORECASE)
        if heading:
            number = heading.group(1)

    invoice_date = parse_date(fields.get("invoice_date"), reference_date)
    due_date = parse_date(fields.get("due_date"), reference_date)

    total = parse_money(fields.get("total"))
    if total is None and items:
        # Fall back to the arithmetic so a missing total doesn't fail the run;
        # validation will still check the sum against whatever was stated.
        total = round(sum(item.amount if item.amount is not None else item.quantity * item.unit_price for item in items), 2)

    return Invoice(
        invoice_number=normalize_invoice_number(number),
        vendor=fields.get("vendor", "").strip(),
        invoice_date=invoice_date,
        due_date=due_date,
        line_items=items,
        subtotal=parse_money(fields.get("subtotal")),
        tax_amount=parse_money(fields.get("tax_amount")),
        shipping=parse_money(fields.get("shipping")),
        total=total,
        currency=_detect_currency(repaired),
        payment_terms=fields.get("payment_terms"),
        notes=fields.get("notes"),
    )


def parse_deterministically(document: RawDocument, reference_date: str | None = None) -> Invoice:
    """Best-effort `Invoice` with no LLM involved, whatever the source format."""
    if document.is_structured and document.structured:
        invoice = structured_to_invoice(document.structured, reference_date)
        if invoice.line_items or invoice.invoice_number:
            return invoice
    return text_to_invoice(document.text, reference_date)
