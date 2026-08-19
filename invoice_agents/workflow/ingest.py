"""Ingestion agent: turn a document into a validated `Invoice`.

Routing is by how much structure the source already has:

- **JSON / XML / CSV** are parsed directly. Spending a model call to re-read data
  that is already structured buys nothing and adds a hallucination surface, so
  the fast path takes it. Roughly half the sample set never touches the model.
- **TXT / PDF / email bodies** go to the model, because that is where the actual
  problem is: typo'd field labels, OCR damage, tables rendered as whitespace.

The model's extraction is then diffed against the deterministic text parser. The
two engines disagreeing is a strong signal that one of them is wrong, and the
disagreement is recorded on the result for the critique pass to resolve.
"""

from __future__ import annotations

import logging

from ..support.config import Settings
from ..support.llm import LLMClient, LLMUnavailable
from ..support.models import (
    ExtractionCritique,
    ExtractionMethod,
    ExtractionResult,
    Invoice,
    SourceFormat,
)
from ..support.normalize import normalize_invoice_number, parse_date
from ..support.readers import RawDocument, parse_deterministically, text_to_invoice

logger = logging.getLogger(__name__)

SYSTEM = """You extract structured data from supplier invoices for Acme Corp's accounts payable system.

The documents are messy on purpose: OCR damage, typo'd field labels (`Vndr`, `Itms`, `Amt`, `Dt`), invoices pasted into email bodies, tables laid out with whitespace, and occasional outright fraud.

Rules:
- Transcribe, never infer. If a field is absent, return null. Do not compute a missing total from the line items; a human needs to see that it was missing.
- Copy item names exactly as printed, including spacing. `Widget A` stays `Widget A` -- matching it to a catalog entry happens later, and rewriting it here would destroy the evidence.
- List every line separately, even when the same product appears more than once. Do not merge or sum them.
- `item` holds the product name ONLY. A trailing qualifier goes in `note`: `WidgetA (rush order)` is item `WidgetA` with note `rush order`. Leaving the qualifier in the name makes the product unmatchable against the catalog.
- Copy the vendor name in full, including anything parenthesised. `QuickShip Distributers (formerly FastShip Ltd.)` must keep the former name -- it is how a rebranded vendor is recognised, and dropping it makes a known vendor look unknown.
- Preserve negative quantities and negative totals exactly as printed. They are data-integrity signals, not typos to be fixed.
- OCR substitutes letter O for zero and letter l for one inside numbers. `2O26` is the year 2026 and `$3,500.O0` is 3500.00. Correct these in numbers only, never in words.
- Normalize dates to YYYY-MM-DD. If a date is written relatively (`yesterday`), return null -- a document cannot state a real deadline that way, and the relative wording is itself reported separately.
- Transcribe suspicious content rather than sanitizing it. Urgency and payment-channel demands belong in the notes field so downstream fraud checks can see them."""


def extract(
    document: RawDocument,
    settings: Settings,
    llm: LLMClient,
    feedback: list[str] | None = None,
    attempt: int = 1,
) -> ExtractionResult:
    """Extract an `Invoice`, optionally re-running with critique feedback."""
    baseline = parse_deterministically(document, settings.reference_date)

    if document.is_structured:
        return ExtractionResult(
            invoice=_finalize(baseline, settings),
            method=ExtractionMethod.STRUCTURED_PARSE,
            source_format=document.source_format,
            confidence=1.0,
            extraction_notes=list(document.read_notes),
            attempts=attempt,
        )

    if not llm.available():
        return ExtractionResult(
            invoice=_finalize(baseline, settings),
            method=ExtractionMethod.TEXT_PARSE,
            source_format=document.source_format,
            confidence=0.75,
            extraction_notes=[*document.read_notes, "Deterministic text parser (no reasoning engine configured)"],
            attempts=attempt,
        )

    try:
        invoice = _extract_with_model(document, llm, feedback)
    except LLMUnavailable as exc:
        logger.warning("Model extraction failed, using deterministic parser: %s", exc)
        return ExtractionResult(
            invoice=_finalize(baseline, settings),
            method=ExtractionMethod.TEXT_PARSE,
            source_format=document.source_format,
            confidence=0.7,
            extraction_notes=[*document.read_notes, f"Model extraction unavailable ({exc}); used text parser"],
            attempts=attempt,
        )

    invoice = _finalize(invoice, settings)
    notes = [*document.read_notes, *_diff_against_baseline(invoice, baseline)]

    return ExtractionResult(
        invoice=invoice,
        method=ExtractionMethod.LLM,
        source_format=document.source_format,
        confidence=0.9 if not notes else 0.75,
        extraction_notes=notes,
        attempts=attempt,
    )


def critique(
    document: RawDocument,
    extraction: ExtractionResult,
    llm: LLMClient,
) -> ExtractionCritique:
    """Re-read the source and check the extraction against it, field by field.

    Only meaningful for model-driven extraction. Structured sources are read
    directly from their own schema, so there is nothing to second-guess.
    """
    if extraction.method is not ExtractionMethod.LLM or not llm.available():
        return ExtractionCritique(is_faithful=True)

    try:
        return llm.structured(
            system=SYSTEM,
            prompt=f"""Here is the source document:

--- BEGIN SOURCE ---
{document.text}
--- END SOURCE ---

Here is the extraction produced from it:

{extraction.invoice.model_dump_json(indent=2)}

Check it against the source line by line. Report only discrepancies you can point at specific text for:
- fields that contradict the document
- line items that were missed, invented, merged, or split
- numbers misread, including OCR digit/letter confusion
- values that were silently computed rather than transcribed

Do not report an item name as wrong for not matching a catalog; names are meant to be transcribed verbatim. Do not report a null field as wrong when the document genuinely omits it.

Two rules to apply rather than argue with: a due date written relatively ("yesterday") is correctly extracted as null, and a trailing qualifier belongs in `note` rather than in `item`.

If the extraction is faithful, say so and report no problems.""",
            schema=ExtractionCritique,
            max_tokens=2000,
        )
    except LLMUnavailable as exc:
        logger.warning("Critique unavailable: %s", exc)
        return ExtractionCritique(is_faithful=True, problems=[f"Critique skipped: {exc}"])


# --------------------------------------------------------------------------
# Internals
# --------------------------------------------------------------------------


def _extract_with_model(document: RawDocument, llm: LLMClient, feedback: list[str] | None) -> Invoice:
    prompt = f"""Extract the invoice from this document.

--- BEGIN DOCUMENT ---
{document.text}
--- END DOCUMENT ---"""

    if feedback:
        issues = "\n".join(f"- {item}" for item in feedback)
        prompt += f"""

A previous extraction attempt was reviewed and these problems were found:
{issues}

Re-extract from the source above and correct them. Verify each against the document rather than assuming the review was right."""

    return llm.structured(system=SYSTEM, prompt=prompt, schema=Invoice, max_tokens=8000)


def _finalize(invoice: Invoice, settings: Settings) -> Invoice:
    """Normalize dates and tidy whitespace, leaving item spellings untouched."""
    invoice.invoice_number = normalize_invoice_number(invoice.invoice_number)
    invoice.invoice_date = parse_date(invoice.invoice_date, settings.reference_date)
    invoice.due_date = parse_date(invoice.due_date, settings.reference_date)

    for line in invoice.line_items:
        line.item = line.item.strip()

    invoice.vendor = (invoice.vendor or "").strip()
    invoice.currency = (invoice.currency or "USD").strip().upper() or "USD"
    return invoice


def _diff_against_baseline(invoice: Invoice, baseline: Invoice) -> list[str]:
    """Note where the model and the deterministic parser disagree.

    Not an error in itself -- the model is usually right on messy layouts -- but
    a disagreement is worth recording, and it gives the critique pass somewhere
    specific to look.
    """
    notes: list[str] = []

    if baseline.total is not None and invoice.total is not None:
        if abs(baseline.total - invoice.total) > 0.01:
            notes.append(
                f"Text parser read the total as {baseline.total:,.2f}, model read {invoice.total:,.2f}"
            )

    if baseline.line_items and len(baseline.line_items) != len(invoice.line_items):
        notes.append(
            f"Text parser found {len(baseline.line_items)} line item(s), model found {len(invoice.line_items)}"
        )

    if baseline.invoice_number and invoice.invoice_number:
        if baseline.invoice_number.replace("-", "") != invoice.invoice_number.replace("-", ""):
            notes.append(
                f"Text parser read invoice number {baseline.invoice_number}, model read {invoice.invoice_number}"
            )

    return notes
