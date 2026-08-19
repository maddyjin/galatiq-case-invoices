"""Validation agent: check an extracted invoice against Acme's systems.

Entirely deterministic. Every check here is arithmetic or a database lookup, so
the answer is reproducible and a controller can be shown exactly why an invoice
failed. The model's judgement is spent one stage later, on evidence this stage
gathered.

Findings carry a stable `code` so they can be counted, tested, and trended --
"how many invoices failed INSUFFICIENT_STOCK last quarter" is the kind of
question that justifies the project.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from ..support.config import DB_PATH, Settings
from ..support.models import Finding, Invoice, Severity, ValidationReport
from ..support.normalize import (
    contains_pressure_language,
    days_between,
    parse_terms_days,
)
from ..support.tools import check_duplicate_invoice, check_stock, check_vendor, lookup_item

# A unit price this far from the catalog list price is worth a human's attention.
PRICE_VARIANCE_TOLERANCE = 0.10

# Slack between stated terms and the actual due date. Vendors routinely date
# "Net 30" a day or two out from issue; flagging that would bury the real signal
# (INV-1002 says Net 30 and falls due the day it was issued) in noise.
TERMS_TOLERANCE_DAYS = 3

# `Due Date: yesterday` and friends.
_RELATIVE_DUE = re.compile(r"due[^\n]{0,20}\b(yesterday|today|tomorrow)\b", re.IGNORECASE)


def validate(
    invoice: Invoice,
    settings: Settings,
    db_path: Path | str = DB_PATH,
    source_text: str | None = None,
) -> ValidationReport:
    """Run every check against `invoice` and return the collected findings."""
    report = ValidationReport()
    add = report.findings.append
    policy = settings.policy

    _check_completeness(invoice, add)
    _check_line_integrity(invoice, add)
    _check_arithmetic(invoice, add, policy.arithmetic_tolerance)
    _check_items_and_stock(invoice, report, add, db_path)
    _check_vendor(invoice, add, db_path, policy.require_known_vendor)
    _check_duplicates(invoice, add, db_path)
    _check_dates(invoice, add, settings.reference_date, source_text)
    _check_currency(invoice, add, policy.settleable_currencies)
    _check_pressure(invoice, add, policy.fraud_phrases, source_text)

    return report


# --------------------------------------------------------------------------
# Completeness and line integrity
# --------------------------------------------------------------------------


def _check_completeness(invoice: Invoice, add) -> None:
    if not invoice.vendor.strip():
        add(Finding(
            code="MISSING_VENDOR",
            severity=Severity.CRITICAL,
            message="No vendor named on the invoice; there is no payee to pay",
            field="vendor",
        ))

    if not invoice.invoice_number.strip():
        add(Finding(
            code="MISSING_INVOICE_NUMBER",
            severity=Severity.WARNING,
            message="No invoice number, so duplicate submissions cannot be detected",
            field="invoice_number",
        ))

    if not invoice.due_date:
        add(Finding(
            code="MISSING_DUE_DATE",
            severity=Severity.WARNING,
            message="No due date, so payment cannot be scheduled against terms",
            field="due_date",
        ))

    if invoice.total is None:
        add(Finding(
            code="MISSING_TOTAL",
            severity=Severity.CRITICAL,
            message="No payable total could be determined",
            field="total",
        ))
    elif invoice.total <= 0:
        add(Finding(
            code="NON_POSITIVE_TOTAL",
            severity=Severity.CRITICAL,
            message=f"Total is {invoice.total:,.2f}; an invoice must bill a positive amount",
            field="total",
            evidence="A credit should be processed as a credit note, not an invoice",
        ))

    if not invoice.line_items:
        add(Finding(
            code="NO_LINE_ITEMS",
            severity=Severity.CRITICAL,
            message="No line items could be recovered, so nothing can be verified against inventory",
            field="line_items",
        ))


def _check_line_integrity(invoice: Invoice, add) -> None:
    for index, line in enumerate(invoice.line_items):
        label = f"line_items[{index}]"

        if line.quantity < 0:
            add(Finding(
                code="NEGATIVE_QUANTITY",
                severity=Severity.CRITICAL,
                message=f"{line.item} is billed with a negative quantity ({line.quantity})",
                field=label,
                evidence="Negative quantities on an invoice indicate a data error or a disguised credit",
            ))
        elif line.quantity == 0:
            add(Finding(
                code="ZERO_QUANTITY",
                severity=Severity.WARNING,
                message=f"{line.item} is billed with a quantity of zero",
                field=label,
            ))

        if line.unit_price < 0:
            add(Finding(
                code="NEGATIVE_UNIT_PRICE",
                severity=Severity.CRITICAL,
                message=f"{line.item} has a negative unit price ({line.unit_price:,.2f})",
                field=label,
            ))


# --------------------------------------------------------------------------
# Arithmetic
# --------------------------------------------------------------------------


def _check_arithmetic(invoice: Invoice, add, tolerance: float) -> None:
    """Recompute the invoice and compare against every stated figure.

    Vendors overcharge by inflating the total rather than the lines, because the
    lines are what a human spot-checks. Recomputing from the lines upward catches
    it regardless of where the discrepancy was inserted.
    """
    line_sum = 0.0
    for index, line in enumerate(invoice.line_items):
        expected = round(line.quantity * line.unit_price, 2)
        line_sum += expected
        if line.amount is not None and abs(line.amount - expected) > tolerance:
            add(Finding(
                code="LINE_AMOUNT_MISMATCH",
                severity=Severity.WARNING,
                message=f"{line.item}: stated line total {line.amount:,.2f} != {line.quantity} x {line.unit_price:,.2f}",
                field=f"line_items[{index}]",
                evidence=f"expected {expected:,.2f}",
            ))
    line_sum = round(line_sum, 2)

    if invoice.subtotal is not None and abs(invoice.subtotal - line_sum) > tolerance:
        add(Finding(
            code="SUBTOTAL_MISMATCH",
            severity=Severity.CRITICAL,
            message=f"Stated subtotal {invoice.subtotal:,.2f} does not match the line items ({line_sum:,.2f})",
            field="subtotal",
            evidence=f"difference of {invoice.subtotal - line_sum:,.2f}",
        ))

    if invoice.total is None:
        return

    base = invoice.subtotal if invoice.subtotal is not None else line_sum
    expected_total = round(base + (invoice.tax_amount or 0.0) + (invoice.shipping or 0.0), 2)
    difference = round(invoice.total - expected_total, 2)

    if abs(difference) > tolerance:
        overcharge = difference > 0
        add(Finding(
            code="TOTAL_MISMATCH",
            severity=Severity.CRITICAL,
            message=(
                f"Billed total {invoice.total:,.2f} {'exceeds' if overcharge else 'falls short of'} "
                f"the computed total {expected_total:,.2f}"
            ),
            field="total",
            evidence=(
                f"subtotal {base:,.2f} + tax {invoice.tax_amount or 0:,.2f} + shipping "
                f"{invoice.shipping or 0:,.2f} = {expected_total:,.2f}; "
                f"{'overcharge' if overcharge else 'shortfall'} of {abs(difference):,.2f}"
            ),
        ))


# --------------------------------------------------------------------------
# Items, stock, and pricing
# --------------------------------------------------------------------------


def _check_items_and_stock(invoice: Invoice, report: ValidationReport, add, db_path) -> None:
    """Resolve item names, aggregate quantities, then check stock once per item.

    Aggregation before the stock check is the point. INV-1013 bills WidgetA on
    three separate lines (15, 5, 2); each line individually fits within the 15
    units on hand, but the invoice as a whole demands 22.
    """
    totals: dict[str, int] = defaultdict(int)
    unresolved: dict[str, list[str]] = {}

    for line in invoice.line_items:
        record = lookup_item(line.item, db_path)
        report.resolved_items[line.item] = record["resolved"]

        if not record["found"]:
            unresolved[line.item] = record.get("suggestions") or []
            totals[line.item] += line.quantity
            continue

        resolved = record["resolved"]
        totals[resolved] += line.quantity

        if record["normalized"]:
            add(Finding(
                code="ITEM_NAME_NORMALIZED",
                severity=Severity.INFO,
                message=f"Item '{line.item}' matched catalog entry '{resolved}'",
                field="line_items",
            ))

        _check_price(line, record, invoice.currency, add)

    report.aggregated_quantities = dict(totals)

    for name, suggestions in unresolved.items():
        hint = f"; closest catalog entries: {', '.join(repr(s) for s in suggestions)}" if suggestions else ""
        add(Finding(
            code="UNKNOWN_ITEM",
            severity=Severity.CRITICAL,
            message=f"'{name}' does not exist in Acme's inventory catalog{hint}",
            field="line_items",
            evidence="Billing for an item Acme does not stock is a common fraud pattern",
        ))

    for item, quantity in totals.items():
        if item in unresolved or quantity <= 0:
            continue

        result = check_stock(item, quantity, db_path)
        if result["sufficient"]:
            continue

        lines_for_item = sum(1 for line in invoice.line_items if report.resolved_items.get(line.item) == item)
        split = f" across {lines_for_item} lines" if lines_for_item > 1 else ""

        if result["reason"] == "out_of_stock":
            add(Finding(
                code="OUT_OF_STOCK",
                severity=Severity.CRITICAL,
                message=f"{item} is billed ({quantity} units{split}) but Acme holds zero stock",
                field="line_items",
                evidence="An item carried at zero stock was never received",
            ))
        elif result["reserved"] and quantity <= result["on_hand"]:
            # Enough on the shelf, but earlier approvals in this run already
            # claimed it. Two invoices cannot both be paid for the same units.
            add(Finding(
                code="STOCK_CONTENTION",
                severity=Severity.CRITICAL,
                message=f"{item}: {quantity} units requested{split}, only {result['available']} unreserved",
                field="line_items",
                evidence=f"{result['on_hand']} on hand, {result['reserved']} already committed to approved invoices",
            ))
        else:
            add(Finding(
                code="INSUFFICIENT_STOCK",
                severity=Severity.CRITICAL,
                message=f"{item}: {quantity} units requested{split}, {result['available']} available",
                field="line_items",
                evidence=f"{result['on_hand']} on hand, {result['reserved']} reserved",
            ))


def _check_price(line, record, currency: str, add) -> None:
    """Compare a unit price to the catalog list price.

    Skipped for non-USD invoices: comparing a EUR price to a USD list price
    without an FX rate would produce a meaningless variance.
    """
    list_price = record.get("unit_price")
    if not list_price or currency != "USD":
        return

    variance = (line.unit_price - list_price) / list_price
    if variance > PRICE_VARIANCE_TOLERANCE:
        add(Finding(
            code="PRICE_ABOVE_LIST",
            severity=Severity.WARNING,
            message=f"{record['resolved']} billed at {line.unit_price:,.2f} vs list {list_price:,.2f} ({variance:+.0%})",
            field="line_items",
            evidence=(line.note or "no justification given on the invoice"),
        ))
    elif variance < -PRICE_VARIANCE_TOLERANCE:
        add(Finding(
            code="PRICE_BELOW_LIST",
            severity=Severity.INFO,
            message=f"{record['resolved']} billed at {line.unit_price:,.2f} vs list {list_price:,.2f} ({variance:+.0%})",
            field="line_items",
        ))


# --------------------------------------------------------------------------
# Vendor, duplicates, dates, currency, pressure
# --------------------------------------------------------------------------


def _check_vendor(invoice: Invoice, add, db_path, require_known: bool) -> None:
    if not invoice.vendor.strip():
        return  # already reported by the completeness check

    result = check_vendor(invoice.vendor, db_path)

    if result["status"] == "unknown" and require_known:
        add(Finding(
            code="UNKNOWN_VENDOR",
            severity=Severity.CRITICAL,
            message=f"'{invoice.vendor}' is not in Acme's approved vendor master",
            field="vendor",
            evidence="Paying an unregistered payee is the primary vector for invoice fraud",
        ))
    elif result["status"] == "renamed":
        add(Finding(
            code="VENDOR_RENAMED",
            severity=Severity.WARNING,
            message=f"'{result['current_name']}' matches vendor record '{result['resolved']}' via a former name",
            field="vendor",
            evidence="Confirm the rebrand and update the vendor master before paying",
        ))


def _check_duplicates(invoice: Invoice, add, db_path) -> None:
    if not invoice.invoice_number.strip():
        return

    result = check_duplicate_invoice(invoice.invoice_number, db_path)
    if not result["seen_before"]:
        return

    prior_totals = ", ".join(
        f"{row['total']:,.2f}" for row in result["prior"] if row.get("total") is not None
    )

    if invoice.revision:
        add(Finding(
            code="REVISION_OF_PRIOR",
            severity=Severity.WARNING,
            message=f"Invoice {invoice.invoice_number} revision '{invoice.revision}' restates an already-processed invoice",
            field="invoice_number",
            evidence=f"prior total(s): {prior_totals or 'unknown'}; this revision bills {invoice.total or 0:,.2f}",
        ))
    else:
        add(Finding(
            code="DUPLICATE_INVOICE",
            severity=Severity.CRITICAL,
            message=f"Invoice {invoice.invoice_number} has already been submitted {result['count']} time(s)",
            field="invoice_number",
            evidence=f"prior total(s): {prior_totals or 'unknown'}; no revision marker on this copy",
        ))


def _check_dates(invoice: Invoice, add, reference_date: str, source_text: str | None = None) -> None:
    if source_text and _RELATIVE_DUE.search(source_text):
        add(Finding(
            code="RELATIVE_DUE_DATE",
            severity=Severity.WARNING,
            message="Due date was written as a relative expression rather than a calendar date",
            field="due_date",
            evidence="A document cannot state a real deadline as 'yesterday'; this forces an immediate payment",
        ))

    if invoice.invoice_date and invoice.due_date:
        span = days_between(invoice.invoice_date, invoice.due_date)
        if span is not None and span < 0:
            add(Finding(
                code="DUE_BEFORE_ISSUE",
                severity=Severity.CRITICAL,
                message=f"Due date {invoice.due_date} precedes the issue date {invoice.invoice_date}",
                field="due_date",
            ))
        elif span == 0:
            add(Finding(
                code="DUE_ON_ISSUE",
                severity=Severity.WARNING,
                message=f"Due date equals the issue date ({invoice.due_date}), leaving no time to review",
                field="due_date",
                evidence="Zero-day terms are a pressure tactic",
            ))

        terms_days = parse_terms_days(invoice.payment_terms)
        if terms_days is not None and span is not None and abs(span - terms_days) > TERMS_TOLERANCE_DAYS:
            add(Finding(
                code="TERMS_MISMATCH",
                severity=Severity.INFO,
                message=f"Terms say {invoice.payment_terms} but the due date is {span} days after issue",
                field="payment_terms",
            ))

    if invoice.due_date:
        overdue = days_between(invoice.due_date, reference_date)
        if overdue is not None and overdue > 0:
            add(Finding(
                code="PAST_DUE",
                severity=Severity.WARNING,
                message=f"Invoice was due {invoice.due_date}, {overdue} day(s) ago as of {reference_date}",
                field="due_date",
                evidence="Late payment may incur penalties; expedite if the invoice is otherwise clean",
            ))


def _check_currency(invoice: Invoice, add, settleable: tuple[str, ...]) -> None:
    if invoice.currency and invoice.currency not in settleable:
        add(Finding(
            code="NON_SETTLEABLE_CURRENCY",
            severity=Severity.WARNING,
            message=f"Invoice is denominated in {invoice.currency}; Acme AP settles {', '.join(settleable)} only",
            field="currency",
            evidence="Requires treasury to book an FX rate before payment",
        ))


def _check_pressure(invoice: Invoice, add, phrases: tuple[str, ...], source_text: str | None) -> None:
    """Look for urgency and payment-channel pressure, the classic fraud tells."""
    haystack = " ".join(filter(None, [invoice.notes, invoice.payment_terms, source_text]))
    hits = contains_pressure_language(haystack, phrases)
    if hits:
        add(Finding(
            code="PRESSURE_LANGUAGE",
            severity=Severity.WARNING,
            message=f"Invoice uses urgency or payment-channel pressure: {', '.join(hits)}",
            field="notes",
            evidence="Manufactured urgency is designed to bypass review; never a reason to expedite",
        ))
