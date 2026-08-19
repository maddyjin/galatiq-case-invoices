"""Validation findings, per the scenarios the sample data was built to exercise."""

from __future__ import annotations

import pytest

from invoice_agents.workflow.validate import validate
from invoice_agents.support.db import record_invoice, reserve
from invoice_agents.support.models import Severity


def codes(report) -> set[str]:
    return {finding.code for finding in report.findings}


def run(name, load, settings, db):
    invoice, document = load(name)
    return validate(invoice, settings, db, source_text=document.text), invoice


class TestReadmeScenarios:
    """The five cases the case brief names explicitly."""

    @pytest.mark.parametrize("name", ["invoice_1001.txt", "invoice_1004.json", "invoice_1006.csv"])
    def test_clean_invoices_pass(self, name, load, settings, db):
        report, _ = run(name, load, settings, db)
        assert report.passed, f"unexpected critical findings: {report.critical}"

    def test_quantity_exceeding_stock(self, load, settings, db):
        report, _ = run("invoice_1002.txt", load, settings, db)
        assert "INSUFFICIENT_STOCK" in codes(report)
        assert not report.passed

    def test_zero_stock_item_on_a_fraudulent_invoice(self, load, settings, db):
        report, _ = run("invoice_1003.txt", load, settings, db)
        assert {"OUT_OF_STOCK", "UNKNOWN_VENDOR", "PRESSURE_LANGUAGE"} <= codes(report)

    @pytest.mark.parametrize("name", ["invoice_1008.txt", "invoice_1016.json"])
    def test_items_absent_from_the_catalog(self, name, load, settings, db):
        report, _ = run(name, load, settings, db)
        assert "UNKNOWN_ITEM" in codes(report)

    def test_negative_quantity_is_a_data_integrity_failure(self, load, settings, db):
        report, _ = run("invoice_1009.json", load, settings, db)
        assert {"NEGATIVE_QUANTITY", "MISSING_VENDOR", "NON_POSITIVE_TOTAL"} <= codes(report)


class TestArithmetic:
    def test_detects_inflated_total(self, load, settings, db):
        """INV-1013 bills $50 more than subtotal + tax. Lines and subtotal agree."""
        report, _ = run("invoice_1013.json", load, settings, db)
        assert "TOTAL_MISMATCH" in codes(report)
        finding = next(f for f in report.findings if f.code == "TOTAL_MISMATCH")
        assert "overcharge" in (finding.evidence or "")

    def test_detects_understated_total(self, load, settings, db):
        """INV-1007 bills $110 less than subtotal + tax."""
        report, _ = run("invoice_1007.csv", load, settings, db)
        assert "TOTAL_MISMATCH" in codes(report)

    def test_subtotal_contradicting_lines(self, load, settings, db):
        report, _ = run("invoice_1009.json", load, settings, db)
        assert "SUBTOTAL_MISMATCH" in codes(report)

    @pytest.mark.parametrize(
        "name", ["invoice_1001.txt", "invoice_1004.json", "invoice_1005.json",
                 "invoice_1010.txt", "invoice_1012.txt", "invoice_1014.xml"]
    )
    def test_consistent_invoices_raise_no_arithmetic_finding(self, name, load, settings, db):
        report, _ = run(name, load, settings, db)
        assert not ({"TOTAL_MISMATCH", "SUBTOTAL_MISMATCH"} & codes(report))


class TestAggregationBeforeStock:
    def test_split_lines_are_summed_before_the_stock_check(self, load, settings, db):
        """INV-1013 bills WidgetA on 3 lines (15+5+2). Each fits; 22 does not."""
        report, _ = run("invoice_1013.json", load, settings, db)
        assert report.aggregated_quantities["WidgetA"] == 22
        assert "INSUFFICIENT_STOCK" in codes(report)
        finding = next(f for f in report.findings if f.code == "INSUFFICIENT_STOCK")
        assert "across 3 lines" in finding.message

    def test_same_sku_at_two_prices_aggregates(self, load, settings, db):
        """INV-1010 bills WidgetA at 250 and again at 300; 12 total is within stock."""
        report, _ = run("invoice_1010.txt", load, settings, db)
        assert report.aggregated_quantities["WidgetA"] == 12
        assert report.passed


class TestVendorAndItemResolution:
    def test_spacing_variants_resolve_to_the_catalog(self, load, settings, db):
        report, _ = run("invoice_1012.txt", load, settings, db)
        assert report.resolved_items["Widget A"] == "WidgetA"
        assert report.resolved_items["Gadget X"] == "GadgetX"
        assert "ITEM_NAME_NORMALIZED" in codes(report)

    def test_rebranded_vendor_resolves_via_former_name(self, load, settings, db):
        report, _ = run("invoice_1012.txt", load, settings, db)
        assert "VENDOR_RENAMED" in codes(report)
        assert "UNKNOWN_VENDOR" not in codes(report)

    def test_unknown_item_is_not_silently_resolved(self, load, settings, db):
        report, _ = run("invoice_1016.json", load, settings, db)
        assert report.resolved_items["WidgetC"] is None


class TestPricingAndCurrency:
    def test_price_above_list_is_flagged_with_its_justification(self, load, settings, db):
        report, _ = run("invoice_1010.txt", load, settings, db)
        finding = next(f for f in report.findings if f.code == "PRICE_ABOVE_LIST")
        assert finding.severity is Severity.WARNING
        assert "rush order" in (finding.evidence or "")

    def test_foreign_currency_skips_price_variance(self, load, settings, db):
        """EUR prices against USD list prices would be a meaningless comparison."""
        report, _ = run("invoice_1014.xml", load, settings, db)
        assert "NON_SETTLEABLE_CURRENCY" in codes(report)
        assert not ({"PRICE_ABOVE_LIST", "PRICE_BELOW_LIST"} & codes(report))


class TestDatesAndPressure:
    def test_relative_due_date(self, load, settings, db):
        report, _ = run("invoice_1003.txt", load, settings, db)
        assert "RELATIVE_DUE_DATE" in codes(report)

    def test_zero_day_terms(self, load, settings, db):
        report, _ = run("invoice_1002.txt", load, settings, db)
        assert {"DUE_ON_ISSUE", "TERMS_MISMATCH", "PAST_DUE"} <= codes(report)

    def test_ordinary_terms_slack_is_not_reported(self, load, settings, db):
        """Net 30 dated 31 days out is normal practice, not a finding."""
        report, _ = run("invoice_1004.json", load, settings, db)
        assert "TERMS_MISMATCH" not in codes(report)


class TestLedgerAwareness:
    def test_resubmission_without_a_revision_marker_is_a_duplicate(self, load, settings, db):
        invoice, document = load("invoice_1004.json")
        record_invoice(invoice.invoice_number, invoice.vendor, invoice.total, None, "approve", "x", db)
        report = validate(invoice, settings, db, source_text=document.text)
        assert "DUPLICATE_INVOICE" in codes(report)
        assert not report.passed

    def test_marked_revision_is_a_warning_not_a_rejection(self, load, settings, db):
        original, _ = load("invoice_1004.json")
        record_invoice(original.invoice_number, original.vendor, original.total, None, "approve", "x", db)
        revised, document = load("invoice_1004_revised.json")
        report = validate(revised, settings, db, source_text=document.text)
        assert "REVISION_OF_PRIOR" in codes(report)
        assert "DUPLICATE_INVOICE" not in codes(report)
        assert report.passed

    def test_reserved_stock_reduces_availability(self, load, settings, db):
        """With WidgetA committed elsewhere, an otherwise-clean invoice contends."""
        reserve("INV-EARLIER", {"WidgetA": 14}, db)
        report, _ = run("invoice_1001.txt", load, settings, db)
        assert "STOCK_CONTENTION" in codes(report)
