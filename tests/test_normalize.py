"""Normalization: the messy-input layer that everything else depends on."""

from __future__ import annotations

import pytest

from invoice_agents.support.normalize import (
    canonicalize_item,
    contains_pressure_language,
    days_between,
    item_key,
    normalize_vendor,
    parse_date,
    parse_money,
    parse_quantity,
    parse_terms_days,
    repair_ocr,
    suggest_items,
)


class TestRepairOcr:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("DATE: 26-Jan-2O26", "DATE: 26-Jan-2026"),
            ("$3,500.O0", "$3,500.00"),
            ("Total: 1O,OOO.00", "Total: 10,000.00"),
        ],
    )
    def test_repairs_digits_in_numbers(self, raw, expected):
        assert repair_ocr(raw) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "Payment Terms: Net 30",
            "INVOICE",
            "Deliver to warehouse dock B",
            "-----------------------------",
            "I N V O I C E",
        ],
    )
    def test_leaves_words_and_rules_alone(self, text):
        assert repair_ocr(text) == text

    def test_does_not_touch_clean_identifiers(self):
        assert repair_ocr("INV-1001 PO-20260115") == "INV-1001 PO-20260115"


class TestItemMatching:
    @pytest.mark.parametrize("name", ["WidgetA", "Widget A", "widget-a", "WIDGET  A"])
    def test_shape_variants_share_a_key(self, name):
        assert item_key(name) == "widgeta"

    def test_canonicalizes_spacing_variants(self):
        assert canonicalize_item("Gadget X", ["WidgetA", "GadgetX"]) == "GadgetX"

    def test_distinct_product_codes_never_merge(self):
        """WidgetC is 86% similar to WidgetA. Resolving it would invent a purchase."""
        assert canonicalize_item("WidgetC", ["WidgetA", "WidgetB", "GadgetX"]) is None

    def test_unknown_items_get_advisory_suggestions(self):
        suggestions = suggest_items("WidgetC", ["WidgetA", "WidgetB", "GadgetX"])
        assert "WidgetA" in suggestions and "WidgetB" in suggestions

    def test_wholly_unrelated_names_suggest_nothing(self):
        assert suggest_items("MegaSprocket", ["WidgetA", "WidgetB", "GadgetX"]) == []


class TestMoney:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("$15,000.00", 15000.0),
            ("1500", 1500.0),
            ("$750", 750.0),
            ("(250.00)", -250.0),  # accounting convention for a negative
            ("$3,500.O0", 3500.0),  # OCR damage
            (1890.0, 1890.0),
        ],
    )
    def test_parses(self, raw, expected):
        assert parse_money(raw) == expected

    @pytest.mark.parametrize("raw", [None, "", "   ", "n/a", "-"])
    def test_unparseable_returns_none(self, raw):
        assert parse_money(raw) is None


class TestQuantity:
    def test_preserves_negative(self):
        """A negative quantity is a data-integrity signal, not a typo to fix."""
        assert parse_quantity(-5) == -5
        assert parse_quantity("-5") == -5

    def test_extracts_from_noisy_text(self):
        assert parse_quantity("qty 20") == 20
        assert parse_quantity("x12") == 12


class TestDates:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("2026-01-15", "2026-01-15"),
            ("01/28/2026", "2026-01-28"),
            ("26-Jan-2026", "2026-01-26"),
            ("Jan 30 2026", "2026-01-30"),
            ("January 27, 2026", "2026-01-27"),
            ("26-Jan-2O26", "2026-01-26"),  # OCR damage
        ],
    )
    def test_formats_across_the_sample_set(self, raw, expected):
        assert parse_date(raw) == expected

    def test_relative_dates_resolve_against_the_reference(self):
        """That the source said "yesterday" is caught separately, by validation."""
        assert parse_date("yesterday", "2026-02-01") == "2026-01-31"

    @pytest.mark.parametrize("raw", ["Immediate", "upon receipt", "", None])
    def test_non_dates_yield_none(self, raw):
        assert parse_date(raw) is None

    def test_days_between(self):
        assert days_between("2026-01-15", "2026-02-01") == 17
        assert days_between("2026-02-01", "2026-01-15") == -17
        assert days_between(None, "2026-02-01") is None

    def test_terms_days(self):
        assert parse_terms_days("Net 30") == 30
        assert parse_terms_days("Immediate") is None


class TestVendors:
    def test_splits_a_rebrand(self):
        vendor = normalize_vendor("QuickShip Distributers (formerly FastShip Ltd.)")
        assert vendor.display == "QuickShip Distributers"
        assert vendor.former == "FastShip Ltd."

    def test_key_ignores_punctuation_and_spacing(self):
        assert normalize_vendor("Widgets Inc.").key == normalize_vendor("Widgets  Inc").key

    def test_empty_vendor(self):
        assert normalize_vendor("").key == ""


def test_pressure_language_detection():
    phrases = ("urgent", "pay immediately", "wire transfer")
    hits = contains_pressure_language(
        "URGENT - Pay immediately to avoid penalties!!! Wire transfer preferred.", phrases
    )
    assert set(hits) == set(phrases)
    assert contains_pressure_language("Payment Terms: Net 30", phrases) == []
