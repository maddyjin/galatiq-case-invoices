"""Format routing, the two CSV layouts, and extraction accuracy against ground truth."""

from __future__ import annotations

import pytest

from invoice_agents.support.models import SourceFormat
from invoice_agents.support.normalize import item_key
from invoice_agents.support.readers import parse_deterministically, read_source

ALL_SAMPLES = [
    "invoice_1001.txt", "invoice_1002.txt", "invoice_1003.txt", "invoice_1004.json",
    "invoice_1004_revised.json", "invoice_1005.json", "invoice_1006.csv", "invoice_1007.csv",
    "invoice_1008.txt", "invoice_1009.json", "invoice_1010.txt", "invoice_1011.pdf",
    "invoice_1011.txt", "invoice_1012.pdf", "invoice_1012.txt", "invoice_1013.json",
    "invoice_1013.pdf", "invoice_1014.xml", "invoice_1015.csv", "invoice_1016.json",
]


class TestFormatRouting:
    @pytest.mark.parametrize("name", ALL_SAMPLES)
    def test_every_sample_yields_an_invoice_number(self, name, load):
        """No format in the sample set may fail to identify the invoice."""
        invoice, _ = load(name)
        assert invoice.invoice_number.startswith("INV-")

    @pytest.mark.parametrize("name", [n for n in ALL_SAMPLES if n != "invoice_1009.json"])
    def test_every_sample_yields_a_vendor(self, name, load):
        """1009 is excluded: its vendor really is blank, which is the point of it."""
        invoice, _ = load(name)
        assert invoice.vendor

    @pytest.mark.parametrize("name", ALL_SAMPLES)
    def test_every_sample_yields_line_items(self, name, load):
        invoice, _ = load(name)
        assert invoice.line_items

    def test_pdfs_produce_text(self, invoices):
        document = read_source(invoices / "invoice_1013.pdf")
        assert document.source_format is SourceFormat.PDF
        assert "WidgetA" in document.text


class TestCsvLayouts:
    def test_key_value_csv_keeps_every_line_item(self, load):
        """Repeated `item` keys: DictReader would collapse these to one row."""
        invoice, _ = load("invoice_1006.csv")
        assert [(li.item, li.quantity) for li in invoice.line_items] == [("WidgetA", 5), ("WidgetB", 3)]

    def test_tabular_csv_reads_rows_and_summary(self, load):
        invoice, _ = load("invoice_1007.csv")
        assert len(invoice.line_items) == 3
        assert invoice.subtotal == 14750.00
        assert invoice.total == 15525.00


class TestMessyText:
    def test_typo_labels(self, load):
        """INV-1002 uses `Vndr`, `Inv #`, `Dt`, `Amt` instead of real field names."""
        invoice, _ = load("invoice_1002.txt")
        assert invoice.vendor == "Gadgets Co."
        assert invoice.total == 15000.00
        assert invoice.due_date == "2026-01-30"

    def test_email_body(self, load):
        """The `From:` header is an email address, not the vendor."""
        invoice, _ = load("invoice_1008.txt")
        assert invoice.vendor == "NoProd Industries"
        assert "@" not in invoice.vendor

    def test_ocr_damaged_numbers(self, load):
        invoice, _ = load("invoice_1012.pdf")
        assert invoice.invoice_date == "2026-01-26"  # from `26-Jan-2O26`
        assert invoice.total == 9975.00

    def test_product_named_with_a_space(self, load):
        """`Gadget X` must not be read as product `Gadget`, quantity from the X."""
        invoice, _ = load("invoice_1012.pdf")
        names = {li.item for li in invoice.line_items}
        assert "Gadget X" in names
        gadget = next(li for li in invoice.line_items if li.item == "Gadget X")
        assert gadget.quantity == 4

    def test_repeated_sku_stays_split(self, load):
        """INV-1010 bills WidgetA twice at different prices; merging would hide it."""
        invoice, _ = load("invoice_1010.txt")
        widget_a = [li for li in invoice.line_items if li.item == "WidgetA"]
        assert len(widget_a) == 2
        assert {li.unit_price for li in widget_a} == {250.0, 300.0}

    def test_negative_quantity_preserved(self, load):
        invoice, _ = load("invoice_1009.json")
        assert any(li.quantity == -5 for li in invoice.line_items)

    def test_currency_detected(self, load):
        invoice, _ = load("invoice_1014.xml")
        assert invoice.currency == "EUR"


class TestExtractionAccuracy:
    """PDFs against their text/JSON twins.

    Three invoices ship in both a rendered and a structured form. The structured
    twin is ground truth, so this measures PDF extraction accuracy for free --
    and it is the check that would catch a regression in the text parser.
    """

    PAIRS = [
        ("invoice_1011.pdf", "invoice_1011.txt"),
        ("invoice_1012.pdf", "invoice_1012.txt"),
        ("invoice_1013.pdf", "invoice_1013.json"),
    ]

    @staticmethod
    def _fingerprint(invoice):
        return sorted(
            (item_key(li.item), li.quantity, round(li.unit_price, 2)) for li in invoice.line_items
        )

    @pytest.mark.parametrize("pdf,truth", PAIRS)
    def test_line_items_match_ground_truth(self, pdf, truth, load):
        from_pdf, _ = load(pdf)
        from_truth, _ = load(truth)
        assert self._fingerprint(from_pdf) == self._fingerprint(from_truth)

    @pytest.mark.parametrize("pdf,truth", PAIRS)
    def test_identity_fields_match_ground_truth(self, pdf, truth, load):
        from_pdf, _ = load(pdf)
        from_truth, _ = load(truth)
        assert from_pdf.invoice_number == from_truth.invoice_number
        assert from_pdf.total == from_truth.total
        assert from_pdf.vendor.split("(")[0].strip() == from_truth.vendor.split("(")[0].strip()


class TestProjectPaths:
    """Guards the paths config derives from `__file__`.

    These broke silently when the package was reorganised: the fixtures compute
    their own paths, so every test still passed while the CLI could not find the
    invoice directory.
    """

    def test_repo_root_contains_the_project(self):
        from invoice_agents.support.config import REPO_ROOT

        assert (REPO_ROOT / "main.py").is_file()
        assert (REPO_ROOT / "invoice_agents").is_dir()

    def test_invoice_dir_resolves_to_the_samples(self):
        from invoice_agents.support.config import INVOICE_DIR

        assert INVOICE_DIR.is_dir()
        assert (INVOICE_DIR / "invoice_1001.txt").is_file()

    def test_db_path_sits_under_data(self):
        from invoice_agents.support.config import DB_PATH, REPO_ROOT

        assert DB_PATH.parent == REPO_ROOT / "data"
