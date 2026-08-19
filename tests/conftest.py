"""Shared fixtures. Every test runs against a throwaway database."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from invoice_agents.support.config import Settings  # noqa: E402
from invoice_agents.support.db import init_db  # noqa: E402

INVOICES = REPO_ROOT / "data" / "invoices"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """A freshly seeded inventory database, isolated per test."""
    return init_db(tmp_path / "inventory.db", reset=True)


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def invoices() -> Path:
    return INVOICES


@pytest.fixture
def load(settings):
    """Parse a sample invoice deterministically; returns (invoice, raw document)."""
    from invoice_agents.support.readers import parse_deterministically, read_source

    def _load(name: str):
        document = read_source(INVOICES / name)
        return parse_deterministically(document, settings.reference_date), document

    return _load
