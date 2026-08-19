"""Runtime configuration and business policy for the Acme invoice pipeline.

Every threshold that a finance team would argue about lives here, not scattered
through the agents. Changing Acme's approval policy should be a one-file edit.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# This file -> invoice_agents/support -> invoice_agents -> repo root. Moving this
# module changes that count, which resolves every data path into the wrong
# directory without raising; `tests/test_readers.py::TestProjectPaths` guards it.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
INVOICE_DIR = DATA_DIR / "invoices"
DB_PATH = DATA_DIR / "inventory.db"
RUN_DIR = REPO_ROOT / "runs"


def _load_dotenv(path: Path = REPO_ROOT / ".env") -> None:
    """Read `KEY=value` lines from a local .env, without taking a dependency.

    A real environment variable always wins, so `export ANTHROPIC_API_KEY=...`
    overrides the file. The file is gitignored; credentials never enter the repo.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

# Anthropic model used as the reasoning engine. Overridable for cost tuning.
DEFAULT_MODEL = os.environ.get("ACME_MODEL", "claude-opus-5")

# Acme's fiscal "today". The sample invoices are dated Jan 2026, so a fixed
# reference date keeps due-date checks reproducible regardless of when you run.
REFERENCE_DATE = os.environ.get("ACME_REFERENCE_DATE", "2026-02-01")


@dataclass(frozen=True)
class ApprovalPolicy:
    """VP-level approval rules. Tuned to Acme's stated $10K scrutiny threshold."""

    # Invoices at or above this total require heightened VP scrutiny.
    scrutiny_threshold: float = 10_000.00
    # Invoices above this are auto-rejected pending CFO sign-off.
    hard_ceiling: float = 50_000.00
    # Tolerance (in currency units) when checking that line items sum to total.
    arithmetic_tolerance: float = 0.01
    # Vendors not present in the approved-vendor table are escalated, not paid.
    require_known_vendor: bool = True
    # Phrases that historically correlate with invoice fraud at Acme.
    fraud_phrases: tuple[str, ...] = (
        "urgent",
        "pay immediately",
        "wire transfer",
        "avoid penalties",
        "immediate payment",
        "act now",
    )
    # Currencies Acme's AP system can settle without treasury involvement.
    settleable_currencies: tuple[str, ...] = ("USD",)


@dataclass(frozen=True)
class Settings:
    model: str = DEFAULT_MODEL
    reference_date: str = REFERENCE_DATE
    # Max self-correction passes the ingest step may take.
    max_extraction_retries: int = 2
    # When True, no network calls are made and deterministic parsers do the work.
    offline: bool = False
    # Reserve stock across a batch so two invoices can't both claim the last unit.
    #
    # Off by default. The sample invoices collectively demand roughly 90 units of
    # WidgetA against 15 on hand, because each is designed to be judged on its own
    # against seed stock. With reservations on, the first two approvals exhaust the
    # shelf and every later invoice fails on contention, hiding the finding each one
    # was written to exercise. Enable with --reserve-stock to see the batch-level
    # behaviour, which is the realistic one when invoices compete for real inventory.
    reserve_stock: bool = False
    policy: ApprovalPolicy = field(default_factory=ApprovalPolicy)
