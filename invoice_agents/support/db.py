"""Mock inventory database and the run ledger.

The README's starter schema is four items and a stock count. That's enough to
exercise the listed scenarios but not enough to validate pricing, vendors, or
repeat submissions, so the schema is extended:

  inventory        - stock plus list price and category
  approved_vendors - Acme's vendor master, for unknown-payee detection
  invoice_ledger   - every invoice ever processed, for duplicate detection
  reservations     - stock claimed by approved invoices within/across runs

The ledger and reservations are what let the system reason across invoices
rather than treating each one as an isolated document.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .config import DB_PATH

# Stock levels come from the README. Prices are inferred from the invoices that
# the case treats as clean (WidgetA $250, WidgetB $500, GadgetX $750), which
# gives us a defensible list price to check overcharging against.
SEED_INVENTORY: list[tuple[str, int, float, str]] = [
    ("WidgetA", 15, 250.00, "widget"),
    ("WidgetB", 10, 500.00, "widget"),
    ("GadgetX", 5, 750.00, "gadget"),
    # Present with zero stock. Its role in the case is to be requested by a
    # fraudulent invoice, so it must exist in order to be flagged, not missing.
    ("FakeItem", 0, 0.00, "unknown"),
]

# Acme's vendor master. Vendors appearing on sample invoices but absent here are
# genuinely unknown payees and should never be paid automatically.
SEED_VENDORS: list[tuple[str, str]] = [
    ("Widgets Inc.", "active"),
    ("Gadgets Co.", "active"),
    ("Precision Parts Ltd.", "active"),
    ("Global Supply Chain Partners", "active"),
    ("Acme Industrial Supplies", "active"),
    ("MegaWidgets Corp", "active"),
    ("Consolidated Materials Group", "active"),
    ("Summit Manufacturing Co.", "active"),
    ("Atlas Industrial Supply", "active"),
    ("TechParts International", "active"),
    ("Reliable Components Inc.", "active"),
    # Registered under its former name. An invoice arriving as "QuickShip
    # Distributers (formerly FastShip Ltd.)" should resolve to this record and
    # raise a name-change notice rather than an unknown-vendor rejection.
    ("FastShip Ltd.", "renamed"),
]


SCHEMA = """
CREATE TABLE IF NOT EXISTS inventory (
    item        TEXT PRIMARY KEY,
    stock       INTEGER NOT NULL,
    unit_price  REAL,
    category    TEXT
);

CREATE TABLE IF NOT EXISTS approved_vendors (
    name        TEXT PRIMARY KEY,
    status      TEXT NOT NULL DEFAULT 'active'
);

CREATE TABLE IF NOT EXISTS invoice_ledger (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_number  TEXT NOT NULL,
    vendor          TEXT,
    total           REAL,
    revision        TEXT,
    decision        TEXT,
    source_path     TEXT,
    processed_at    TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS reservations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_number  TEXT NOT NULL,
    item            TEXT NOT NULL,
    quantity        INTEGER NOT NULL,
    created_at      TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_ledger_number ON invoice_ledger(invoice_number);
CREATE INDEX IF NOT EXISTS idx_reservations_item ON reservations(item);
"""


@contextmanager
def connect(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a row-factory connection, committing on clean exit."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | str = DB_PATH, reset: bool = False) -> Path:
    """Create and seed the database. Idempotent unless `reset` is set."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    if reset and db_path.exists():
        db_path.unlink()

    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        conn.executemany(
            "INSERT OR IGNORE INTO inventory (item, stock, unit_price, category) VALUES (?, ?, ?, ?)",
            SEED_INVENTORY,
        )
        conn.executemany(
            "INSERT OR IGNORE INTO approved_vendors (name, status) VALUES (?, ?)",
            SEED_VENDORS,
        )
    return db_path


def clear_transient(db_path: Path | str = DB_PATH) -> None:
    """Drop ledger and reservation rows, keeping the seeded catalog intact.

    Used between test runs and by `--fresh` so a batch starts from known stock.
    """
    with connect(db_path) as conn:
        conn.execute("DELETE FROM invoice_ledger")
        conn.execute("DELETE FROM reservations")


def catalog(db_path: Path | str = DB_PATH) -> dict[str, sqlite3.Row]:
    """Full inventory keyed by canonical item name."""
    with connect(db_path) as conn:
        return {row["item"]: row for row in conn.execute("SELECT * FROM inventory")}


def vendors(db_path: Path | str = DB_PATH) -> dict[str, str]:
    """Approved vendor name -> status."""
    with connect(db_path) as conn:
        return {row["name"]: row["status"] for row in conn.execute("SELECT * FROM approved_vendors")}


def reserved_quantity(item: str, db_path: Path | str = DB_PATH) -> int:
    """Units of `item` already claimed by previously approved invoices."""
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(quantity), 0) AS qty FROM reservations WHERE item = ?", (item,)
        ).fetchone()
    return int(row["qty"])


def reserve(invoice_number: str, allocations: dict[str, int], db_path: Path | str = DB_PATH) -> None:
    """Claim stock for an approved invoice so later invoices see reduced availability."""
    if not allocations:
        return
    with connect(db_path) as conn:
        conn.executemany(
            "INSERT INTO reservations (invoice_number, item, quantity) VALUES (?, ?, ?)",
            [(invoice_number, item, qty) for item, qty in allocations.items()],
        )


def record_invoice(
    invoice_number: str,
    vendor: str | None,
    total: float | None,
    revision: str | None,
    decision: str,
    source_path: str,
    db_path: Path | str = DB_PATH,
) -> None:
    """Append to the ledger. Every processed invoice lands here, paid or not."""
    with connect(db_path) as conn:
        conn.execute(
            """INSERT INTO invoice_ledger
               (invoice_number, vendor, total, revision, decision, source_path)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (invoice_number, vendor, total, revision, decision, source_path),
        )


def prior_submissions(invoice_number: str, db_path: Path | str = DB_PATH) -> list[sqlite3.Row]:
    """Earlier ledger entries sharing this invoice number.

    A non-empty result means the same invoice number has been seen before, which
    is either a revision (legitimate, if marked) or a double-payment attempt.
    """
    with connect(db_path) as conn:
        return list(
            conn.execute(
                "SELECT * FROM invoice_ledger WHERE invoice_number = ? ORDER BY id",
                (invoice_number,),
            )
        )
