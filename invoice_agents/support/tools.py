"""Tools the agents call against Acme's systems.

These are ordinary Python functions with a thin schema layer on top, so the same
implementation serves two callers: `validate` invokes them directly
(deterministic, always runs), and `approve` gets them as Anthropic tool
definitions and may call them to investigate before deciding.

Keeping validation deterministic is deliberate. Whether 22 units exceeds 15 in
stock is arithmetic, not judgement, and a finance control that can hallucinate is
not a control. The model's discretion is spent on the approve/reject call, where
it is reviewing evidence that was gathered by code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import DB_PATH
from .db import catalog, prior_submissions, reserved_quantity, vendors
from .normalize import canonicalize_item, item_key, suggest_items, vendor_key


def lookup_item(name: str, db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Resolve an invoice item against the inventory catalog.

    Returns the catalog record when the name matches on shape (`Widget A` ->
    `WidgetA`). Unknown items come back with `suggestions` for a human to judge;
    suggestions are never applied automatically.
    """
    items = catalog(db_path)
    resolved = canonicalize_item(name, list(items))
    if resolved is None:
        return {
            "found": False,
            "queried": name,
            "resolved": None,
            "suggestions": suggest_items(name, list(items)),
        }
    row = items[resolved]
    return {
        "found": True,
        "queried": name,
        "resolved": resolved,
        "stock": row["stock"],
        "unit_price": row["unit_price"],
        "category": row["category"],
        # True when the source spelling differed from the catalog spelling.
        "normalized": item_key(name) == item_key(resolved) and name != resolved,
    }


def check_stock(item: str, quantity: int, db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Check a quantity against on-hand stock less anything already reserved.

    `available` is what a new invoice can actually claim: stock on hand minus
    units committed to invoices approved earlier in this run. Without that
    subtraction, two invoices can each be told the last five units are theirs.
    """
    record = lookup_item(item, db_path)
    if not record["found"]:
        return {"sufficient": False, "reason": "unknown_item", **record}

    on_hand = int(record["stock"])
    reserved = reserved_quantity(record["resolved"], db_path)
    available = on_hand - reserved

    return {
        "sufficient": quantity <= available,
        "reason": "ok" if quantity <= available else ("out_of_stock" if on_hand == 0 else "insufficient_stock"),
        "resolved": record["resolved"],
        "requested": quantity,
        "on_hand": on_hand,
        "reserved": reserved,
        "available": available,
        "unit_price": record["unit_price"],
    }


def check_vendor(name: str, db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Match a vendor against Acme's vendor master, including former names.

    A vendor that rebranded (`QuickShip Distributers (formerly FastShip Ltd.)`)
    resolves via its former name and is reported as `renamed` rather than
    rejected as an unknown payee.
    """
    from .normalize import normalize_vendor

    parsed = normalize_vendor(name)
    known = vendors(db_path)
    by_key = {vendor_key(vendor): (vendor, status) for vendor, status in known.items()}

    if not parsed.key:
        return {"status": "missing", "queried": name, "resolved": None}

    if parsed.key in by_key:
        resolved, status = by_key[parsed.key]
        return {"status": "approved", "queried": name, "resolved": resolved, "record_status": status}

    if parsed.former_key and parsed.former_key in by_key:
        resolved, status = by_key[parsed.former_key]
        return {
            "status": "renamed",
            "queried": name,
            "resolved": resolved,
            "current_name": parsed.display,
            "record_status": status,
        }

    return {"status": "unknown", "queried": name, "resolved": None}


def check_duplicate_invoice(invoice_number: str, db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Look for earlier submissions of the same invoice number.

    A repeat number is either a legitimate revision or an attempt to be paid
    twice. This reports the prior records; deciding which it is happens upstream,
    where the revision marker and the amounts are both in view.
    """
    prior = [dict(row) for row in prior_submissions(invoice_number, db_path)]
    return {
        "invoice_number": invoice_number,
        "seen_before": bool(prior),
        "count": len(prior),
        "prior": [
            {
                "vendor": row.get("vendor"),
                "total": row.get("total"),
                "revision": row.get("revision"),
                "decision": row.get("decision"),
                "processed_at": row.get("processed_at"),
            }
            for row in prior
        ],
    }


def inventory_snapshot(db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Current stock, reservations, and list price for every catalog item."""
    items = catalog(db_path)
    return {
        name: {
            "on_hand": row["stock"],
            "reserved": reserved_quantity(name, db_path),
            "available": row["stock"] - reserved_quantity(name, db_path),
            "list_price": row["unit_price"],
        }
        for name, row in items.items()
    }


# --------------------------------------------------------------------------
# Tool schemas for the approve step's function calling
# --------------------------------------------------------------------------

ANTHROPIC_TOOLS: list[dict[str, Any]] = [
    {
        "name": "lookup_item",
        "description": "Look up an item in Acme's inventory catalog by name. Use this to confirm whether a billed product actually exists before deciding on an invoice.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Item name as it appears on the invoice"}},
            "required": ["name"],
        },
    },
    {
        "name": "check_stock",
        "description": "Check whether a quantity of an item can be fulfilled from available stock (on hand minus units already reserved by approved invoices).",
        "input_schema": {
            "type": "object",
            "properties": {
                "item": {"type": "string", "description": "Item name"},
                "quantity": {"type": "integer", "description": "Total units requested across the whole invoice"},
            },
            "required": ["item", "quantity"],
        },
    },
    {
        "name": "check_vendor",
        "description": "Check a vendor against Acme's approved vendor master. Returns approved, renamed, unknown, or missing.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Vendor name from the invoice"}},
            "required": ["name"],
        },
    },
    {
        "name": "check_duplicate_invoice",
        "description": "Check whether this invoice number has been submitted before, to catch double-payment attempts and revisions.",
        "input_schema": {
            "type": "object",
            "properties": {"invoice_number": {"type": "string", "description": "Invoice number, e.g. INV-1004"}},
            "required": ["invoice_number"],
        },
    },
    {
        "name": "inventory_snapshot",
        "description": "Get the full inventory position: on-hand, reserved, and available units plus list price for every item.",
        "input_schema": {"type": "object", "properties": {}},
    },
]

_DISPATCH = {
    "lookup_item": lookup_item,
    "check_stock": check_stock,
    "check_vendor": check_vendor,
    "check_duplicate_invoice": check_duplicate_invoice,
    "inventory_snapshot": inventory_snapshot,
}


def dispatch(name: str, arguments: dict[str, Any], db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Execute a tool call by name, returning a JSON-serializable result."""
    fn = _DISPATCH.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return fn(**arguments, db_path=db_path)
    except TypeError as exc:
        return {"error": f"Bad arguments for {name}: {exc}"}
    except Exception as exc:  # noqa: BLE001 - a tool failure must not kill the run
        return {"error": f"{name} failed: {exc}"}
