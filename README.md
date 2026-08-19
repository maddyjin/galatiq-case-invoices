# Acme Corp — Automated Invoice Processing

A multi-agent system that takes a supplier invoice in any of six formats, extracts it,
validates it against inventory and the vendor master, decides whether to pay it, and
pays it — or records exactly why it didn't.

Built for the Galatiq case study ([brief](CASE.md)). Runs end to end in 0.2 seconds
across all 17 sample invoices.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python main.py --all --offline          # no API key needed
```

That works on a fresh clone with no credentials. To run it with a real model,
copy `.env.example` to `.env` and uncomment one section:

```bash
cp .env.example .env
```

```bash
ACME_BASE_URL=http://localhost:11434/v1   # Ollama
ACME_MODEL=qwen2.5:7b
```

Every run writes a self-contained HTML report to `runs/`.

---

## What it does

```
                    ┌──────────────────────────────┐
                    │      self-correction         │
                    ▼                              │
  file ──▶ [ ingest ] ──▶ [ critique ] ──── faithful? ──no──┘
                                            │ yes
                                            ▼
                                      [ validate ]  ◀── SQLite: inventory,
                                            │            vendors, ledger
                                            ▼
                                      [ approve ]   ◀── rules → reasoning
                                            │            → counter-argument
                                            ▼
                                      [ review  ]   ◀── a person, but only if
                                            │            the decision was "escalate"
                                            ▼
                                      [   pay    ]  ──▶ payment or logged rejection
```

Four agents on a LangGraph state machine. The edge from `critique` back to `ingest` is
a real cycle in the graph, bounded by `max_extraction_retries` — not a `for` loop hidden
inside a function.

| Step | File | What it does |
|---|---|---|
| **Ingest** | `ingest.py` | Routes by format. Structured sources parse directly; text and PDF go to the model, then get critiqued against the source and re-extracted if the critique objects. |
| **Validate** | `validate.py` | 30 deterministic checks against SQLite: stock, vendor master, arithmetic, dates, pricing, duplicates, fraud signals. |
| **Approve** | `approve.py` | Deterministic policy floor, then model reasoning with real tool access, then a pass that argues the opposite case and re-decides. |
| **Review** | `pipeline.py` | With `--review`, hands escalated invoices to a human. Approvals and rejections pass straight through. |
| **Pay** | `pay.py` | Mock payment on approval; every outcome lands in the ledger either way. |

---

## Five decisions worth defending

**1. The model cannot overturn a rejection.**
Rules produce a floor. The model may make a decision *more* conservative — approve to
escalate, escalate to reject — never less. An invoice billing 22 units of a product with
15 in stock does not become payable because a language model found the vendor
persuasive. `tests/test_approval.py::TestModelCannotOverrideThePolicyFloor` is the proof.

**2. Validation is deterministic, and deliberately so.**
Whether 22 exceeds 15 is arithmetic, not judgement. A finance control that can
hallucinate is not a control. The model's discretion is spent on the approve/reject
call, reviewing evidence that code gathered.

**3. Structured formats never touch the model.**
JSON, XML, and CSV are already structured. Spending a model call to re-read them adds
latency, cost, and a hallucination surface for nothing. Nine of seventeen invoices make
zero model calls.

**4. Unknown items are never fuzzy-matched.**
`WidgetC` is 86% similar to `WidgetA` by edit distance. Resolving it would invent a
purchase that never happened. Unknown items stay unknown and carry a "did you mean"
hint for a human — a suggestion, never a substitution.

**5. It runs with no API key.**
The brief says to assume no internet. A prototype only its author can run is not a
prototype. Deterministic parsers and the rule engine cover the whole pipeline offline,
and the header says which mode you're in.

---

## What the sample data actually contains

The brief names five test scenarios. The data holds considerably more. Found by reading
all 17 invoices before writing any code:

| Invoice | The real test |
|---|---|
| 1002 | Typo'd labels (`Vndr`, `Itms`, `Amt`), due date **equals** issue date under Net 30 terms |
| 1003 | Fraud stack: unknown vendor, `FakeItem` at zero stock, due date literally `yesterday`, "wire transfer preferred", $100K |
| 1004 + `_revised` | **Same invoice number, different totals.** Revision or double-payment attempt |
| 1007 | Total **understates** subtotal + tax by $110 |
| 1009 | Empty vendor, null due date, quantity `-5`, subtotal contradicts total |
| 1010 | Same SKU on two lines at two prices — must aggregate before the stock check |
| 1012 | OCR damage: `26-Jan-2O26` and `$3,500.O0` use letter **O** for zero. Product named `Gadget X`. Vendor rebranded. Totals $9,975 — $25 under the scrutiny threshold |
| 1013 | 8 lines, 3 duplicate SKUs (WidgetA totals 22 vs 15 stock), and a total that **overstates** subtotal + tax by $50 |
| 1014 | Denominated in **EUR** |
| 1006 | Key/value CSV with repeated keys — `csv.DictReader` silently drops all but the last line item |
| 1011/1012/1013 | Ship as **both** PDF and text/JSON — the twins are extraction ground truth |

The $50 and $110 arithmetic errors in 1013 and 1007 aren't mentioned in the brief. Both
are caught by recomputing every invoice from its line items upward.

---

## Results

```
python main.py --all --offline
```

| | Count | Value |
|---|---|---|
| Paid automatically | 7 | $36,300 |
| Held for a controller | 2 | $10,065 |
| Payment intercepted | 8 | $181,196 not paid |
| **Straight-through rate** | **88%** | 15 of 17 needed no human |

All five scenarios the brief names resolve correctly, plus the ones it doesn't:
1013's overcharge, 1007's shortfall, 1014 held for FX, 1004_revised held as a revision
of an already-paid invoice, and 1012 correctly approved at $25 below the threshold.

### Extraction accuracy

The three PDFs are compared against their structured twins on every line item, quantity,
unit price, and total. **All three match exactly** — including the OCR-damaged 1012.
`tests/test_readers.py::TestExtractionAccuracy` runs this on every commit.

---

## Usage

```bash
python main.py --invoice_path=data/invoices/invoice_1003.txt   # one invoice
python main.py --all                                            # the whole set
python main.py --all --offline                                  # never call a model
python main.py --all --reserve-stock                            # invoices compete for stock
python main.py --all --every-file                               # process PDF and text twins
python main.py --all --json                                     # machine-readable output
python main.py --all --review                                   # decide the held ones yourself
```

`--review` is the human-in-the-loop. The pipeline escalates exactly the invoices it
should not decide alone — an FX booking, a revision of an already-paid invoice — and
`--review` turns that from a log line into a prompt:

```
╭─────────────── ⏸ Needs your decision ────────────────╮
│ TechParts International · 4,125.00 EUR               │
│                                                      │
│ Why it stopped: FX_BOOKING_REQUIRED                  │
│   • Invoice is denominated in EUR; Acme settles USD  │
╰──────────────────────────────────────────────────────╯
  [a]pprove payment · [r]eject · [h]old for later (h):
```

Approving there pays the invoice; the record keeps both the human's call and the
recommendation it overrode. Invoices the pipeline already settled are never
interrupted, and with no terminal attached (CI, a pipe, the test suite) the prompt
is skipped rather than blocking.

`--reserve-stock` is off by default. The sample invoices collectively demand ~90 units of
WidgetA against 15 on hand, because each is written to be judged on its own. Turn it on
and the first approvals exhaust the shelf, which is realistic but hides the finding each
later invoice was built to exercise.

Every run starts from a clean ledger so results are reproducible. Duplicate detection is
visible two ways: `--every-file` processes the PDF and text twins of the same invoice in
one run, and `--keep-ledger` carries state across runs so a re-run of the same invoice is
caught the second time.

---

## Tests

```bash
pytest -q      # 196 tests, ~3s
```

| File | Covers |
|---|---|
| `test_normalize.py` | OCR repair, item keys, dates, money, vendors |
| `test_readers.py` | Six formats, both CSV layouts, PDF accuracy vs ground truth |
| `test_validate.py` | Every finding code, aggregation, ledger awareness |
| `test_approve.py` | Policy thresholds, and the model-cannot-override guarantee |
| `test_pipeline.py` | All 17 decisions locked down, retry bounding, stock contention, human review |
| `test_llm_openai.py` | The model path over real HTTP against a stub endpoint |

`test_llm_openai.py` stands up a stub OpenAI-compatible server and drives the whole
pipeline through it. That verifies the parts a mocked SDK would skip -- request
serialization, the JSON repair loop, the tool-call protocol -- and proves the policy
floor still rejects INV-1013 when the model insists on approving it. No key, no
network, no provider account, so it runs in CI.

Two real bugs were caught by these tests during development: product names ending in
" X" being read as quantities, and OCR repair corrupting purchase-order references
(`PO-20260115` → `P0-20260115`).

---

## Layout

```
main.py                     CLI entry point
invoice_agents/
  workflow/                 the pipeline and its four steps
    pipeline.py             wires the steps in order, owns the retry loop
    ingest.py               STEP 1 - file in, Invoice out
    validate.py             STEP 2 - Invoice in, findings out
    approve.py              STEP 3 - findings in, decision out
    pay.py                  STEP 4 - decision in, payment or rejection out

  support/                  everything the steps stand on
    readers.py              reads PDF/TXT/JSON/CSV/XML
    normalize.py            OCR repair, dates, money, name matching
    db.py                   Acme's systems: inventory, vendor master, ledger
    tools.py                the 5 lookups validate and approve run against them
    llm.py                  Anthropic client + engine selection
    llm_openai.py           one adapter for Ollama / Grok / Groq / Gemini / OpenAI
    models.py               the typed objects passed between steps
    config.py               every policy threshold, in one place
    console.py              terminal output
    report.py               the HTML report
```

The split is the point: `workflow/` is the business process and reads top to bottom,
`support/` is the machinery it stands on. The dependency runs one way — nothing in
`support/` imports from `workflow/` — so any step can be read on its own without
chasing a cycle. Start at `workflow/pipeline.py`.

---

## Limitations

- **Payment is mocked.** No banking integration; `mock_payment` returns a reference.
- **Review is synchronous.** `--review` asks at the moment of escalation. A production
  system would queue the invoice and let a controller answer hours later, which is what
  LangGraph's `interrupt` plus a persisted checkpointer would give you.
- **No FX rates.** EUR invoices escalate rather than converting.
- **Vendor matching is exact on a normalized key**, plus former names. A genuinely
  misspelled vendor escalates rather than resolving.
- **The catalog is four items.** Real inventory would need indexed lookup and a
  per-vendor price list rather than one global list price.

### What I'd do next

1. Move `--review` onto LangGraph's `interrupt` so a held invoice can be answered days
   later instead of only in the moment.
2. Persist checkpoints to SQLite instead of memory — the audit trail currently dies with
   the process.
3. Confidence-weighted routing: send only low-confidence extractions to the critique
   pass, rather than all of them, to cut model spend.
4. Learn thresholds from outcomes — if controllers approve every FX escalation, the rule
   should adapt.
