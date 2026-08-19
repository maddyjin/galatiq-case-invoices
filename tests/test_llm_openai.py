"""The OpenAI-compatible adapter, exercised against a stub server.

A real HTTP round trip against a fake endpoint verifies the parts that unit
tests with a mocked SDK would skip: request serialization, the JSON repair loop,
and the tool-call protocol. No network, no model, no API key -- so this runs
anywhere, including CI.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from invoice_agents.support.llm import LLMUnavailable
from invoice_agents.support.llm_openai import OpenAICompatClient
from invoice_agents.support.models import ApprovalDecision, Invoice

# What the stub should do next, set per test.
SCRIPT: dict = {}


def _completion(content=None, tool_calls=None, finish="stop"):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-stub",
        "object": "chat.completion",
        "created": 0,
        "model": "stub",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep pytest output clean
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SCRIPT.setdefault("requests", []).append(body)

        replies = SCRIPT.get("replies", [])
        index = len(SCRIPT["requests"]) - 1
        reply = replies[index] if index < len(replies) else replies[-1]

        payload = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def stub():
    """A throwaway OpenAI-compatible endpoint on a random free port."""
    SCRIPT.clear()
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    yield SCRIPT, f"http://127.0.0.1:{port}/v1"
    server.shutdown()


@pytest.fixture
def client(stub):
    _, base_url = stub
    return OpenAICompatClient(model="stub-model", base_url=base_url, api_key="test")


VALID_DECISION = json.dumps({
    "decision": "reject", "rationale": "Stock is insufficient.",
    "confidence": 0.9, "policy_triggers": ["CRITICAL_FINDINGS"],
})


class TestStructuredOutput:
    def test_valid_json_is_parsed_into_the_model(self, stub, client):
        script, _ = stub
        script["replies"] = [_completion(VALID_DECISION)]

        result = client.structured(system="s", prompt="p", schema=ApprovalDecision)
        assert isinstance(result, ApprovalDecision)
        assert result.decision.value == "reject"

    def test_the_schema_is_sent_to_the_model(self, stub, client):
        script, _ = stub
        script["replies"] = [_completion(VALID_DECISION)]
        client.structured(system="s", prompt="p", schema=ApprovalDecision)

        system_message = script["requests"][0]["messages"][0]["content"]
        assert "policy_triggers" in system_message  # the schema really is inlined
        assert script["requests"][0]["response_format"] == {"type": "json_object"}

    def test_markdown_fences_are_tolerated(self, stub, client):
        """Models wrap JSON in fences however firmly you ask them not to."""
        script, _ = stub
        script["replies"] = [_completion(f"```json\n{VALID_DECISION}\n```")]
        assert client.structured(system="s", prompt="p", schema=ApprovalDecision).decision.value == "reject"

    def test_invalid_json_is_sent_back_for_repair(self, stub, client):
        script, _ = stub
        script["replies"] = [
            _completion('{"decision": "banana"}'),   # not a valid Decision
            _completion(VALID_DECISION),             # corrected
        ]

        result = client.structured(system="s", prompt="p", schema=ApprovalDecision)
        assert result.decision.value == "reject"
        assert len(script["requests"]) == 2

        # The second request must carry the failure so the model can act on it.
        repair_prompt = script["requests"][1]["messages"][-1]["content"]
        assert "did not validate" in repair_prompt

    def test_persistent_invalid_output_raises_rather_than_looping(self, stub, client):
        script, _ = stub
        script["replies"] = [_completion('{"nope": true}')]
        with pytest.raises(LLMUnavailable, match="could not produce a valid"):
            client.structured(system="s", prompt="p", schema=ApprovalDecision)

    def test_a_full_invoice_round_trips(self, stub, client):
        script, _ = stub
        script["replies"] = [_completion(json.dumps({
            "invoice_number": "INV-1001", "vendor": "Widgets Inc.",
            "invoice_date": "2026-01-15", "due_date": "2026-02-01",
            "line_items": [{"item": "WidgetA", "quantity": 10, "unit_price": 250.0,
                            "amount": 2500.0, "note": None}],
            "subtotal": 2500.0, "tax_amount": 0.0, "shipping": None, "total": 2500.0,
            "currency": "USD", "payment_terms": "Net 15", "notes": None, "revision": None,
        }))]

        invoice = client.structured(system="s", prompt="p", schema=Invoice)
        assert invoice.invoice_number == "INV-1001"
        assert invoice.line_items[0].quantity == 10


class TestToolCalling:
    def test_tools_are_converted_to_openai_format(self, stub, client):
        script, _ = stub
        script["replies"] = [_completion("done")]
        anthropic_tool = [{
            "name": "check_stock",
            "description": "Check stock",
            "input_schema": {"type": "object", "properties": {"item": {"type": "string"}}},
        }]

        client.with_tools(system="s", prompt="p", tools=anthropic_tool, dispatch_fn=lambda *_: {})

        sent = script["requests"][0]["tools"][0]
        assert sent["type"] == "function"
        assert sent["function"]["name"] == "check_stock"
        assert "properties" in sent["function"]["parameters"]

    def test_a_tool_call_is_dispatched_and_answered(self, stub, client):
        script, _ = stub
        script["replies"] = [
            _completion(None, tool_calls=[{
                "id": "call_1", "type": "function",
                "function": {"name": "check_stock",
                             "arguments": '{"item": "WidgetA", "quantity": 10}'},
            }], finish="tool_calls"),
            _completion("WidgetA is in stock."),
        ]
        seen = []

        def dispatch(name, args):
            seen.append((name, args))
            return {"sufficient": True, "available": 15}

        text, log = client.with_tools(system="s", prompt="p", tools=[], dispatch_fn=dispatch)

        assert seen == [("check_stock", {"item": "WidgetA", "quantity": 10})]
        assert text == "WidgetA is in stock."
        assert log and "check_stock" in log[0]

        # The tool result must go back as a `tool` role message.
        follow_up = script["requests"][1]["messages"][-1]
        assert follow_up["role"] == "tool"
        assert follow_up["tool_call_id"] == "call_1"

    def test_usage_is_tallied(self, stub, client):
        script, _ = stub
        script["replies"] = [_completion("hello")]
        client.text(system="s", prompt="p")
        assert client.usage.calls == 1
        assert client.usage.input_tokens == 11
        assert client.usage.output_tokens == 7


class TestPlainText:
    def test_text_returns_the_message_content(self, stub, client):
        script, _ = stub
        script["replies"] = [_completion("  a counter-argument  ")]
        assert client.text(system="s", prompt="p") == "a counter-argument"


class TestDescribe:
    @pytest.mark.parametrize("url,expected", [
        ("http://localhost:11434/v1", "Ollama (local)"),
        ("https://api.x.ai/v1", "xAI Grok"),
        ("https://api.groq.com/openai/v1", "Groq"),
    ])
    def test_known_endpoints_are_named(self, url, expected):
        from invoice_agents.support.llm import _endpoint_label
        assert _endpoint_label(url) == expected


# --------------------------------------------------------------------------
# End to end: the whole pipeline driven by a model over HTTP
# --------------------------------------------------------------------------

INVOICE_1001 = json.dumps({
    "invoice_number": "INV-1001", "vendor": "Widgets Inc.",
    "invoice_date": "2026-01-15", "due_date": "2026-02-01",
    "line_items": [
        {"item": "WidgetA", "quantity": 10, "unit_price": 250.0, "amount": 2500.0, "note": None},
        {"item": "WidgetB", "quantity": 5, "unit_price": 500.0, "amount": 2500.0, "note": None},
    ],
    "subtotal": 5000.0, "tax_amount": 0.0, "shipping": None, "total": 5000.0,
    "currency": "USD", "payment_terms": "Net 15", "notes": None, "revision": None,
})


class RoutingHandler(Handler):
    """Answers by inspecting what was asked, the way a real model would."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SCRIPT.setdefault("requests", []).append(body)
        blob = json.dumps(body)

        if body.get("tools") and not SCRIPT.get("tool_called"):
            SCRIPT["tool_called"] = True
            reply = _completion(None, tool_calls=[{
                "id": "call_1", "type": "function",
                "function": {"name": "check_stock",
                             "arguments": '{"item": "WidgetA", "quantity": 10}'},
            }], finish="tool_calls")
        elif body.get("response_format", {}).get("type") == "json_object":
            if '"title": "Invoice"' in blob or "invoice_number" in blob:
                reply = _completion(INVOICE_1001)
            elif "is_faithful" in blob:
                reply = _completion('{"is_faithful": true, "problems": [], "suggested_fixes": []}')
            else:
                reply = _completion(json.dumps({
                    "decision": "approve",
                    "rationale": "Stock confirmed and the total is within delegated authority.",
                    "confidence": 0.9, "policy_triggers": [],
                }))
        else:
            reply = _completion("Considered the opposite case; the approval still holds.")

        payload = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def routing_stub():
    SCRIPT.clear()
    server = HTTPServer(("127.0.0.1", 0), RoutingHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SCRIPT, f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


class TestPipelineOverHttp:
    """Proves the model-driven path runs end to end, without any provider."""

    def test_an_invoice_is_extracted_reviewed_and_paid_by_a_model(
        self, routing_stub, invoices, settings, db
    ):
        from invoice_agents.support.models import Decision, ExtractionMethod
        from invoice_agents.workflow.pipeline import run_invoice

        script, base_url = routing_stub
        client = OpenAICompatClient(model="stub-model", base_url=base_url, api_key="test")

        state, _ = run_invoice(invoices / "invoice_1001.txt", settings, client, db)

        # Ingest went through the model, not the deterministic fallback.
        assert state["extraction"].method is ExtractionMethod.LLM
        assert state["extraction"].invoice.invoice_number == "INV-1001"
        assert len(state["extraction"].invoice.line_items) == 2

        # Approval called a real tool and reached a decision.
        assert script.get("tool_called") is True
        assert state["approval"].final.decision is Decision.APPROVE
        assert state["approval"].critique  # the counter-argument pass ran
        assert state["payment"].status == "success"

        # Usage was tallied across every call the run made.
        assert client.usage.calls >= 4

    def test_the_policy_floor_still_binds_a_model_that_says_approve(
        self, routing_stub, invoices, settings, db
    ):
        """The stub always approves. INV-1013 must still be rejected."""
        from invoice_agents.support.models import Decision
        from invoice_agents.workflow.pipeline import run_invoice

        _, base_url = routing_stub
        client = OpenAICompatClient(model="stub-model", base_url=base_url, api_key="test")

        state, _ = run_invoice(invoices / "invoice_1013.json", settings, client, db)
        assert state["approval"].final.decision is Decision.REJECT
        assert "Policy floor applied" in state["approval"].final.rationale
