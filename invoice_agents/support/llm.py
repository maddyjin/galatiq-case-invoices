"""Anthropic client wrapper: structured output, retries, usage accounting.

Three things this layer guarantees to the agents above it:

1. **Structured or nothing.** Every call returns a validated Pydantic model or
   raises. No agent parses free text out of a model response.
2. **Optional.** `available()` is false when there's no credential or the run is
   `--offline`, and every agent has a deterministic path for that case. The
   pipeline must be runnable by a reviewer with no API key.
3. **Accounted for.** Token usage is tallied per run so the HTML report can show
   what automating an invoice actually costs.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TypeVar

from pydantic import BaseModel

from .config import DEFAULT_MODEL
from .models import LLMUsage

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Retried with backoff; anything else fails fast so bugs surface immediately.
_RETRYABLE = ("overloaded", "rate_limit", "429", "502", "503", "529", "timeout", "connection")


class LLMUnavailable(RuntimeError):
    """Raised when a model call is required but no engine is configured."""


class LLMClient:
    """Thin wrapper over the Anthropic Messages API.

    Deliberately not a LangChain chat model: the pipeline needs strict Pydantic
    validation and per-call usage accounting, and going direct keeps the failure
    modes legible.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        offline: bool = False,
        max_retries: int = 3,
        usage: LLMUsage | None = None,
    ) -> None:
        self.model = model
        self.offline = offline
        self.max_retries = max_retries
        self.usage = usage if usage is not None else LLMUsage()
        self._client = None

    # -- availability ------------------------------------------------------

    @staticmethod
    def has_credentials() -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    def available(self) -> bool:
        """True when this client can actually reach a model."""
        if self.offline or not self.has_credentials():
            return False
        try:
            self._ensure_client()
        except Exception as exc:  # noqa: BLE001 - a broken SDK should degrade, not crash
            logger.warning("Anthropic client unavailable, falling back to offline: %s", exc)
            return False
        return True

    def describe(self) -> str:
        """One-line engine description for logs and the report header."""
        if self.offline:
            return "offline (deterministic rules only, --offline)"
        if not self.has_credentials():
            return "offline (deterministic rules only, no ANTHROPIC_API_KEY)"
        return f"Anthropic {self.model}"

    def _ensure_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    # -- calls -------------------------------------------------------------

    def structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        max_tokens: int = 8000,
        temperature: float | None = None,
    ) -> T:
        """Return a validated instance of `schema`, or raise `LLMUnavailable`."""
        if not self.available():
            raise LLMUnavailable("No reasoning engine configured")

        client = self._ensure_client()
        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_format": schema,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature

        response = self._call_with_retry(lambda: client.messages.parse(**kwargs))
        self._record(response)

        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            raise LLMUnavailable(f"Model returned no parseable {schema.__name__}")
        return parsed

    def text(self, *, system: str, prompt: str, max_tokens: int = 2000) -> str:
        """Return plain text. Used only for narrative critique, never for data."""
        if not self.available():
            raise LLMUnavailable("No reasoning engine configured")

        client = self._ensure_client()
        response = self._call_with_retry(
            lambda: client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
        )
        self._record(response)
        return "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ).strip()

    def with_tools(
        self,
        *,
        system: str,
        prompt: str,
        tools: list[dict],
        dispatch_fn,
        max_rounds: int = 4,
        max_tokens: int = 4000,
    ) -> tuple[str, list[str]]:
        """Run a tool-use loop and return the final text plus a log of calls made.

        The log is what makes the agent auditable: a controller reviewing a
        decision can see exactly which inventory and vendor lookups informed it,
        with their real return values.
        """
        if not self.available():
            raise LLMUnavailable("No reasoning engine configured")

        import json

        client = self._ensure_client()
        messages: list[dict] = [{"role": "user", "content": prompt}]
        tool_log: list[str] = []
        final_text = ""

        for _ in range(max_rounds):
            response = self._call_with_retry(
                lambda: client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    system=system,
                    messages=messages,
                    tools=tools,
                )
            )
            self._record(response)

            final_text = "".join(
                block.text for block in response.content if getattr(block, "type", None) == "text"
            ).strip()

            if response.stop_reason != "tool_use":
                break

            # The assistant turn must be echoed back verbatim so any thinking
            # blocks stay attached to the tool calls they justify.
            messages.append({"role": "assistant", "content": response.content})

            results = []
            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                output = dispatch_fn(block.name, dict(block.input))
                rendered = json.dumps(output, default=str)
                tool_log.append(f"{block.name}({json.dumps(dict(block.input))}) -> {rendered[:180]}")
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": rendered}
                )
            messages.append({"role": "user", "content": results})

        return final_text, tool_log

    # -- internals ---------------------------------------------------------

    def _call_with_retry(self, fn):
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001 - classified below
                last = exc
                message = str(exc).lower()
                if not any(token in message for token in _RETRYABLE):
                    raise
                backoff = 2**attempt
                logger.warning(
                    "Model call failed (attempt %d/%d), retrying in %ds: %s",
                    attempt + 1,
                    self.max_retries,
                    backoff,
                    exc,
                )
                time.sleep(backoff)
        raise LLMUnavailable(f"Model call failed after {self.max_retries} attempts: {last}")

    def _record(self, response) -> None:
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.usage.add(
                getattr(usage, "input_tokens", 0) or 0,
                getattr(usage, "output_tokens", 0) or 0,
            )


# --------------------------------------------------------------------------
# Provider selection
# --------------------------------------------------------------------------

# Friendly names for the endpoints people actually point this at.
_KNOWN_ENDPOINTS = (
    ("localhost:11434", "Ollama (local)"),
    ("127.0.0.1:11434", "Ollama (local)"),
    ("api.x.ai", "xAI Grok"),
    ("api.groq.com", "Groq"),
    ("generativelanguage.googleapis.com", "Google Gemini"),
    ("api.openai.com", "OpenAI"),
)


def _endpoint_label(base_url: str) -> str:
    for fragment, name in _KNOWN_ENDPOINTS:
        if fragment in base_url:
            return name
    return base_url


def build_llm(settings) -> LLMClient:
    """Pick a reasoning engine from the environment.

    Precedence:

    1. `--offline` wins outright; nothing is called.
    2. `ACME_BASE_URL` selects the OpenAI-compatible adapter. One setting covers
       Ollama, Grok, Groq, OpenAI, and Gemini, because they share a protocol.
    3. `ANTHROPIC_API_KEY` selects the native Anthropic client.
    4. Otherwise the pipeline runs deterministically and says so.

    The base URL takes precedence over the Anthropic key so that setting it in
    `.env` is enough to switch engines, without unsetting anything.
    """
    if settings.offline:
        return LLMClient(model=settings.model, offline=True)

    base_url = os.environ.get("ACME_BASE_URL", "").strip()
    if base_url:
        from .llm_openai import OpenAICompatClient

        return OpenAICompatClient(
            model=os.environ.get("ACME_MODEL", settings.model),
            base_url=base_url,
            # Local servers ignore the key but the SDK insists on a non-empty one.
            api_key=os.environ.get("ACME_API_KEY", "not-needed"),
            label=_endpoint_label(base_url),
        )

    return LLMClient(model=settings.model, offline=False)
