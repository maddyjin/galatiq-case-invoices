"""Reasoning engine for any OpenAI-compatible endpoint.

One adapter covers Ollama (local, free), xAI Grok, Groq, OpenAI, and Gemini's
compatibility endpoint -- they all speak the same protocol, so the choice is a
base URL rather than a code change. Selected by setting `ACME_BASE_URL`.

Two deliberate differences from the Anthropic client:

* **Structured output is JSON mode plus validation, not a schema contract.**
  Small local models do not reliably honour `json_schema`, so the schema goes in
  the prompt, the reply is validated with Pydantic, and a validation failure is
  handed back to the model to correct. That works on every endpoint, and the
  repair loop is the same self-correction idea the pipeline uses elsewhere.
* **Tool calling degrades instead of failing.** A 7B model may not support tools
  at all. If the endpoint rejects them, the call is retried without tools and the
  approval step reasons from the findings it was given, which it can do unaided.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .llm import LLMClient, LLMUnavailable
from .models import LLMUsage

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.MULTILINE)


def _strip_fences(text: str) -> str:
    """Models wrap JSON in markdown fences no matter how firmly you ask them not to."""
    return _FENCE.sub("", text or "").strip()


class OpenAICompatClient(LLMClient):
    """Drop-in replacement for `LLMClient` against an OpenAI-compatible API."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "not-needed",
        offline: bool = False,
        max_retries: int = 3,
        usage: LLMUsage | None = None,
        label: str | None = None,
    ) -> None:
        super().__init__(model=model, offline=offline, max_retries=max_retries, usage=usage)
        self.base_url = base_url
        self.api_key = api_key
        self.label = label or base_url
        self._supports_tools = True

    # -- availability ------------------------------------------------------

    def available(self) -> bool:
        if self.offline:
            return False
        try:
            self._ensure_client()
        except Exception as exc:  # noqa: BLE001 - a missing SDK should degrade, not crash
            logger.warning("OpenAI-compatible client unavailable: %s", exc)
            return False
        return True

    def describe(self) -> str:
        if self.offline:
            return "offline (deterministic rules only, --offline)"
        return f"{self.model} via {self.label}"

    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, max_retries=0)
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
        """Ask for JSON, validate it, and hand back any validation error to fix."""
        if not self.available():
            raise LLMUnavailable("No reasoning engine configured")

        client = self._ensure_client()
        instructions = (
            f"{system}\n\n"
            "Reply with a single JSON object and nothing else -- no prose, no markdown fences. "
            "It must validate against this JSON Schema:\n\n"
            f"{json.dumps(schema.model_json_schema(), indent=2)}"
        )
        messages: list[dict] = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ]

        last_error: Exception | None = None
        for attempt in range(2):
            response = self._call_with_retry(
                lambda: client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                    **({"temperature": temperature} if temperature is not None else {}),
                )
            )
            self._record_usage(response)
            raw = response.choices[0].message.content or ""

            try:
                return schema.model_validate_json(_strip_fences(raw))
            except (ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning("Model returned invalid %s (attempt %d)", schema.__name__, attempt + 1)
                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": (
                        f"That did not validate against the schema:\n{exc}\n\n"
                        "Return the corrected JSON object only."
                    ),
                })

        raise LLMUnavailable(f"Model could not produce a valid {schema.__name__}: {last_error}")

    def text(self, *, system: str, prompt: str, max_tokens: int = 2000) -> str:
        if not self.available():
            raise LLMUnavailable("No reasoning engine configured")

        client = self._ensure_client()
        response = self._call_with_retry(
            lambda: client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                max_tokens=max_tokens,
            )
        )
        self._record_usage(response)
        return (response.choices[0].message.content or "").strip()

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
        """Run a tool-use loop, falling back to plain reasoning if unsupported."""
        if not self.available():
            raise LLMUnavailable("No reasoning engine configured")

        client = self._ensure_client()
        converted = [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
            }
            for tool in tools
        ]

        messages: list[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        tool_log: list[str] = []
        final_text = ""

        for _ in range(max_rounds):
            try:
                response = self._call_with_retry(
                    lambda: client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        max_tokens=max_tokens,
                        **({"tools": converted} if self._supports_tools else {}),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                if self._supports_tools and _looks_like_tool_rejection(exc):
                    # The endpoint or model has no tool support. Approval can still
                    # reason from the findings it was handed, so carry on without.
                    logger.warning("Endpoint rejected tools; continuing without them: %s", exc)
                    self._supports_tools = False
                    continue
                raise

            self._record_usage(response)
            message = response.choices[0].message
            final_text = (message.content or "").strip()

            calls = getattr(message, "tool_calls", None) or []
            if not calls:
                break

            messages.append(message.model_dump(exclude_none=True))
            for call in calls:
                name = call.function.name
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                output = dispatch_fn(name, arguments)
                rendered = json.dumps(output, default=str)
                tool_log.append(f"{name}({json.dumps(arguments)}) -> {rendered[:180]}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": rendered,
                })

        return final_text, tool_log

    # -- internals ---------------------------------------------------------

    def _record_usage(self, response) -> None:
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.usage.add(
                getattr(usage, "prompt_tokens", 0) or 0,
                getattr(usage, "completion_tokens", 0) or 0,
            )


def _looks_like_tool_rejection(exc: Exception) -> bool:
    message = str(exc).lower()
    return "tool" in message and any(
        word in message for word in ("support", "not supported", "unsupported", "invalid", "unknown")
    )
