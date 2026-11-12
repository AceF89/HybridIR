"""A minimal LLM client seam.

The LLM-backed features (HyDE, query rewriting, the faithfulness judge) need a
plain text-in / text-out model, but nothing else in the package should care which
provider that is, nor be forced to install an SDK just to import the pipeline. So
the entire LLM surface is this one small Protocol.

The default implementation calls the Anthropic Messages API; tests inject
``FakeLLM``; swapping providers means writing one class, not editing the pipeline.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    """Text in, text out. The whole contract the rest of the package depends on."""

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = 512) -> str: ...


class FakeLLM:
    """Deterministic stand-in for tests -- no network, no API key.

    Returns a fixed ``reply`` when given one, otherwise a templated echo, and
    records every prompt it saw so tests can assert on what was asked.
    """

    def __init__(self, reply: str | None = None) -> None:
        self._reply = reply
        self.calls: list[str] = []

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = 512) -> str:
        self.calls.append(prompt)
        return self._reply if self._reply is not None else f"hypothetical answer to: {prompt}"


class AnthropicClient:
    """Default backend. Needs the optional ``[llm]`` extra and an API key.

    A small, fast model is plenty for query transforms; override ``model`` for the
    judge or anything that wants more reasoning.
    """

    def __init__(self, model: str = "claude-haiku-5-5", api_key: str | None = None) -> None:
        import anthropic  # lazy: only installed with the [llm] extra

        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key)  # falls back to the env key

    def complete(self, prompt: str, *, system: str | None = None, max_tokens: int = 512) -> str:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system is not None:
            kwargs["system"] = system
        msg = self._client.messages.create(**kwargs)
        return "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
