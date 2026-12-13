"""Local LLM backends for HAMILTON explanations (Qwen3 via Ollama or llama.cpp server).

httpx is imported lazily so the ranker and the tests never need it. Both backends ask for JSON
constrained to ``REPLY_SCHEMA`` and turn Qwen3's thinking off (``/no_think`` in the prompt; Ollama's
``think: false`` as well).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

REPLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string", "description": "Exactly two sentences."},
        "suggested_line": {"type": "string", "description": "One empathetic sentence the agent can say."},
    },
    "required": ["explanation", "suggested_line"],
    "additionalProperties": False,
}


class LLMBackend(Protocol):
    """A local LLM that returns a parsed JSON reply."""
    def complete(self, system: str, user: str, timeout_s: float) -> dict[str, Any]:
        """Return the parsed JSON reply. Raise on any error or timeout."""
        ...


class ChatBackend(Protocol):
    """A local LLM with tool calling, used by the HAMILTON agents (``air.hamilton.agentic``)."""
    model: str

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, schema: dict[str, Any] | None,
             timeout_s: float, max_tokens: int, cancel: threading.Event | None = None) -> ChatReply:
        """One chat turn. Raise on any error, on timeout, or (``Cancelled``) when ``cancel`` is set."""
        ...


class Cancelled(Exception):
    """The caller gave up on this LLM request (e.g. the call handed off); the connection was dropped."""


@dataclass(frozen=True)
class ToolCall:
    """A tool call the model asked for."""
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatReply:
    """One assistant turn: text (possibly JSON) and/or tool calls, plus token counts for the trace."""
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    prompt_tokens: int | None = None
    output_tokens: int | None = None

    def as_message(self) -> dict[str, Any]:
        """The assistant message to append to the conversation."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [{"type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                                 for c in self.tool_calls]
        return msg


def _args(raw: object) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return val if isinstance(val, dict) else {}
    return {}


def _strip_think(text: str) -> str:
    # Qwen3 may still emit an empty <think></think> block before the JSON.
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


class OllamaBackend:
    """Ollama ``/api/chat`` with a JSON schema and ``/no_think``.

    ``num_thread`` caps the CPU threads Ollama uses, so the LLM cannot starve EMOTE on a laptop;
    ``keep_alive`` keeps the model loaded between triggers (loading takes seconds).
    """
    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434", max_tokens: int = 160,
                 temperature: float = 0.2, num_thread: int | None = None, keep_alive: str = "30m") -> None:
        self.model, self.base_url = model, base_url.rstrip("/")
        self.max_tokens, self.temperature = max_tokens, temperature
        self.num_thread, self.keep_alive = num_thread, keep_alive

    def _options(self, max_tokens: int) -> dict[str, Any]:
        opts: dict[str, Any] = {"temperature": self.temperature, "num_predict": max_tokens}
        if self.num_thread:
            opts["num_thread"] = self.num_thread
        return opts

    def warm(self, messages: list[dict[str, Any]] | None = None, tools: list[dict[str, Any]] | None = None,
             timeout_s: float = 180.0) -> None:
        """Load the model and, given the agent's system prompt and tools, pre-fill Ollama's prompt cache
        with that prefix so the first real run only evaluates its own facts. Raise on failure."""
        import httpx

        if messages is None:
            body: dict[str, Any] = {"model": self.model, "keep_alive": self.keep_alive}
            url = f"{self.base_url}/api/generate"
        else:
            body = {"model": self.model, "messages": messages, "stream": False, "think": False,
                    "keep_alive": self.keep_alive, "options": self._options(1)}
            if tools:
                body["tools"] = tools
            url = f"{self.base_url}/api/chat"
        r = httpx.post(url, json=body, timeout=timeout_s)
        r.raise_for_status()

    def complete(self, system: str, user: str, timeout_s: float) -> dict[str, Any]:
        import httpx

        r = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "stream": False,
                "think": False,
                "format": REPLY_SCHEMA,
                "keep_alive": self.keep_alive,
                "options": self._options(self.max_tokens),
            },
            timeout=timeout_s,
        )
        r.raise_for_status()
        return json.loads(_strip_think(r.json()["message"]["content"]))

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, schema: dict[str, Any] | None,
             timeout_s: float, max_tokens: int, cancel: threading.Event | None = None) -> ChatReply:
        """Streams the reply so a deadline or ``cancel`` closes the connection mid-generation, which makes
        Ollama stop generating and frees the (single) model for the next request."""
        import httpx

        body: dict[str, Any] = {
            "model": self.model, "messages": messages, "stream": True, "think": False,
            "keep_alive": self.keep_alive, "options": self._options(max_tokens),
        }
        if tools:
            body["tools"] = tools
        if schema is not None:
            body["format"] = schema
        deadline = time.monotonic() + timeout_s
        # Ollama sends the headers with the first generated token, so a cancel or the deadline takes effect
        # at the first token at the latest; closing the stream then makes Ollama stop generating.
        try:
            with httpx.stream("POST", f"{self.base_url}/api/chat", json=body,
                              timeout=httpx.Timeout(timeout_s, connect=5.0)) as r:
                r.raise_for_status()
                return self._read(r, deadline, timeout_s, cancel)
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"no complete reply within {timeout_s:.0f} s") from exc

    @staticmethod
    def _read(r: Any, deadline: float, timeout_s: float, cancel: threading.Event | None) -> ChatReply:
        """Collect a streamed ``/api/chat`` reply (content pieces and tool calls)."""
        content: list[str] = []
        calls: list[ToolCall] = []
        for line in r.iter_lines():
            if cancel is not None and cancel.is_set():
                raise Cancelled
            if time.monotonic() > deadline:
                raise TimeoutError(f"no complete reply within {timeout_s:.0f} s")
            if not line.strip():
                continue
            chunk = json.loads(line)
            if chunk.get("error"):
                raise RuntimeError(str(chunk["error"]))
            msg = chunk.get("message") or {}
            if msg.get("content"):
                content.append(msg["content"])
            for c in msg.get("tool_calls") or ():
                if isinstance(c, dict) and c.get("function"):
                    calls.append(ToolCall(str(c["function"]["name"]), _args(c["function"].get("arguments"))))
            if chunk.get("done"):
                return ChatReply(_strip_think("".join(content)), tuple(calls), chunk.get("prompt_eval_count"),
                                 chunk.get("eval_count"))
        raise ConnectionError("Ollama stream ended before the reply was done")


class LlamaCppBackend:
    """llama.cpp ``llama-server`` OpenAI-compatible endpoint."""

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:8080", max_tokens: int = 160,
                 temperature: float = 0.2) -> None:
        self.model, self.base_url = model, base_url.rstrip("/")
        self.max_tokens, self.temperature = max_tokens, temperature

    def complete(self, system: str, user: str, timeout_s: float) -> dict[str, Any]:
        import httpx

        r = httpx.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "hamilton_explanation", "schema": REPLY_SCHEMA},
                },
            },
            timeout=timeout_s,
        )
        r.raise_for_status()
        return json.loads(_strip_think(r.json()["choices"][0]["message"]["content"]))

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, schema: dict[str, Any] | None,
             timeout_s: float, max_tokens: int, cancel: threading.Event | None = None) -> ChatReply:
        """OpenAI-style tools; needs ``llama-server --jinja`` for Qwen3 tool calling. Not streamed, so
        ``cancel`` is only checked before the request."""
        if cancel is not None and cancel.is_set():
            raise Cancelled
        import httpx

        msgs = []
        for m in messages:  # OpenAI wants tool-call arguments as a JSON string
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [{"id": f"call_{i}", "type": "function",
                                    "function": {"name": c["function"]["name"],
                                                 "arguments": json.dumps(c["function"]["arguments"])}}
                                   for i, c in enumerate(m["tool_calls"])]
            msgs.append(m)
        body: dict[str, Any] = {"model": self.model, "messages": msgs, "max_tokens": max_tokens,
                                "temperature": self.temperature,
                                "chat_template_kwargs": {"enable_thinking": False}}
        if tools:
            body["tools"] = tools
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}
        r = httpx.post(f"{self.base_url}/v1/chat/completions", json=body, timeout=timeout_s)
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        calls = tuple(ToolCall(str(c["function"]["name"]), _args(c["function"].get("arguments")))
                      for c in msg.get("tool_calls") or () if isinstance(c, dict) and c.get("function"))
        usage = data.get("usage") or {}
        return ChatReply(_strip_think(msg.get("content") or ""), calls, usage.get("prompt_tokens"),
                         usage.get("completion_tokens"))


def make_backend(kind: str, model: str, base_url: str, max_tokens: int, temperature: float,
                 num_thread: int | None = None) -> LLMBackend | None:
    """Build the configured backend, or None to run on templates only."""
    if kind == "ollama":
        return OllamaBackend(model, base_url, max_tokens, temperature, num_thread)
    if kind == "llamacpp":
        return LlamaCppBackend(model, base_url, max_tokens, temperature)
    return None


# ------------------------------------------------------------------------------- one model, one request
class Busy(RuntimeError):
    """The local model is serving another agent and this request does not wait (EMOTE supervisor)."""


class LLMGate:
    """One LLM request at a time on the local model server, with priorities.

    Two agents share one Ollama on a laptop CPU: HAMILTON's decision / briefing agents (priority 1) and
    the EMOTE supervisor (priority 0). Running both at once doubles the CPU the LLM takes away from
    EMOTE's 1 s ticks and makes each reply slower. So requests are serialised: a higher-priority request
    cancels a lower-priority one in flight (its stream is closed at the next token, which stops Ollama)
    and waits for it to end; a request that may not wait (``wait_s=0``) fails with ``Busy``.
    """

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._holder: tuple[int, threading.Event] | None = None
        self.preemptions = 0
        self.busy_refusals = 0

    def acquire(self, priority: int, cancel: threading.Event, wait_s: float) -> bool:
        deadline = time.monotonic() + max(0.0, wait_s)
        with self._cv:
            while self._holder is not None:
                held_p, held_cancel = self._holder
                if priority > held_p and not held_cancel.is_set():
                    held_cancel.set()  # pre-empt the lower-priority request
                    self.preemptions += 1
                rem = deadline - time.monotonic()
                if rem <= 0 or cancel.is_set():
                    self.busy_refusals += 1
                    return False
                self._cv.wait(min(rem, 0.1))
            self._holder = (priority, cancel)
            return True

    def release(self) -> None:
        with self._cv:
            self._holder = None
            self._cv.notify_all()

    @property
    def busy(self) -> bool:
        return self._holder is not None


class GatedBackend:
    """Wraps a ``ChatBackend`` so every ``chat`` goes through an ``LLMGate``.

    ``wait=True`` (HAMILTON): wait up to the request's own timeout, pre-empting lower priorities.
    ``wait=False`` (EMOTE supervisor): raise ``Busy`` at once if the model is in use.
    """

    def __init__(self, inner: Any, gate: LLMGate, priority: int, wait: bool) -> None:
        self.inner, self.gate, self.priority, self.wait = inner, gate, priority, wait
        self.model = getattr(inner, "model", "")

    def __getattr__(self, name: str) -> Any:  # warm(), base_url, ... pass through
        return getattr(self.inner, name)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, schema: dict[str, Any] | None,
             timeout_s: float, max_tokens: int, cancel: threading.Event | None = None) -> ChatReply:
        own = cancel if cancel is not None else threading.Event()
        t0 = time.monotonic()
        if not self.gate.acquire(self.priority, own, timeout_s if self.wait else 0.0):
            if own.is_set():
                raise Cancelled
            raise Busy("local model busy with another agent")
        try:
            left = max(0.5, timeout_s - (time.monotonic() - t0))
            return self.inner.chat(messages, tools, schema, left, max_tokens, cancel=own)
        finally:
            self.gate.release()


_GATES: dict[str, LLMGate] = {}
_GATES_LOCK = threading.Lock()


def shared_gate(base_url: str) -> LLMGate:
    """The process-wide gate for one model server URL (all agents in this process share it)."""
    with _GATES_LOCK:
        return _GATES.setdefault(base_url.rstrip("/"), LLMGate())
