"""Structured, cached LLM calls over a LangChain chat model.

Two exception types, on purpose:
- LLMError: this request failed (output still invalid after re-asks, or a timeout).
  Callers may route the question to review or rejection.
- LLMUnavailable: nothing can work (replay-mode cache miss, no `claude` executable, login
  or key problems, a rate limit that outlasts the backoff). Callers must not catch it,
  so the whole run stops with a clear message.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from src.config import Settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

CACHE_VERSION = 1
MAX_REASKS = 2

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)
_UNAVAILABLE_ERRORS = {"AuthenticationError", "PermissionDeniedError", "RateLimitError"}


class LLMError(RuntimeError):
    """One request failed. Safe to route the question to review or rejection."""


class LLMUnavailable(RuntimeError):
    """The model cannot be used at all. Deliberately not an LLMError."""


class LLM(Protocol):
    def structured(
        self, *, model: str, system: str, user: str, schema: type[T], sample: int = 0
    ) -> T: ...


ChatFactory = Callable[[str, dict[str, Any]], Runnable]


def extract_json(text: str) -> Any:
    """Parse a JSON value from a reply that may be wrapped in a code fence or prose."""
    text = text.strip()
    if m := _FENCE.match(text):
        text = m.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def _reply_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        part if isinstance(part, str) else str(part.get("text", ""))
        for part in content
        if isinstance(part, (str, dict))
    )


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class CachedLLM:
    """Validates replies with Pydantic, re-asks on bad output, caches one file per request."""

    def __init__(self, settings: Settings, make_chat: ChatFactory) -> None:
        if settings.llm_mode not in ("auto", "replay"):
            raise LLMUnavailable(f"LLM_MODE must be 'auto' or 'replay', got {settings.llm_mode!r}")
        self._cache_dir = Path(settings.cache_dir)
        self._replay = settings.llm_mode == "replay"
        self._make_chat = make_chat
        self._guard = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self.live_calls = 0
        self.cost_usd = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def structured(
        self, *, model: str, system: str, user: str, schema: type[T], sample: int = 0
    ) -> T:
        schema_json = schema.model_json_schema()
        schema_sha = hashlib.sha256(_canonical(schema_json).encode("utf-8")).hexdigest()
        key = hashlib.sha256(
            _canonical(
                {
                    "model": model,
                    "system": system,
                    "user": user,
                    "schema": schema_json,
                    "sample": sample,
                }
            ).encode("utf-8")
        ).hexdigest()
        with self._key_lock(key):
            if (hit := self._read(key, schema, schema_sha)) is not None:
                return hit
            if self._replay:
                raise LLMUnavailable(
                    f"Replay mode: no cached response for {schema.__name__} "
                    f"(model {model!r}, sample {sample}, key {key[:12]}). "
                    "Run once with LLM_MODE=auto to record it."
                )
            result, meta = self._ask(model, system, user, schema, schema_json)
            self._write(key, schema, schema_sha, sample, model, result, meta)
            return result

    def _key_lock(self, key: str) -> threading.Lock:
        with self._guard:
            return self._key_locks.setdefault(key, threading.Lock())

    def _ask(
        self, model: str, system: str, user: str, schema: type[T], schema_json: dict[str, Any]
    ) -> tuple[T, dict[str, Any]]:
        base_prompt = (
            f"{user}\n\nReply with exactly one JSON object that conforms to this JSON schema. "
            f"No prose before or after it, and no code fences.\n{_canonical(schema_json)}"
        )
        prompt = base_prompt
        cost: float | None = None
        duration = 0.0
        tokens = {"prompt_tokens": None, "completion_tokens": None}
        problem = ""
        for attempt in range(MAX_REASKS + 1):
            raw, meta = self._invoke(model, system, prompt, schema_json)
            duration += meta["duration_seconds"]
            if meta["cost_usd"] is not None:
                cost = (cost or 0.0) + meta["cost_usd"]
            for name, used in list(tokens.items()):
                if meta[name] is not None:
                    tokens[name] = (used or 0) + meta[name]
            try:
                result = schema.model_validate(extract_json(raw))
            except ValueError as exc:  # JSONDecodeError and pydantic ValidationError
                problem = str(exc)
                log.warning(
                    "%s reply invalid (attempt %d): %s", schema.__name__, attempt + 1, problem[:200]
                )
                prompt = (
                    f"{base_prompt}\n\nYour previous reply was rejected.\n"
                    f"Previous reply:\n{raw[:3000]}\nError:\n{problem[:1500]}\n"
                    "Reply again with the corrected JSON object only."
                )
                continue
            return result, {
                "resolved_model": meta["resolved_model"],
                "cost_usd": cost,
                "duration_seconds": round(duration, 3),
                **tokens,
            }
        raise LLMError(
            f"{schema.__name__} still invalid after {MAX_REASKS} re-asks. Last error: {problem[:500]}"
        )

    def _invoke(
        self, model: str, system: str, prompt: str, schema_json: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        chat = self._make_chat(model, schema_json)
        messages: list[BaseMessage] = [HumanMessage(prompt)]
        if system:
            messages.insert(0, SystemMessage(system))
        start = time.monotonic()
        try:
            reply = chat.invoke(messages)
        except (LLMError, LLMUnavailable):
            raise
        except Exception as exc:
            names = {cls.__name__ for cls in type(exc).__mro__}
            if names & _UNAVAILABLE_ERRORS:
                raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc
            raise LLMError(f"model call failed: {type(exc).__name__}: {exc}") from exc
        duration = time.monotonic() - start
        info = reply.response_metadata or {}
        cost = info.get("cost_usd")
        usage = getattr(reply, "usage_metadata", None) or {}
        prompt_tokens, completion_tokens = usage.get("input_tokens"), usage.get("output_tokens")
        with self._guard:
            self.live_calls += 1
            self.cost_usd += cost or 0.0
            self.prompt_tokens += prompt_tokens or 0
            self.completion_tokens += completion_tokens or 0
        return _reply_text(reply), {
            "resolved_model": info.get("resolved_model") or info.get("model_name") or model,
            "cost_usd": cost,
            "duration_seconds": duration,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    def _path(self, key: str) -> Path:
        return self._cache_dir / f"{key}.json"

    def _read(self, key: str, schema: type[T], schema_sha: str) -> T | None:
        path = self._path(key)
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            log.warning("unreadable cache entry %s treated as a miss", path.name)
            return None
        if entry.get("version") != CACHE_VERSION or entry.get("schema_sha256") != schema_sha:
            return None
        try:
            return schema.model_validate(entry["output"])
        except (KeyError, ValueError):
            return None

    def _write(
        self,
        key: str,
        schema: type[T],
        schema_sha: str,
        sample: int,
        model: str,
        result: T,
        meta: dict[str, Any],
    ) -> None:
        entry = {
            "version": CACHE_VERSION,
            "schema": schema.__name__,
            "schema_sha256": schema_sha,
            "sample": sample,
            "requested_model": model,
            "resolved_model": meta["resolved_model"],
            "cost_usd": meta["cost_usd"],
            "duration_seconds": meta["duration_seconds"],
            "prompt_tokens": meta["prompt_tokens"],
            "completion_tokens": meta["completion_tokens"],
            "output": result.model_dump(mode="json"),
        }
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._cache_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(entry, fh, ensure_ascii=False, indent=2, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, self._path(key))
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def build_llm(settings: Settings) -> LLM:
    """The cached client over the backend that settings.llm_backend names."""
    if settings.llm_backend == "claude_cli":
        from src.llm.claude_cli import ClaudeCLIChat

        def make_cli(model: str, schema: dict[str, Any]) -> Runnable:
            return ClaudeCLIChat(model=model, json_schema=schema)

        return CachedLLM(settings, make_cli)
    if settings.llm_backend == "openai_compat":
        from src.llm.openai_compat import openai_chat_factory

        return CachedLLM(settings, openai_chat_factory(settings))
    raise LLMUnavailable(
        f"LLM_BACKEND must be 'claude_cli' or 'openai_compat', got {settings.llm_backend!r}"
    )
