"""OpenAI-compatible backend (Groq first) through langchain-openai.

Groq specifics handled here, from its docs (structured-outputs, rate-limits, reasoning):
- Strict structured outputs: every property required, additionalProperties false, only a
  schema subset. `strictify` converts a Pydantic schema. Pydantic still enforces the full rules.
- Rate limits: the OpenAI client's own retries are off (they would burn the daily request quota).
  A 429 waits for retry-after, up to MAX_WAIT_SECONDS in total. A daily limit raises
  LLMUnavailable with the reset time.
- The free tier allows 8K tokens per minute per model, so a request whose prompt plus
  max_completion_tokens is too big can be refused with HTTP 413. It is sent again with a smaller
  completion limit when enough room is left. Otherwise it becomes a clear LLMError.
- Strict mode can still answer HTTP 400 "Failed to generate/validate JSON". That is retried once.
- Reasoning text stays out of the content (`include_reasoning` for gpt-oss, `reasoning_format`
  for qwen).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import openai
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from src.config import Settings
from src.llm.client import ChatFactory, LLMError, LLMUnavailable

log = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 180
MAX_COMPLETION_TOKENS = 4096
# Below this, a reply would most likely be cut off.
MIN_COMPLETION_TOKENS = 2500
MAX_CONCURRENT_PER_MODEL = 2
MAX_WAIT_SECONDS = 300.0
# One wait this long is a daily limit (the per-minute limits reset within a minute).
DAILY_WAIT_SECONDS = 120.0

_KEEP = {"type", "properties", "required", "additionalProperties", "items", "enum", "anyOf",
         "$ref", "$defs", "description"}  # fmt: skip
_DURATION = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?")
_TOO_LARGE = re.compile(r"Limit (\d+), Requested (\d+)")
_BAD_JSON = re.compile(r"Failed to (?:generate|validate) JSON")
_DAILY_NAMES = re.compile(r"\b(RPD|TPD)\b|per day", re.IGNORECASE)

_semaphores: dict[str, threading.BoundedSemaphore] = {}
_semaphores_guard = threading.Lock()


def strictify(schema: Any) -> Any:
    """Convert a Pydantic JSON schema to Groq's strict subset."""
    if isinstance(schema, list):
        return [strictify(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    if "$ref" in schema:
        return {"$ref": schema["$ref"]}
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "const":
            out["enum"] = [value]
        elif key == "properties" or key == "$defs":
            out[key] = {name: strictify(sub) for name, sub in value.items()}
        elif key in ("items", "anyOf"):
            out[key] = strictify(value)
        elif key in _KEEP:
            out[key] = value
    if out.get("type") == "object" or "properties" in out:
        out["required"] = list(out.get("properties", {}))
        out["additionalProperties"] = False
    return out


def reasoning_params(model: str) -> dict[str, Any]:
    if model.startswith("openai/gpt-oss"):
        return {"include_reasoning": False}
    if model.startswith("qwen/"):
        return {"reasoning_format": "hidden"}
    return {}


def _seconds(text: str) -> float | None:
    """Parse '2', '7.66s', '2m59.56s' or '14m22.5s'."""
    try:
        return float(text)
    except ValueError:
        pass
    m = _DURATION.fullmatch(text.strip())
    if not m or not any(m.groups()):
        return None
    h, mi, s = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mi * 60 + s


def retry_after_seconds(exc: openai.RateLimitError) -> float | None:
    headers = exc.response.headers
    if (value := headers.get("retry-after")) and (secs := _seconds(value)) is not None:
        return secs
    if m := re.search(r"try again in ([0-9hms.]+?)\.?(?:\s|$)", str(exc)):
        return _seconds(m.group(1))
    return None


class GroqSafeChat(ChatOpenAI):
    """ChatOpenAI with a concurrency cap, 429 waits and clear errors for 413 and truncation."""

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        with _semaphores_guard:
            sem = _semaphores.setdefault(
                f"{self.openai_api_base}|{self.model_name}",
                threading.BoundedSemaphore(MAX_CONCURRENT_PER_MODEL),
            )
        waited = 0.0
        json_retried = False
        with sem:
            while True:
                try:
                    result = super()._generate(messages, stop, run_manager, **kwargs)
                    break
                except openai.RateLimitError as exc:
                    wait = retry_after_seconds(exc)
                    if wait is None:
                        wait = 5.0 * (1 + waited / 10)
                    daily = bool(_DAILY_NAMES.search(str(exc))) or wait > DAILY_WAIT_SECONDS
                    if daily or waited + wait > MAX_WAIT_SECONDS:
                        reset = datetime.now(UTC) + timedelta(seconds=wait)
                        kind = "daily" if daily else "per-minute, still limited after waiting"
                        raise LLMUnavailable(
                            f"Groq {kind} rate limit for {self.model_name}. Retry after "
                            f"{wait:.0f}s (about {reset:%Y-%m-%d %H:%M} UTC). {str(exc)[:200]}"
                        ) from exc
                    wait += 0.5
                    log.warning("429 from %s, waiting %.1fs", self.model_name, wait)
                    time.sleep(wait)
                    waited += wait
                except openai.LengthFinishReasonError as exc:
                    raise LLMError(
                        f"{self.model_name} output was cut off at max_completion_tokens="
                        f"{self.max_tokens}"
                    ) from exc
                except openai.APIStatusError as exc:
                    if exc.status_code == 400 and _BAD_JSON.search(str(exc)) and not json_retried:
                        log.warning("%s produced invalid JSON, asking once more", self.model_name)
                        json_retried = True
                        continue
                    if exc.status_code == 413:
                        sizes = _TOO_LARGE.search(str(exc))
                        if sizes and "max_tokens" not in kwargs:
                            excess = int(sizes[2]) - int(sizes[1])
                            room = (self.max_tokens or 0) - excess - 50
                            if room >= MIN_COMPLETION_TOKENS:
                                log.warning("Request too large, completion limit now %d", room)
                                kwargs["max_tokens"] = room
                                continue
                        raise LLMError(
                            f"Request too large for {self.model_name}: prompt plus "
                            f"max_completion_tokens ({self.max_tokens}) exceeds the per-request "
                            f"token limit (8K tokens per minute on the free tier). Shorten the "
                            f"prompt or lower MAX_COMPLETION_TOKENS. {str(exc)[:200]}"
                        ) from exc
                    raise
        info = result.generations[0].generation_info or {}
        if info.get("finish_reason") == "length":
            raise LLMError(
                f"{self.model_name} output was cut off at max_completion_tokens={self.max_tokens}"
            )
        return result


def make_openai_chat(settings: Settings, model: str) -> GroqSafeChat:
    if not settings.openai_api_key:
        raise LLMUnavailable(
            "OPENAI_API_KEY is not set. Add it to .env to use the openai_compat backend."
        )
    return GroqSafeChat(
        model=model,
        base_url=settings.openai_base_url,
        api_key=SecretStr(settings.openai_api_key),
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
        max_tokens=MAX_COMPLETION_TOKENS,
        extra_body=reasoning_params(model) or None,
    )


def openai_chat_factory(settings: Settings) -> ChatFactory:
    """One chat client per model. Each call binds that request's strict JSON schema."""
    chats: dict[str, GroqSafeChat] = {}
    lock = threading.Lock()

    def make(model: str, schema: dict[str, Any]) -> Runnable:
        with lock:
            if model not in chats:
                chats[model] = make_openai_chat(settings, model)
            chat = chats[model]
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "response", "strict": True, "schema": strictify(schema)},
        }
        return chat.bind(response_format=response_format)

    return make
