"""LangChain chat model that runs the `claude` CLI (`claude -p`) as a subprocess.

Isolation: tools, settings sources, MCP servers and session files are all switched off,
and the process starts in an empty temporary directory, so no project file can reach
the model. The prompt goes in on stdin as UTF-8, the reply comes back as UTF-8 JSON.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.llm.client import LLMError, LLMUnavailable

log = logging.getLogger(__name__)

# Windows allows 32,767 characters for a whole command line. A longer system prompt moves to stdin.
MAX_ARG_CHARS = 20_000
RATE_LIMIT_BACKOFF_SECONDS = (5.0, 20.0)
_FALLBACK_SYSTEM = "Follow the instructions in the user message exactly."
_AUTH_HINT = re.compile(
    r"not logged in|please run /login|invalid api key|authentication|unauthori[sz]ed|\b401\b|"
    r"credit balance|oauth token",
    re.IGNORECASE,
)
_RATE_HINT = re.compile(
    r"rate.?limit|usage limit|limit reached|too many requests|\b429\b|overloaded|\b529\b",
    re.IGNORECASE,
)


def _base_command() -> list[str]:
    exe = shutil.which("claude")
    if exe is None:
        raise LLMUnavailable(
            "The `claude` executable is not on PATH. Install Claude Code and log in."
        )
    if exe.lower().endswith((".cmd", ".bat")):
        raise LLMUnavailable(
            f"`claude` resolves to {exe}, a batch shim. Arguments would pass through cmd.exe "
            "and be mangled. Put the claude.exe binary on PATH."
        )
    return [exe]


def _parse_stdout(stdout: str) -> dict[str, Any]:
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise LLMError(f"claude printed non-JSON output: {stdout[:300]!r}") from exc
    if isinstance(data, list):  # older CLI versions print the whole event list
        data = next((e for e in reversed(data) if e.get("type") == "result"), {})
    if not isinstance(data, dict):
        raise LLMError(f"unexpected claude output: {stdout[:300]!r}")
    return data


def _classify_failure(detail: str) -> LLMError | LLMUnavailable | None:
    if _AUTH_HINT.search(detail):
        return LLMUnavailable(
            f"claude is not usable (login or authentication problem): {detail[:300]}"
        )
    return None


def run_claude(
    model: str, system: str, user: str, schema: dict[str, Any] | None, timeout_seconds: int
) -> dict[str, Any]:
    """One CLI call. Returns the result JSON. Rate limits are retried after a short backoff."""
    schema_arg = json.dumps(schema, separators=(",", ":"), ensure_ascii=False) if schema else None
    if len(system) + len(schema_arg or "") > MAX_ARG_CHARS:
        user = f"{system}\n\n---\n\n{user}"
        system = ""
    cmd = [
        *_base_command(), "-p", "--model", model,
        "--tools", "", "--setting-sources", "", "--strict-mcp-config",
        "--no-session-persistence", "--system-prompt", system or _FALLBACK_SYSTEM,
        "--output-format", "json",
    ]  # fmt: skip
    if schema_arg:
        cmd += ["--json-schema", schema_arg]

    for delay in (*RATE_LIMIT_BACKOFF_SECONDS, None):
        with tempfile.TemporaryDirectory(prefix="claude_cli_", ignore_cleanup_errors=True) as cwd:
            try:
                proc = subprocess.run(
                    cmd, input=user.encode("utf-8"), capture_output=True, cwd=cwd,
                    timeout=timeout_seconds, check=False,
                )  # fmt: skip
            except subprocess.TimeoutExpired as exc:
                raise LLMError(f"claude timed out after {timeout_seconds}s") from exc
            except OSError as exc:
                raise LLMUnavailable(f"could not start claude: {exc}") from exc
        stdout = proc.stdout.decode("utf-8", errors="replace").strip()
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        data: dict[str, Any] = {}
        if stdout:
            try:
                data = _parse_stdout(stdout)
            except LLMError:
                if proc.returncode == 0:
                    raise
        failed = proc.returncode != 0 or data.get("is_error") or not data
        if not failed:
            return data
        detail = f"{data.get('result') or ''} {stderr}".strip() or f"exit code {proc.returncode}"
        if (problem := _classify_failure(detail)) is not None:
            raise problem
        if _RATE_HINT.search(detail):
            if delay is None:
                raise LLMUnavailable(f"claude rate or usage limit persists: {detail[:300]}")
            log.warning("claude rate limited, retrying in %.0fs", delay)
            time.sleep(delay)
            continue
        raise LLMError(f"claude failed (exit {proc.returncode}): {detail[:500]}")
    raise AssertionError("unreachable")


class ClaudeCLIChat(BaseChatModel):
    model: str
    json_schema: dict[str, Any] | None = None
    timeout_seconds: int = 300

    @property
    def _llm_type(self) -> str:
        return "claude-cli"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system = "\n\n".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        user = "\n\n".join(str(m.content) for m in messages if not isinstance(m, SystemMessage))
        start = time.monotonic()
        data = run_claude(self.model, system, user, self.json_schema, self.timeout_seconds)
        if self.json_schema and data.get("structured_output") is not None:
            text = json.dumps(data["structured_output"], ensure_ascii=False)
        else:
            text = str(data.get("result") or "")
        usage = data.get("modelUsage") or {}
        resolved = max(usage, key=lambda k: usage[k].get("costUSD", 0.0), default=self.model)
        message = AIMessage(
            content=text,
            response_metadata={
                "cost_usd": data.get("total_cost_usd"),
                "resolved_model": resolved,
                "duration_seconds": round(time.monotonic() - start, 3),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])
