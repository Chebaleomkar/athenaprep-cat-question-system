"""Runs an LLM-written Python program in a separate process.

This stops accidents (an infinite loop, a stray file write, runaway output). It is NOT a
security boundary: the AST allowlist is a lint that a determined attacker can get around,
and the process still has the user's file permissions and no memory limit. Do not run
programs from anyone you do not trust.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import threading
import time
from typing import Literal

from src.schemas import Strict

ALLOWED_MODULES = frozenset(
    {
        "sympy", "constraint", "math", "itertools", "fractions", "collections", "functools",
        "json", "statistics", "decimal", "operator", "re", "typing", "bisect",
    }
)  # fmt: skip
FORBIDDEN_NAMES = frozenset(
    {
        "open", "exec", "eval", "compile", "__import__", "__builtins__", "input", "breakpoint",
        "globals", "locals", "vars", "getattr", "setattr", "delattr", "exit", "quit",
    }
)  # fmt: skip
MAX_OUTPUT_BYTES = 64 * 1024


class SandboxResult(Strict):
    status: Literal["ok", "error", "timeout", "rejected", "output_too_large"]
    stdout: str = ""
    stderr: str = ""
    duration_seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def check_code(code: str) -> str | None:
    """Return why the program is rejected, or None if it passes."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax error: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    return f"import of {alias.name!r} is not allowed"
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_MODULES:
                return f"import from {'.' * node.level}{node.module or ''!r} is not allowed"
        elif isinstance(node, ast.Name) and (
            node.id in FORBIDDEN_NAMES
            or (node.id.startswith("__") and node.id.endswith("__") and node.id != "__name__")
        ):
            return f"use of {node.id!r} is not allowed"
        elif (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("__")
            and node.attr.endswith("__")
        ):
            return f"access to attribute {node.attr!r} is not allowed"
    return None


def _drain(stream, sink: bytearray, over_limit: threading.Event, proc: subprocess.Popen) -> None:
    while chunk := stream.read(4096):
        sink.extend(chunk)
        if len(sink) > MAX_OUTPUT_BYTES:
            over_limit.set()
            proc.kill()
            return


def _minimal_env(tmp: str) -> dict[str, str]:
    env = {"TEMP": tmp, "TMP": tmp, "TMPDIR": tmp, "PYTHONHASHSEED": "0"}
    for name in ("SYSTEMROOT", "PATH"):  # Windows Python does not start without SYSTEMROOT
        if name in os.environ and (name != "PATH" or os.name != "nt"):
            env[name] = os.environ[name]
    return env


def run_program(code: str, timeout_seconds: int) -> SandboxResult:
    if (reason := check_code(code)) is not None:
        return SandboxResult(status="rejected", stderr=reason)
    with tempfile.TemporaryDirectory(prefix="sandbox_", ignore_cleanup_errors=True) as tmp:
        script = os.path.join(tmp, "program.py")
        with open(script, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(code)
        start = time.monotonic()
        proc = subprocess.Popen(
            [sys.executable, "-I", "-X", "utf8", script],
            cwd=tmp, env=_minimal_env(tmp), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )  # fmt: skip
        out, err = bytearray(), bytearray()
        over_limit = threading.Event()
        readers = [
            threading.Thread(target=_drain, args=(s, b, over_limit, proc), daemon=True)
            for s, b in ((proc.stdout, out), (proc.stderr, err))
        ]
        for t in readers:
            t.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            proc.wait()
        for t in readers:
            t.join(timeout=5)
        proc.stdout.close()
        proc.stderr.close()
        duration = round(time.monotonic() - start, 3)

    stdout = bytes(out).decode("utf-8", errors="replace")
    stderr = bytes(err).decode("utf-8", errors="replace")[-2000:]
    if timed_out:
        status = "timeout"
        stderr = f"killed after {timeout_seconds}s\n{stderr}".strip()
    elif over_limit.is_set():
        status = "output_too_large"
    elif proc.returncode != 0:
        status = "error"
    else:
        status = "ok"
    return SandboxResult(status=status, stdout=stdout, stderr=stderr, duration_seconds=duration)
