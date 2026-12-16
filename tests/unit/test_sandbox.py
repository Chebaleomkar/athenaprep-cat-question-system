"""Sandbox tests run real subprocesses. No LLM is involved."""

from __future__ import annotations

import json

import pytest

from src.validator.sandbox import check_code, run_program


def test_real_run_with_sympy_and_unicode():
    code = (
        "import json\n"
        "from sympy import Rational\n"
        "x = Rational(15, 100) * 240\n"
        "print('₹', x)\n"
        "print(json.dumps({'solution_count': 1, 'valid_options': ['B']}))\n"
    )
    result = run_program(code, 30)
    assert result.ok, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "₹ 36"
    assert json.loads(lines[-1]) == {"solution_count": 1, "valid_options": ["B"]}


def test_constraint_library_is_available():
    code = (
        "from constraint import Problem\n"
        "p = Problem()\n"
        "p.addVariables('ab', range(1, 5))\n"
        "p.addConstraint(lambda a, b: a + b == 7, 'ab')\n"
        "print(len(p.getSolutions()))\n"
    )
    result = run_program(code, 30)
    assert result.ok, result.stderr
    assert result.stdout.strip() == "2"


def test_infinite_loop_is_killed():
    result = run_program("while True:\n    pass\n", 2)
    assert result.status == "timeout"
    assert 1.5 <= result.duration_seconds < 10


def test_runaway_output_is_capped_and_killed():
    result = run_program("while True:\n    print('x' * 1000)\n", 20)
    assert result.status == "output_too_large"
    assert result.duration_seconds < 15


def test_crash_reports_stderr():
    result = run_program("print(1 / 0)\n", 10)
    assert result.status == "error"
    assert "ZeroDivisionError" in result.stderr


@pytest.mark.parametrize(
    "code",
    [
        "import os\n",
        "import subprocess\n",
        "from os import path\n",
        "import os.path\n",
        "from . import sibling\n",
        "open('x.txt', 'w')\n",
        "exec('1')\n",
        "eval('1')\n",
        "compile('1', 'f', 'eval')\n",
        "__import__('os')\n",
        "x = ().__class__.__bases__\n",
        "getattr(int, 'real')\n",
    ],
)
def test_forbidden_code_is_rejected_without_running(code):
    assert check_code(code) is not None
    result = run_program(code, 10)
    assert result.status == "rejected"
    assert result.duration_seconds == 0


def test_forbidden_import_never_executes():
    code = "import os\nprint('ran')\n"
    result = run_program(code, 10)
    assert result.status == "rejected"
    assert "ran" not in result.stdout
    assert "'os'" in result.stderr


def test_syntax_error_is_rejected():
    assert run_program("def (:\n", 10).status == "rejected"


def test_allowed_imports_and_main_guard_pass_the_check():
    code = (
        "import math, itertools, fractions, collections, functools, json, statistics\n"
        "from sympy import symbols, solve\n"
        "from constraint import Problem\n"
        "if __name__ == '__main__':\n"
        "    print(math.sqrt(4))\n"
    )
    assert check_code(code) is None
