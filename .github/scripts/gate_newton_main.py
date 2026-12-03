# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decide whether a Newton-main test run should fail a PR or push.

A change in Newton main can break any sample. Blocking every PR on such a
failure would stall unrelated work, and the nightly run already opens an issue
for the sample's maintainers. This gate fails only for:

- failing tests in samples changed since ``--base``;
- any failing test when shared code (conftest, dependencies, runner) changed;
- failures that cannot be attributed to a sample, or missing results.

Other failures are reported as warnings.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Files that every sample's tests depend on.
SHARED = ("conftest.py", "pyproject.toml", "uv.lock", "examples/__init__.py", "examples/__main__.py")
SHARED_PATTERNS = ("examples/*/__init__.py",)


def _load_reporter():
    spec = importlib.util.spec_from_file_location(
        "report_nightly_failures", Path(__file__).with_name("report_nightly_failures.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reporter = _load_reporter()


def changed_files(base: str) -> list[str]:
    merge_base = subprocess.run(
        ["git", "merge-base", base, "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    result = subprocess.run(
        ["git", "diff", "--name-only", "-z", merge_base, "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return [name for name in result.stdout.split("\0") if name]


def is_shared(path: str) -> bool:
    return path in SHARED or any(fnmatch(path, pattern) for pattern in SHARED_PATTERNS)


def blocking_keys(changed: list[str]) -> set[str] | None:
    """Sample keys whose failures block, or None when every failure blocks."""
    if any(is_shared(path) for path in changed):
        return None
    return {reporter.sample_key(path) for path in changed if path.startswith("examples/") and path.count("/") >= 3}


def evaluate(failures: dict[str, list], blocking: set[str] | None) -> tuple[list[str], list[str]]:
    """Split failing sample keys into (blocking, warning-only)."""
    errors, warnings = [], []
    for key in sorted(failures):
        if blocking is None or key == reporter.INFRA_KEY or key in blocking:
            errors.append(key)
        else:
            warnings.append(key)
    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--junit", type=Path, required=True)
    parser.add_argument("--base", required=True, help="Git revision the change is compared against.")
    args = parser.parse_args()

    if not args.junit.is_file():
        print(f"::error::{args.junit} not found; the test run did not finish (setup failure or timeout).")
        return 1
    failures = reporter.failing_tests(args.junit, ROOT)
    changed = changed_files(args.base)
    blocking = blocking_keys(changed)
    errors, warnings = evaluate(failures, blocking)

    scope = "all samples (shared files changed)" if blocking is None else ", ".join(sorted(blocking)) or "no samples"
    lines = [f"### Newton main gate\n\nBlocking scope: {scope}\n"]
    for key in warnings:
        tests = ", ".join(f"`{test_id}`" for test_id, _, _ in failures[key])
        print(f"::warning::Newton main breaks {key}, which this change does not touch: {tests}")
        lines.append(f"- :warning: `{key}` fails against Newton main (not touched; tracked by the nightly run)")
    for key in errors:
        tests = ", ".join(f"`{test_id}`" for test_id, _, _ in failures[key])
        print(f"::error::Newton main breaks {key}: {tests}")
        lines.append(f"- :x: `{key}` fails against Newton main")
    if not failures:
        lines.append("All tests pass against Newton main.")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
