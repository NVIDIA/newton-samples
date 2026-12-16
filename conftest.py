# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict

import pytest
import warp as wp


def pytest_addoption(parser):
    parser.addoption(
        "--require-cuda",
        action="store_true",
        help="Fail at startup if CUDA is unavailable instead of skipping GPU tests.",
    )
    parser.addoption(
        "--sample-time-budget",
        type=float,
        metavar="SECONDS",
        help=(
            "Warn when a sample's tests (setup, call, and teardown) take longer than this in total; "
            "fail the session above twice this budget."
        ),
    )


def _sample(nodeid: str) -> str | None:
    parts = nodeid.split("::", 1)[0].split("/")
    return "/".join(parts[:3]) if len(parts) > 3 and parts[0] == "examples" else None


# Slow runs, such as a cold kernel cache, warn first; only a large overrun fails.
FAILURE_FACTOR = 2


class SampleTimeBudget:
    """Sum test durations per sample folder; warn over the budget and fail over twice the budget."""

    def __init__(self, budget: float):
        self.budget = budget
        self.durations: dict[str, float] = defaultdict(float)

    def over_budget(self) -> dict[str, float]:
        return {sample: total for sample, total in self.durations.items() if total > self.budget}

    def failing(self) -> dict[str, float]:
        return {sample: total for sample, total in self.durations.items() if total > self.budget * FAILURE_FACTOR}

    def pytest_runtest_logreport(self, report):
        sample = _sample(report.nodeid)
        if sample:
            self.durations[sample] += report.duration

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionfinish(self, session):
        if self.failing() and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        limit = self.budget * FAILURE_FACTOR
        terminalreporter.section(f"sample test time (budget {self.budget:g} s per sample, fails over {limit:g} s)")
        for sample, total in sorted(self.durations.items(), key=lambda item: -item[1]):
            status = "FAIL" if total > limit else "OVER BUDGET" if total > self.budget else "ok"
            terminalreporter.write_line(f"{total:8.1f} s  {status:11}  {sample}")
        failing = self.failing()
        for sample, total in sorted(self.over_budget().items()):
            if sample in failing:
                terminalreporter.write_line(
                    f"ERROR: {sample} tests took {total:.1f} s, over twice the {self.budget:g} s budget; "
                    "shorten its tests (see CONTRIBUTING.md).",
                    red=True,
                )
            else:
                terminalreporter.write_line(
                    f"::warning::{sample} tests took {total:.1f} s, over the {self.budget:g} s budget; "
                    "shorten its tests (see CONTRIBUTING.md).",
                    yellow=True,
                )


def pytest_configure(config):
    budget = config.getoption("--sample-time-budget")
    if budget:
        config.pluginmanager.register(SampleTimeBudget(budget), "sample-time-budget")


def pytest_sessionstart(session):
    if session.config.getoption("--require-cuda") and not wp.is_cuda_available():
        raise pytest.UsageError("--require-cuda needs an NVIDIA GPU and a working CUDA driver")


@pytest.fixture
def cuda_device():
    if not wp.is_cuda_available():
        pytest.skip("Simulation regression requires CUDA")
    with wp.ScopedDevice("cuda:0"):
        yield
