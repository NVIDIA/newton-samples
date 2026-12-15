# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

# conftest.py imports pytest and warp, which the compliance job does not install.
_stubs = {
    "pytest": types.SimpleNamespace(
        hookimpl=lambda **_: lambda f: f, fixture=lambda f: f, ExitCode=types.SimpleNamespace(OK=0)
    ),
    "warp": types.ModuleType("warp"),
}
spec = importlib.util.spec_from_file_location("sample_conftest", Path(__file__).resolve().parents[3] / "conftest.py")
conftest = importlib.util.module_from_spec(spec)
with mock.patch.dict(sys.modules, _stubs):
    spec.loader.exec_module(conftest)


class SampleTimeBudgetTests(unittest.TestCase):
    def budget(self, **durations):
        budget = conftest.SampleTimeBudget(180)
        budget.durations.update(durations)
        return budget

    def test_within_budget_neither_warns_nor_fails(self):
        budget = self.budget(a=180)
        self.assertEqual((budget.over_budget(), budget.failing()), ({}, {}))

    def test_overrun_warns_without_failing(self):
        budget = self.budget(a=198.6)
        self.assertEqual(budget.over_budget(), {"a": 198.6})
        self.assertEqual(budget.failing(), {})

    def test_twice_the_budget_still_passes_but_more_fails(self):
        self.assertEqual(self.budget(a=360).failing(), {})
        self.assertEqual(self.budget(a=360.1).failing(), {"a": 360.1})


if __name__ == "__main__":
    unittest.main()
