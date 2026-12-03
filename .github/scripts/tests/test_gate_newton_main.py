# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "gate_newton_main", Path(__file__).resolve().parents[1] / "gate_newton_main.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

PULLEY = "examples/multiphysics/pulley"
CLOTH = "examples/soft_body/cloth"
FAILURES = {PULLEY: [("t1", "", None)], CLOTH: [("t2", "", None)]}


class GateTests(unittest.TestCase):
    def test_only_touched_samples_block(self):
        blocking = gate.blocking_keys([f"{PULLEY}/example_pulley.py", "README.md", ".github/workflows/x.yml"])
        self.assertEqual(blocking, {PULLEY})
        self.assertEqual(gate.evaluate(FAILURES, blocking), ([PULLEY], [CLOTH]))

    def test_unrelated_change_only_warns(self):
        blocking = gate.blocking_keys(["README.md", "CONTRIBUTING.md"])
        self.assertEqual(gate.evaluate(FAILURES, blocking), ([], [PULLEY, CLOTH]))

    def test_shared_changes_block_everything(self):
        for path in (
            "conftest.py",
            "uv.lock",
            "pyproject.toml",
            "examples/__init__.py",
            "examples/soft_body/__init__.py",
        ):
            with self.subTest(path=path):
                blocking = gate.blocking_keys([path])
                self.assertIsNone(blocking)
                self.assertEqual(gate.evaluate(FAILURES, blocking), ([PULLEY, CLOTH], []))

    def test_unattributed_failures_always_block(self):
        failures = {gate.reporter.INFRA_KEY: [("collection", "", None)]}
        self.assertEqual(gate.evaluate(failures, set()), ([gate.reporter.INFRA_KEY], []))


if __name__ == "__main__":
    unittest.main()
