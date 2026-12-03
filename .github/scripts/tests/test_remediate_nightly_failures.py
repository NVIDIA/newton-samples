# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import datetime
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "remediate_nightly_failures", Path(__file__).resolve().parents[1] / "remediate_nightly_failures.py"
)
remediate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remediate)

SAMPLE = "examples/rigid_body/pendulum"


def pinged(*days):
    return "\n".join(remediate.PING_MARKER.format(days=day) for day in days)


class DueActionTests(unittest.TestCase):
    def test_schedule(self):
        self.assertIsNone(remediate.due_action(6.9, "", set()))
        self.assertEqual(remediate.due_action(7, "", set()), ("ping", 7))
        self.assertIsNone(remediate.due_action(8, pinged(7), set()))
        self.assertEqual(remediate.due_action(14.5, pinged(7), set()), ("ping", 14))
        self.assertEqual(remediate.due_action(21, pinged(7, 14), set()), ("ping", 21))
        self.assertIsNone(remediate.due_action(27, pinged(7, 14, 21), set()))
        self.assertEqual(remediate.due_action(28, pinged(7, 14, 21), set()), ("remove", 28))

    def test_late_run_sends_only_latest_ping(self):
        self.assertEqual(remediate.due_action(15, "", set()), ("ping", 14))
        self.assertIsNone(remediate.due_action(16, pinged(14), set()))

    def test_extension_and_completed_removal_stop_actions(self):
        self.assertIsNone(remediate.due_action(30, "", {remediate.EXTENSION_LABEL}))
        self.assertIsNone(remediate.due_action(30, remediate.REMOVAL_MARKER, set()))

    def test_ping_names_owners_and_removal_date(self):
        created = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
        body = remediate.ping_body(7, ["alice", "bob"], created)
        self.assertIn("@alice @bob", body)
        self.assertIn("2026-01-29", body)
        self.assertIn(remediate.PING_MARKER.format(days=7), body)


class RemovalEditTests(unittest.TestCase):
    def test_remove_card_blanks_cells_and_drops_lines(self):
        readme = (
            "<tr>\n"
            f'  <td align="center" width="33%">\n    <a href="{SAMPLE}/README.md">\n'
            f'      <img src="{SAMPLE}/images/preview.jpg">\n    </a>\n  </td>\n'
            '  <td align="center" width="33%"><a href="examples/other/x/README.md">X</a></td>\n'
            "</tr>\n"
            f"- [Pendulum]({SAMPLE}/README.md)\n"
            "Keep this line.\n"
        )
        updated = remediate.remove_card(readme, SAMPLE)
        self.assertNotIn(SAMPLE, updated)
        self.assertIn('<td width="33%"></td>', updated)
        self.assertIn("examples/other/x/README.md", updated)
        self.assertIn("Keep this line.", updated)

    def test_remove_owner_keeps_other_rules(self):
        codeowners = f"/.github/ @infra\n/{SAMPLE}/ @alice # owner\n/{SAMPLE}/other/ @bob\n# /{SAMPLE}/ @c\n"
        updated = remediate.remove_owner(codeowners, SAMPLE)
        self.assertEqual(updated, f"/.github/ @infra\n/{SAMPLE}/other/ @bob\n# /{SAMPLE}/ @c\n")


if __name__ == "__main__":
    unittest.main()
