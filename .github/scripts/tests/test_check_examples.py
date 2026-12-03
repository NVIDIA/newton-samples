# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "check_examples", Path(__file__).resolve().parents[1] / "check_examples.py"
)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

SAMPLE = "examples/rigid_body/pendulum"
ENTRY = f"{SAMPLE}/example_pendulum.py"
RULE = f"/{SAMPLE}/ @maintainer"


class ExampleValidationTests(unittest.TestCase):
    def test_valid_layout_with_support_files_and_shared_modules(self):
        files = [
            "examples/__init__.py",
            "examples/__main__.py",
            "examples/rigid_body/__init__.py",
            ENTRY,
            f"{SAMPLE}/README.md",
            f"{SAMPLE}/tests/test_pendulum.py",
            f"{SAMPLE}/images/preview.jpg",
        ]
        self.assertEqual(checker.validate_examples(files, RULE), [])

    def test_misplaced_files(self):
        for path in ("examples/example_pendulum.py", "examples/rigid_body/example_pendulum.py"):
            with self.subTest(path=path):
                errors = checker.validate_examples([path], RULE)
                self.assertTrue(any(path in error and "misplaced" in error for error in errors))

    def test_nested_example_is_rejected_even_with_valid_entry_point(self):
        errors = checker.validate_examples([ENTRY, f"{SAMPLE}/extra/example_other.py"], RULE)
        self.assertTrue(any("extra directory levels" in error for error in errors))

    def test_folder_without_entry_point(self):
        errors = checker.validate_examples([f"{SAMPLE}/README.md"], RULE)
        self.assertTrue(any("missing a direct example_*.py" in error for error in errors))

    def test_requires_exact_owned_folder_rule(self):
        for rule in (
            "",
            f"# {RULE}",
            "/examples/ @maintainer",
            "/examples/rigid_body/*/ @maintainer",
            f"{SAMPLE}/ @maintainer",
            f"/{SAMPLE} @maintainer",
            f"/{SAMPLE}/",
            f"{RULE}\n/{SAMPLE}/ # clear owners",
            f"/{SAMPLE}/example_pendulum.py @maintainer",
        ):
            with self.subTest(rule=rule):
                errors = checker.validate_examples([ENTRY], rule)
                self.assertTrue(any("missing an explicit owned folder rule" in error for error in errors))

    def test_every_sample_is_checked(self):
        other = "examples/soft_body/cloth"
        errors = checker.validate_examples([ENTRY, f"{other}/example_cloth.py"], RULE)
        self.assertEqual(len(errors), 1)
        self.assertIn(other, errors[0])

    def test_teams_multiple_owners_and_comments(self):
        rule = f"/{SAMPLE}/ @org/team @maintainer # sample owners"
        self.assertEqual(checker.validate_examples([ENTRY], rule), [])


def python_header(year=None):
    return "".join(f"# {line}\n" for line in checker.nvidia_header(year).splitlines())


HEADER = python_header()


def png(width, height):
    return (
        b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", width, height) + b"\x08\x02\0\0\0"
    )


def jpeg(width, height):
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0"
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, height, width, 1) + b"\x01\x11\0"
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


class RepositoryTestCase(unittest.TestCase):
    """Builds a minimal compliant repository that each test then breaks."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.files = {
            "README.md": (
                "# Samples\n\n## Examples\n\n"
                f'<a href="{SAMPLE}/README.md"><img src="{SAMPLE}/images/preview.jpg"></a>\n'
            ),
            "CONTRIBUTING.md": "See the [examples](README.md#examples).\n",
            "examples/__init__.py": HEADER,
            "examples/rigid_body/__init__.py": HEADER,
            f"{SAMPLE}/__init__.py": HEADER,
            ENTRY: HEADER,
            f"{SAMPLE}/tests/__init__.py": HEADER,
            f"{SAMPLE}/tests/test_pendulum.py": HEADER,
            f"{SAMPLE}/README.md": (
                "# Pendulum\n\n[Back](../../../README.md#examples) · [Source](example_pendulum.py)\n\n"
                "![Preview](images/preview.jpg)\n\n## Run\n\nSee [Run](#run).\n"
            ),
            f"{SAMPLE}/images/preview.jpg": jpeg(1280, 960),
            ".github/workflows/ci.yml": (
                "# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers\n"
                "# SPDX-License-Identifier: Apache-2.0\n"
            ),
        }

    def validate(self):
        for name, content in self.files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                path.write_bytes(content)
            else:
                path.write_text(content, encoding="utf-8")
        return checker.validate_repository(self.root, list(self.files), RULE)

    def assertError(self, fragment):
        errors = self.validate()
        self.assertTrue(any(fragment in error for error in errors), f"{fragment!r} not in {errors}")


class ComplianceTests(RepositoryTestCase):
    def test_compliant_repository(self):
        self.assertEqual(self.validate(), [])

    def test_python_files_need_nvidia_header(self):
        self.files[ENTRY] = "# SPDX-License-Identifier: Apache-2.0\nimport warp\n"
        self.assertError(f"{ENTRY}: missing the NVIDIA copyright header")

    def test_any_copyright_year_or_range_is_accepted(self):
        for year in ("2024", "2025-2026", "2031"):
            with self.subTest(year=year):
                self.files[ENTRY] = python_header(year)
                self.assertEqual(self.validate(), [])

    def test_missing_header_suggests_current_year(self):
        self.files[ENTRY] = "import warp\n"
        self.assertError(checker.nvidia_header().splitlines()[0])

    def test_python_files_need_license_identifier(self):
        self.files[f"{SAMPLE}/tests/test_pendulum.py"] = HEADER.splitlines()[0] + "\n"
        self.assertError("missing 'SPDX-License-Identifier: Apache-2.0'")

    def test_adapted_upstream_header_is_accepted(self):
        upstream = "# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers\n"
        self.files["examples/__init__.py"] = upstream + "# SPDX-License-Identifier: Apache-2.0\n#\n" + HEADER
        self.assertEqual(self.validate(), [])

    def test_workflows_need_spdx_header(self):
        self.files[".github/workflows/ci.yml"] = "name: CI\n"
        errors = self.validate()
        self.assertTrue(any("ci.yml: missing 'SPDX-License-Identifier" in error for error in errors))
        self.assertTrue(any("ci.yml: missing an 'SPDX-FileCopyrightText" in error for error in errors))

    def test_image_aspect_ratio(self):
        self.files[f"{SAMPLE}/images/preview.jpg"] = jpeg(1920, 1080)
        self.assertError("image is 1920x1080")

    def test_png_aspect_ratio(self):
        self.files[f"{SAMPLE}/images/extra.png"] = png(800, 600)
        self.files[f"{SAMPLE}/README.md"] += "![Extra](images/extra.png)\n"
        self.assertEqual(self.validate(), [])
        self.files[f"{SAMPLE}/images/extra.png"] = png(800, 800)
        self.assertError("image is 800x800")

    def test_unsupported_and_invalid_images(self):
        self.files[f"{SAMPLE}/images/clip.mp4"] = b"\0"
        self.files[f"{SAMPLE}/images/broken.png"] = b"not an image"
        errors = self.validate()
        self.assertTrue(any("clip.mp4: unsupported file" in error for error in errors))
        self.assertTrue(any("broken.png: could not read" in error for error in errors))

    def test_sample_needs_readme(self):
        del self.files[f"{SAMPLE}/README.md"]
        self.assertError(f"{SAMPLE}/: missing README.md")

    def test_sample_needs_tests(self):
        del self.files[f"{SAMPLE}/tests/test_pendulum.py"]
        self.assertError(f"{SAMPLE}/: missing tests")

    def test_sample_needs_preview_image(self):
        del self.files[f"{SAMPLE}/images/preview.jpg"]
        self.files["README.md"] = f"# Samples\n\n## Examples\n\n[Pendulum]({SAMPLE}/README.md)\n"
        self.files[f"{SAMPLE}/README.md"] = "# Pendulum\n"
        self.assertError(f"{SAMPLE}/: missing a preview image")

    def test_sample_readme_must_show_image(self):
        self.files[f"{SAMPLE}/README.md"] = "# Pendulum\n"
        self.assertError(f"{SAMPLE}/README.md: show a preview image")

    def test_root_readme_must_link_sample(self):
        self.files["README.md"] = "# Samples\n\n## Examples\n"
        errors = self.validate()
        self.assertTrue(any("add a card" in error for error in errors))
        self.assertTrue(any("must show an image" in error for error in errors))

    def test_unreferenced_image(self):
        self.files[f"{SAMPLE}/images/unused.png"] = png(640, 480)
        self.assertError("unused.png: image is not referenced")

    def test_broken_links(self):
        self.files[f"{SAMPLE}/README.md"] += (
            "[Gone](missing.md) [Bad anchor](../../../README.md#nope)\n[Up](../../../../x.md)\n"
        )
        errors = self.validate()
        self.assertTrue(any("broken link 'missing.md'" in error for error in errors))
        self.assertTrue(any("missing heading '#nope'" in error for error in errors))
        self.assertTrue(any("points outside the repository" in error for error in errors))

    def test_same_file_anchor_and_external_links(self):
        self.files[f"{SAMPLE}/README.md"] += "[Bad](#nowhere) [Web](https://example.com/x.md) [Mail](mailto:a@b.c)\n"
        errors = self.validate()
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("missing heading '#nowhere'", errors[0])

    def test_links_in_code_are_ignored(self):
        self.files[f"{SAMPLE}/README.md"] += "```\n[x](missing.md)\n```\n`[y](missing.md)`\n"
        self.assertEqual(self.validate(), [])


class ImageSizeTests(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(checker.image_size(png(1280, 960)), (1280, 960))
        self.assertEqual(checker.image_size(jpeg(1280, 960)), (1280, 960))
        self.assertEqual(checker.image_size(b"GIF89a" + struct.pack("<HH", 400, 300)), (400, 300))
        webp = b"RIFF\0\0\0\0WEBPVP8X" + b"\0" * 8 + (399).to_bytes(3, "little") + (299).to_bytes(3, "little")
        self.assertEqual(checker.image_size(webp), (400, 300))
        self.assertIsNone(checker.image_size(b"plain text"))

    def test_repository_preview(self):
        repo = Path(__file__).resolve().parents[3]
        preview = repo / "examples/multiphysics/franka_pulley_mechanical_advantage/images/preview.jpg"
        self.assertEqual(checker.image_size(preview.read_bytes()), (1280, 960))


if __name__ == "__main__":
    unittest.main()
