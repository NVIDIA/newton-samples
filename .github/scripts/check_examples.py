# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate sample compliance: layout, CODEOWNERS, headers, READMEs, images, and links.

Uses only the standard library so it runs on any CI runner without installing
the project.
"""

from __future__ import annotations

import datetime
import posixpath
import re
import struct
import subprocess
import sys
from pathlib import Path, PurePosixPath

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
ASPECT_RATIO = (4, 3)
HEADER_LINES = 15
NVIDIA_COPYRIGHT = re.compile(
    r"SPDX-FileCopyrightText: Copyright \(c\) \d{4}(?:-\d{4})? NVIDIA CORPORATION & AFFILIATES\. All rights reserved\."
)
ANY_COPYRIGHT = re.compile(r"SPDX-FileCopyrightText: Copyright \(c\) \d{4}(?:-\d{4})? \S")
LICENSE_ID = "SPDX-License-Identifier: Apache-2.0"
# Python code must carry the NVIDIA copyright; adapted upstream files keep their
# upstream line in addition. Configuration and scripts need any SPDX copyright.
NVIDIA_HEADER_SUFFIXES = {".py"}
SPDX_HEADER_SUFFIXES = {".yml", ".yaml", ".sh", ".ps1"}
EXTERNAL_LINK = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|//)", re.IGNORECASE)
MARKDOWN_LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+[\"'][^)]*[\"'])?\s*\)")
HTML_LINK = re.compile(r"""\b(?:href|src)\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
CODE_FENCE = re.compile(r"^\s*(```|~~~)")


def validate_examples(files: list[str], codeowners: str) -> list[str]:
    errors = []
    samples: set[str] = set()
    entry_points: set[str] = set()
    shared = {"examples/__init__.py", "examples/__main__.py"}
    for name in sorted(files):
        path = PurePosixPath(name)
        parts = path.parts
        if not parts or parts[0] != "examples" or name in shared:
            continue
        if len(parts) == 3 and path.name == "__init__.py":
            continue
        if len(parts) < 4:
            errors.append(
                f"{name}: misplaced file; put each sample and its supporting files in "
                "examples/<topic>/<example_folder>/ (see CONTRIBUTING.md)."
            )
            continue
        sample = "/".join(parts[:3])
        samples.add(sample)
        if path.match("example_*.py"):
            if len(parts) != 4:
                errors.append(
                    f"{name}: example entry points must be directly inside "
                    "examples/<topic>/<example_folder>/; remove extra directory levels."
                )
            else:
                entry_points.add(sample)

    # Exact keys intentionally exclude wildcard and topic-wide rules. Retain
    # the last occurrence, so an ownerless duplicate cannot count as owned.
    rules = {}
    for line in codeowners.splitlines():
        fields = line.split("#", 1)[0].split()
        if fields:
            rules[fields[0]] = fields[1:]

    for sample in sorted(samples):
        if sample not in entry_points:
            errors.append(
                f"{sample}/: missing a direct example_*.py entry point; expected "
                "examples/<topic>/<example_folder>/example_<name>.py."
            )
        pattern = f"/{sample}/"
        if not any(owner.startswith("@") and len(owner) > 1 for owner in rules.get(pattern, [])):
            errors.append(
                f"{sample}/: missing an explicit owned folder rule in .github/CODEOWNERS. "
                f"Add '{pattern} @your-handle'; wildcard and topic-wide rules do not count."
            )
    return errors


def sample_folders(files: list[str]) -> list[str]:
    """Sample folders are the parents of direct example_*.py entry points."""
    folders = set()
    for name in files:
        parts = PurePosixPath(name).parts
        if len(parts) == 4 and parts[0] == "examples" and PurePosixPath(name).match("example_*.py"):
            folders.add("/".join(parts[:3]))
    return sorted(folders)


# --- Headers -----------------------------------------------------------------


def nvidia_header(year: int | str | None = None) -> str:
    """The expected header text; any year or year range (e.g. 2025-2026) passes the check."""
    year = year or datetime.datetime.now(datetime.UTC).year
    return (
        f"SPDX-FileCopyrightText: Copyright (c) {year} NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
        f"{LICENSE_ID}\n"
    )


def validate_headers(root: Path, files: list[str]) -> list[str]:
    errors = []
    for name in sorted(files):
        suffix = PurePosixPath(name).suffix.lower()
        if suffix not in NVIDIA_HEADER_SUFFIXES | SPDX_HEADER_SUFFIXES:
            continue
        try:
            with open(root / name, encoding="utf-8") as stream:
                head = "".join(line for _, line in zip(range(HEADER_LINES), stream))
        except (OSError, UnicodeDecodeError) as error:
            errors.append(f"{name}: cannot read the license header ({error}).")
            continue
        if LICENSE_ID not in head:
            errors.append(f"{name}: missing '{LICENSE_ID}' in the first {HEADER_LINES} lines.")
        if suffix in NVIDIA_HEADER_SUFFIXES and not NVIDIA_COPYRIGHT.search(head):
            errors.append(
                f"{name}: missing the NVIDIA copyright header; start the file with\n"
                + "\n".join(f"  # {line}" for line in nvidia_header().splitlines())
            )
        elif suffix in SPDX_HEADER_SUFFIXES and not ANY_COPYRIGHT.search(head):
            errors.append(f"{name}: missing an 'SPDX-FileCopyrightText: Copyright (c) <year> <holder>' header line.")
    return errors


# --- Images ------------------------------------------------------------------


def image_size(data: bytes) -> tuple[int, int] | None:
    """Return (width, height) for PNG, JPEG, GIF, or WebP data, or None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR":
        return struct.unpack(">II", data[16:24])
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return struct.unpack("<HH", data[6:10])
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        chunk = data[12:16]
        if chunk == b"VP8X":
            return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little")
        if chunk == b"VP8L":
            bits = int.from_bytes(data[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if chunk == b"VP8 ":
            width, height = struct.unpack("<HH", data[26:30])
            return width & 0x3FFF, height & 0x3FFF
        return None
    if data.startswith(b"\xff\xd8"):
        i = 2
        while i + 4 <= len(data):
            if data[i] != 0xFF:
                return None
            marker = data[i + 1]
            if marker == 0xFF:  # Fill byte.
                i += 1
                continue
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # Markers without a length.
                i += 2
                continue
            length = struct.unpack(">H", data[i + 2 : i + 4])[0]
            # SOF0-SOF15 except DHT (C4), JPG (C8), and DAC (CC) carry the frame size.
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                height, width = struct.unpack(">HH", data[i + 5 : i + 9])
                return width, height
            i += 2 + length
    return None


def validate_images(root: Path, files: list[str]) -> list[str]:
    errors = []
    width_ratio, height_ratio = ASPECT_RATIO
    for name in sorted(files):
        path = PurePosixPath(name)
        if path.parts[:1] != ("examples",) or "images" not in path.parts[:-1]:
            continue
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            errors.append(
                f"{name}: unsupported file in an images/ folder; use one of {', '.join(sorted(IMAGE_SUFFIXES))}."
            )
            continue
        size = image_size((root / name).read_bytes()[:65536])
        if size is None:
            errors.append(f"{name}: could not read the image dimensions; is the file a valid image?")
        elif size[0] * height_ratio != size[1] * width_ratio:
            errors.append(
                f"{name}: image is {size[0]}x{size[1]}; sample images must have a "
                f"{width_ratio}:{height_ratio} aspect ratio (for example 1280x960)."
            )
    return errors


# --- Markdown links ----------------------------------------------------------


def markdown_lines(text: str) -> list[str]:
    """Return the lines of a Markdown file with fenced code blocks blanked."""
    lines, fence = [], None
    for line in text.splitlines():
        match = CODE_FENCE.match(line)
        if fence:
            if match and match[1] == fence:
                fence = None
            lines.append("")
        elif match:
            fence = match[1]
            lines.append("")
        else:
            # Inline code spans are not links.
            lines.append(re.sub(r"`[^`]*`", "", line))
    return lines


def heading_anchors(text: str) -> set[str]:
    """GitHub-style anchors for the Markdown headings in a document."""
    anchors, seen = set(), {}
    for line in markdown_lines(text):
        match = re.match(r"^ {0,3}#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not match:
            continue
        title = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", match[1])
        slug = re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    for match in re.finditer(r"""\b(?:id|name)\s*=\s*["']([^"']+)["']""", text):
        anchors.add(match[1])
    return anchors


def markdown_links(text: str) -> list[str]:
    links = []
    for line in markdown_lines(text):
        links += MARKDOWN_LINK.findall(line)
        links += HTML_LINK.findall(line)
    return links


def resolve_link(source: str, link: str) -> tuple[str, str] | None:
    """Resolve a relative link to a (repo path, anchor) pair, or None for external links."""
    if EXTERNAL_LINK.match(link):
        return None
    target, _, anchor = link.partition("#")
    target = target.split("?", 1)[0]
    if not target:
        return source, anchor
    if target.startswith("/"):
        resolved = posixpath.normpath(target.lstrip("/"))
    else:
        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(source), target))
    return resolved, anchor


def validate_links(root: Path, files: list[str]) -> tuple[list[str], dict[str, set[str]]]:
    """Check every relative link in tracked Markdown files.

    Returns the errors and, per Markdown file, the set of repository paths it links to.
    """
    errors = []
    tracked = set(files)
    directories = {str(parent) for name in files for parent in PurePosixPath(name).parents}
    anchors: dict[str, set[str]] = {}
    targets: dict[str, set[str]] = {}
    for source in sorted(name for name in files if name.lower().endswith(".md")):
        text = (root / source).read_text(encoding="utf-8")
        targets[source] = set()
        for link in markdown_links(text):
            resolved = resolve_link(source, link)
            if resolved is None:
                continue
            path, anchor = resolved
            if path == ".." or path.startswith("../"):
                errors.append(f"{source}: link '{link}' points outside the repository.")
                continue
            if path not in tracked and path.rstrip("/") not in directories:
                errors.append(f"{source}: broken link '{link}'; '{path}' is not a file in the repository.")
                continue
            targets[source].add(path)
            if anchor and path.lower().endswith(".md"):
                if path not in anchors:
                    anchors[path] = heading_anchors((root / path).read_text(encoding="utf-8"))
                if anchor not in anchors[path]:
                    errors.append(f"{source}: link '{link}' points to a missing heading '#{anchor}' in {path}.")
    return errors, targets


# --- READMEs -----------------------------------------------------------------


def validate_readmes(files: list[str], targets: dict[str, set[str]]) -> list[str]:
    """Each sample needs tests, a README with an image, and a card in the root README."""
    errors = []
    tracked = set(files)
    root_targets = targets.get("README.md", set())
    linked = set().union(*targets.values()) if targets else set()
    for sample in sample_folders(files):
        readme = f"{sample}/README.md"
        images = sorted(
            name
            for name in files
            if name.startswith(f"{sample}/images/") and PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES
        )
        if not any(PurePosixPath(name).match(f"{sample}/tests/test_*.py") for name in tracked):
            errors.append(f"{sample}/: missing tests; add {sample}/tests/test_<sample>.py (see CONTRIBUTING.md).")
        if readme not in tracked:
            errors.append(f"{sample}/: missing README.md describing how to run and validate the sample.")
        elif not any(image in targets.get(readme, set()) for image in images):
            errors.append(f"{readme}: show a preview image from {sample}/images/.")
        if not images:
            errors.append(f"{sample}/: missing a preview image in {sample}/images/.")
        if readme not in root_targets:
            errors.append(f"README.md: add a card for {sample}/ that links to {readme} (see CONTRIBUTING.md).")
        if images and not any(image in root_targets for image in images):
            errors.append(f"README.md: the card for {sample}/ must show an image from {sample}/images/.")
        for image in images:
            if image not in linked:
                errors.append(f"{image}: image is not referenced by any README; remove it or link it.")
    return errors


# --- Entry point -------------------------------------------------------------


def validate_repository(root: Path, files: list[str], codeowners: str) -> list[str]:
    errors = validate_examples(files, codeowners)
    errors += validate_headers(root, files)
    errors += validate_images(root, files)
    link_errors, targets = validate_links(root, files)
    errors += link_errors
    errors += validate_readmes(files, targets)
    return errors


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    # Include untracked, non-ignored files for local use as well as CI's checkout.
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    files = [name for name in result.stdout.split("\0") if name and (root / name).is_file()]
    codeowners = root / ".github/CODEOWNERS"
    if not codeowners.is_file():
        print("ERROR: .github/CODEOWNERS is missing; add an explicit owner rule for every sample.", file=sys.stderr)
        return 1
    errors = validate_repository(root, files, codeowners.read_text(encoding="utf-8"))
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    if errors:
        print(f"\n{len(errors)} compliance error(s); see CONTRIBUTING.md.", file=sys.stderr)
        return 1
    print("All samples comply: layout, CODEOWNERS, headers, READMEs, images, and links.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
