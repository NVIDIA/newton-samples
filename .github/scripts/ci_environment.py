# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CI environment helpers that behave the same in bash and PowerShell runner shells.

Run inside the project environment, for example:

    uv run --locked python .github/scripts/ci_environment.py freeze test-results/environment.txt
    uv run --locked python .github/scripts/ci_environment.py warp-cache-identity
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def freeze(path: Path) -> None:
    """Record installed packages, including Newton's Git revision when built from main."""
    uv = os.environ.get("UV", "uv")
    result = subprocess.run(
        [uv, "pip", "freeze", "--python", sys.executable], check=True, capture_output=True, text=True
    )
    # Drop local (editable or file://) entries: they are this checkout and would
    # publish the runner's directory layout in public artifacts.
    lines = [line for line in result.stdout.splitlines(keepends=True) if "file://" not in line]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    print("".join(lines), end="")


def warp_cache_identity() -> None:
    """Write the Python, Warp, and GPU architecture identity to the step outputs."""
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING
    device = wp.get_device("cuda:0")
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    identity = f"py{python}-warp{wp.__version__}-sm{device.arch}"
    print(f"identity={identity}")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"identity={identity}", file=output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser("freeze", help=freeze.__doc__)
    freeze_parser.add_argument("path", type=Path)
    commands.add_parser("warp-cache-identity", help=warp_cache_identity.__doc__)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.path)
    else:
        warp_cache_identity()
    return 0


if __name__ == "__main__":
    sys.exit(main())
