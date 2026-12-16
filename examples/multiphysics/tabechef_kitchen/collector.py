# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Delegate full kitchen tasks and their verification to an installed TabeChef runtime."""

import argparse
import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

# The registry at the pinned revision, available even before downloading the source.
TASKS = ("banana_mpm_franka", "scoop_soup", "open_box", "pour_tea", "gentle_grasp", "clean_bowl")


def _native_environment(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    # Do not leak the samples venv into the separate TabeChef runtime.
    active = [env.get(key) for key in ("VIRTUAL_ENV", "CONDA_PREFIX", "UV_PROJECT_ENVIRONMENT")]
    if sys.prefix != sys.base_prefix:
        active.append(sys.prefix)
    active_bins = {Path(prefix) / "bin" for prefix in active if prefix}
    native_bin = root / ".venv/bin"
    path = [p for p in os.get_exec_path(env) if Path(p) not in active_bins]
    env["PATH"] = os.pathsep.join([str(native_bin), *path])
    for key in ("UV_PROJECT_ENVIRONMENT", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH"):
        env.pop(key, None)
    env["PYTHONNOUSERSITE"] = "1"
    if env.get("NEWTONBENCH_STATE"):
        env["NEWTONBENCH_STATE"] = str(Path(env["NEWTONBENCH_STATE"]).resolve())
    return env


def collect(
    tasks: str | Sequence[str],
    *,
    original_assets: Path | None = None,
    seed: int | None = None,
    soup_mode: str = "stages",
    output: Path | None = None,
    device: str = "cuda:0",
) -> int:
    """Run one native invocation and return its exit status; leave even failed attempts intact."""
    tasks = [tasks] if isinstance(tasks, str) else list(tasks)
    if tasks != ["all"] and (not tasks or len(set(tasks)) != len(tasks) or not set(tasks).issubset(TASKS)):
        raise ValueError("Choose distinct tasks from --list, or 'all' alone.")
    if seed is not None and (seed < 0 or (seed != 0 and {"all", "scoop_soup", "pour_tea"}.intersection(tasks))):
        raise ValueError("Use a nonnegative seed; scoop_soup and pour_tea require seed 0.")
    if soup_mode not in ("stages", "replay"):
        raise ValueError("Choose soup mode 'stages' or 'replay'.")
    if output is not None:
        output = Path(output).expanduser()
        if os.path.lexists(output):
            raise FileExistsError(f"Output already exists: {output}. Choose a new run directory.")
        # Resolve in the caller's directory, not the native checkout. Native collect
        # will create it exclusively, including if another run races this check.
        output = output.resolve()

    from .assets import prepare_source

    root = prepare_source(original_assets).resolve()
    python = root / ".venv/bin/python"
    if not python.is_file() or not os.access(python, os.X_OK):
        raise RuntimeError(
            f"Missing native TabeChef interpreter at {python}. Run bash {shlex.quote(str(root / 'install.sh'))}"
        )
    cmd = [str(python), "-I", str(root / "collect"), *tasks, "--device", device, "--soup-mode", soup_mode]
    if seed is not None:  # Omission leaves native defaults intact, including both gentle_grasp yaw samples.
        cmd.extend(["--seed", str(seed)])
    if output is not None:
        cmd.extend(["--output", str(output)])
    status = subprocess.run(cmd, cwd=root, env=_native_environment(root), check=False).returncode
    return status if status >= 0 else 128 - status


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run full, verified episodes with the authors' native TabeChef collect."
    )
    parser.add_argument("tasks", metavar="TASK", nargs="*", help="Distinct task names from --list, or 'all'.")
    parser.add_argument("--list", action="store_true", help="List tasks without downloading or running TabeChef.")
    parser.add_argument("--original-assets", type=Path, help="Existing checkout of the pinned TabeChef revision.")
    parser.add_argument("--seed", type=int, help="Default: 0 and 4 for gentle_grasp, 0 otherwise. Soup/tea require 0.")
    parser.add_argument(
        "--soup-mode",
        choices=("stages", "replay"),
        default="stages",
        help="Recompute the soup stages (default), or sample the bundled timeline with fresh tactile observations.",
    )
    parser.add_argument(
        "--output", type=Path, help="New run directory; by default collect creates one in TabeChef/runs/."
    )
    parser.add_argument("--device", default="cuda:0", help="Native simulation device (default: cuda:0).")
    args = parser.parse_args(argv)
    if args.list:
        print(*TASKS, sep="\n")
        return 0
    try:
        return collect(
            args.tasks,
            original_assets=args.original_assets,
            seed=args.seed,
            soup_mode=args.soup_mode,
            output=args.output,
            device=args.device,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
