# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open a kitchen box with Franka's gripper; optionally run the original benchmark."""

import os
import sys

import examples

from .arm_motion import FPS, FRAMES
from .assets import handoff_source
from .franka import FrankaOpenBox
from .native import Native


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        if args.handoff_only or args.original_assets is not None:
            source = args.original_assets
            if source is None and os.environ.get("TABECHEF_SOURCE"):
                source = handoff_source(os.environ["TABECHEF_SOURCE"])
            self.sim = Native(viewer, source, args.device)
        else:
            self.sim = FrankaOpenBox(viewer, args.device)

    def step(self):
        self.sim.step()

    def render(self):
        self.sim.render()

    @staticmethod
    def create_parser():
        parser = examples.create_parser()
        parser.description = "Use Franka's fingers to probe, regrasp and open a passive kitchen-box lid."
        parser.epilog = "Use 'collect --help' to run full tasks in a separate TabeChef installation."
        parser.set_defaults(num_frames=FRAMES)
        parser.add_argument("--handoff-only", action="store_true", help="Run just the earlier Cartesian probe handoff")
        parser.add_argument(
            "--original-assets",
            type=handoff_source,
            help="Run the handoff substage with a local pinned TabeChef box and finger",
        )
        return parser

    def test_final(self):
        self.sim.test_final()


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"]:
        from . import collector

        raise SystemExit(collector.main(sys.argv[2:]))
    viewer, args = examples.init(Example.create_parser())
    if args.viewer in ("gl", "viser") and not args.test and args.render_fps is None:
        args.render_fps = FPS
    examples.run(Example(viewer, args), args)
