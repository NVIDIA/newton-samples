# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Squeeze a fixed YCB scan with the original Revo3 deformable fingertips."""

from pathlib import Path

import numpy as np
import warp as wp

import examples

from .assets import OBJECTS, prepare_source, source_directory
from .dynamics import DT, FINGERS, NUM_FRAMES, Grasp
from .visuals import Visuals


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        device = wp.get_device(args.device) if args.device else wp.get_preferred_device()
        if not device.is_cuda:
            raise ValueError("The authors' FEM/IPC solver needs an NVIDIA GPU. Select --device cuda:0.")
        prepare_source(args.original_assets)
        self.grasp = Grasp(args.object, str(device))
        self.visuals = Visuals(viewer, self.grasp.session, device, proxy_hand=args.proxy_hand)

    @staticmethod
    def create_parser():
        parser = examples.create_parser()
        parser.set_defaults(num_frames=NUM_FRAMES)
        parser.add_argument("--object", choices=OBJECTS, default="013_apple", help="YCB scan and matching grasp plan")
        parser.add_argument("--mp4", "--save-video", type=Path, metavar="FILE.mp4", help="Record the GL view to an MP4")
        parser.add_argument(
            "--proxy-hand", action="store_true", help="Draw joints and pad centers instead of hand meshes"
        )
        parser.add_argument(
            "--original-assets", type=source_directory, help="Local pinned source directory (default: download once)"
        )
        return parser

    def step(self):
        self.grasp.step()

    def render(self):
        self.viewer.begin_frame(self.grasp.frame * DT)
        self.visuals.render()
        self.viewer.end_frame()

    def gui(self, ui):
        ui.text(f"{self.grasp.session.object_id} | {self.grasp.phase} | {self.grasp.frame}/{NUM_FRAMES}")
        for finger, force in zip(FINGERS, self.grasp.session.last["forces_N"], strict=True):
            ui.text(f"{finger}: {force:.2f} N")

    def test_final(self):
        self.grasp.validate()
        peaks = np.max(self.grasp.force_history, axis=0)
        print(f"{self.grasp.session.object_id} peak pad forces (N):", dict(zip(FINGERS, peaks.round(2).tolist())))


if __name__ == "__main__":
    parser = Example.create_parser()
    args = parser.parse_args()
    if args.mp4 is not None:
        from .video import record_mp4

        record_mp4(Example, parser, args)
    else:
        viewer, args = examples.init(parser)
        examples.run(Example(viewer, args), args)
