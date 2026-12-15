# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 DavidLXu and contributors
# SPDX-License-Identifier: Apache-2.0

"""Drive the Revo3 left hand through one continuous forward and reverse rope manipulation."""

from pathlib import Path

import newton.viewer
import numpy as np
import warp as wp

import examples

from .contact_geometry import capsule_gap
from .hand import Hand, default_urdf
from .motion import DATA, RecordedMotion, TimeScaledMotion
from .sim import Config, Simulation
from .video import mp4_path, record_video
from .visual_hand import LEFT_URDF, VisualHand, visual_checkout

MIN_PICKUP_LIFT_M = 0.023


def palm_crossings(points):
    """Count separated strand crossings in the palm's frontal projection (Y-Z)."""
    start = points[:, 1:].astype(float)
    direction = np.roll(start, -1, axis=0) - start
    i, j = np.triu_indices(len(start), k=3)
    keep = len(start) - (j - i) > 2
    i, j = i[keep], j[keep]

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    denominator = cross(direction[i], direction[j])
    keep = abs(denominator) > 1e-12
    i, j, denominator = i[keep], j[keep], denominator[keep]
    offset = start[j] - start[i]
    u = cross(offset, direction[j]) / denominator
    v = cross(offset, direction[i]) / denominator
    hits = []
    for point in (start[i] + u[:, None] * direction[i])[(u > 0) & (u < 1) & (v > 0) & (v < 1)]:
        if abs(point[0]) < 0.07 and 0.075 < point[1] < 0.175 and all(np.linalg.norm(point - h) > 0.004 for h in hits):
            hits.append(point)
    return len(hits)


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        urdf = args.visual_assets / LEFT_URDF if args.visual_assets is not None else args.urdf or default_urdf()
        hand = Hand(urdf)
        device = wp.get_device()
        self.visual_hand = VisualHand(urdf, device) if args.visual_assets is not None else None
        self.sim = Simulation(hand, Config(device=str(device)))
        self.forward = self.sim.motion
        reverse = RecordedMotion(self.sim.hand, DATA / "inverse_motion.json")
        self.inverse = TimeScaledMotion(reverse, reverse.duration / self.sim.config.command_seconds)
        self.frame = 0
        self.max_stretch = 1.0
        self.pickup_gaps = []
        self.lift = None
        self.turn_crossings = None
        viewer.set_model(self.visual_hand.model if self.visual_hand is not None else self.sim.model)
        viewer.show_particles = viewer.show_springs = False
        # An eight-sided tube follows the closed particle chain at its physical radius.
        sides = 8
        rings = np.arange(self.sim.model.particle_count * sides).reshape(-1, sides)
        next_ring = np.roll(rings, -1, axis=0)
        across = np.roll(rings, -1, axis=1)
        diagonal = np.roll(next_ring, -1, axis=1)
        triangles = np.stack((rings, across, next_ring, across, diagonal, next_ring), axis=-1)
        self.indices = wp.array(triangles.ravel(), dtype=wp.int32, device=self.sim.model.device)
        theta = np.arange(sides) * (2 * np.pi / sides)
        self.cos_theta, self.sin_theta = np.cos(theta)[:, None], np.sin(theta)[:, None]
        if isinstance(self.viewer, newton.viewer.ViewerGL):
            viewer.set_camera(pos=wp.vec3(0.34, -0.015, 0.149), pitch=-3, yaw=177.5)

    def step(self):
        self.frame += 1
        t = self.frame / self.sim.config.fps
        inverse = t > self.forward.duration + 1e-9
        self.sim.motion = self.inverse if inverse else self.forward
        self.sim.advance(t - self.forward.duration if inverse else t)
        points = self.sim.state.particle_q.numpy()
        if not np.isfinite(points).all():
            raise ValueError("Non-finite rope position")
        lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        self.max_stretch = max(self.max_stretch, float((lengths / self.sim.rest_lengths).max()))
        if inverse:
            return
        # The reference pickup checks follow the same material IDs throughout the motion.
        source_time = t * self.forward.speed
        if self.frame == round(4.35 * self.sim.config.fps / self.forward.speed):
            self.before_pickup = points[5:16, 2].copy()
        if self.frame == round(5.0 * self.sim.config.fps / self.forward.speed):
            self.lift = float(np.median(points[5:16, 2] - self.before_pickup))
        if 4.6 - 1e-9 <= source_time <= 5.2 + 1e-9:
            strand = points[np.r_[175:180, 0:20]]
            self.pickup_gaps.append(
                capsule_gap(
                    strand, self.sim.transforms["left_little_DIP_link"], "little", "DIP", self.sim.config.radius
                )
            )
        if self.frame == round(self.forward.duration * self.sim.config.fps):
            self.turn_crossings = palm_crossings(points)

    def render(self):
        self.viewer.begin_frame(self.frame / self.sim.config.fps)
        if self.visual_hand is None:
            self.viewer.log_state(self.sim.state)
        else:
            self.visual_hand.update(self.sim.transforms)
            self.viewer.log_state(self.visual_hand.state)
        points = self.sim.state.particle_q.numpy()
        tangent = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-10)
        reference = np.eye(3)[np.argmin(np.abs(tangent), axis=1)]
        normal = np.cross(tangent, reference)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
        binormal = np.cross(tangent, normal)
        ring = normal[:, None, :] * self.cos_theta + binormal[:, None, :] * self.sin_theta
        vertices = (points[:, None, :] + self.sim.config.radius * ring).reshape(-1, 3)
        self.viewer.log_mesh(
            "/rope",
            wp.array(vertices, dtype=wp.vec3, device=self.sim.model.device),
            self.indices,
            color=(0.86, 0.045, 0.025),
            backface_culling=False,
            dynamic=True,
        )
        self.viewer.end_frame()

    def test_final(self):
        if self.frame / self.sim.config.fps < self.forward.duration + self.inverse.duration:
            raise ValueError("Run the complete forward and reverse cycle for validation")
        points = self.sim.state.particle_q.numpy()
        end = palm_crossings(points)
        gaps = [
            min(
                capsule_gap(
                    points,
                    self.sim.transforms[f"left_{finger}_{segment}_link"],
                    finger,
                    segment,
                    self.sim.config.radius,
                )
                for segment in ("MCP", "PIP", "DIP")
            )
            for finger in ("thumb", "index", "middle", "ring", "little")
        ]
        held = sum(abs(gap) < 0.001 for gap in gaps)
        print(
            f"Lift {self.lift:.5f} m, contact gap {min(self.pickup_gaps):.5f} to {max(self.pickup_gaps):.5f} m, "
            f"peak stretch {self.max_stretch:.3f}, palm crossings {self.turn_crossings} at turn and {end} at end, {held}/5 fingers in contact"
        )
        if not (
            self.lift > MIN_PICKUP_LIFT_M
            and min(self.pickup_gaps) > -0.0005
            and max(self.pickup_gaps) < 0.001
            and self.max_stretch < 1.2
            and self.turn_crossings >= 3
            and end == 0
            and held == 5
        ):
            raise ValueError("Pickup, stretch, or return geometry outside the reference limits")

    @staticmethod
    def create_parser():
        parser = examples.create_parser()
        assets = parser.add_mutually_exclusive_group()
        assets.add_argument("--urdf", type=Path, help="Path to BrainCo's revo3_left.urdf for offline proxy-hand mode")
        assets.add_argument(
            "--visual-assets", type=visual_checkout, help="Local brainco-description checkout for visual hand meshes"
        )
        parser.add_argument(
            "--save-video",
            nargs="?",
            const=Path("revo3-cat-cradle.mp4"),
            type=mp4_path,
            metavar="FILE.mp4",
            help="Render offscreen and save an MP4 (default filename: revo3-cat-cradle.mp4)",
        )
        parser.set_defaults(num_frames=540)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    args = parser.parse_args()
    if args.save_video is not None:
        record_video(Example, args, parser)
    else:
        viewer, args = examples.init(parser)
        examples.run(Example(viewer, args), args)
