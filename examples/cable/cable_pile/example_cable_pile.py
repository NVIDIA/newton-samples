# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Cable Pile
#
# Drops a configurable number of VBD cables from the sky onto the ground,
# where they collide with each other and settle into a tangled pile. Each
# cable is authored as a helix with a random number of windings and coil
# radius, rotated to a random orientation, and released from a random
# height above a shared drop zone.
#
# The cable count, length, and segmentation are command-line options and
# can also be changed from the viewer side panel.
#
# Command: uv run -m examples cable_pile
#
###########################################################################

from __future__ import annotations

import colorsys
import itertools
import math
import time
from dataclasses import dataclass

import newton
import newton.examples
import numpy as np
import warp as wp
from newton.solvers import SolverVBD

import examples
from examples.cable.cable_pile.broad_phase_bvh import BroadPhaseBVH

DEFAULT_NUM_CABLES = 24
MAX_NUM_CABLES = 2048
DEFAULT_CABLE_LENGTH = 1.5
DEFAULT_SEGMENTS = 40
DEFAULT_CABLE_RADIUS = 0.012
DEFAULT_MAX_WINDINGS = 3.0
DEFAULT_DROP_HEIGHT = 1.0
DEFAULT_HEIGHT_RANGE = 4.0
DEFAULT_SEED = 0
EXAMPLE_DURATION = 10.0

# Cables are solid elastic rods: the section rigidities follow from the radius,
# and per-joint stiffness is the rigidity divided by the segment length, so a
# cable's behavior is independent of its segmentation.
YOUNGS_MODULUS = 3.0e7  # [Pa]
BEND_DAMPING_TIME = 0.1  # bend damping as a multiple of bend stiffness [s]

# Adjacent helix turns are authored at least this many diameters apart.
MIN_PITCH_DIAMETERS = 3.0

# Cables share at most this many distinct coil shapes. Building a cable's bodies
# and joints is the slow part of scene setup, so large piles instance a fixed
# set of prebuilt cables at random poses instead of building every cable.
WINDING_VARIANTS = 32

# The default drop zone is sized from the volume of the settled pile, assuming
# cables fill this fraction of it, so piles grow outward and upward together.
PILE_PACKING_FRACTION = 0.15

GRAVITY = 9.81
DEFAULT_TERMINAL_VELOCITY = 12.0

DEFAULT_FRICTION = 0.8
DEFAULT_CONTACT_STIFFNESS = 1.0e5  # [N/m]
DEFAULT_CONTACT_BUFFER_SIZE = 64

# Release layouts and the number of polygon sides of the stacked layout.
LAYOUTS = ("random", "stacked")
DEFAULT_STACK_SIDES = 10

# Default end-connector box (length along the cable, width, height) in cable radii.
CONNECTOR_SIZE_RADII = (16.0, 6.0, 6.0)

# Broad phases that find candidate shape pairs: sweep and prune, or a bounding volume hierarchy.
BROAD_PHASES = ("sap", "bvh")

# How the viewer draws cable segments: as capsule meshes, or as open tubes with
# TUBE_SIDES sides. Tubes keep the cable thickness and draw several times faster,
# so rendering does not limit large piles.
RENDER_MODES = ("capsules", "tubes")
TUBE_SIDES = 8
TUBE_MESH = "/cable_pile/tube"

# Thickness of the optional container's floor and walls [m].
CONTAINER_THICKNESS = 0.02
# Color of the container.
CONTAINER_COLOR = (0.65, 0.68, 0.7)
# Container shapes and the number of wall panels around a round container.
CONTAINER_SHAPES = ("box", "cup", "bowl")
CONTAINER_PANELS = 48
# Rings of wall panels from the bottom to the rim of a bowl.
BOWL_RINGS = 10


@wp.kernel
def apply_air_drag(
    body_qd: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    drag: float,
    body_f: wp.array[wp.spatial_vector],
):
    """Add quadratic drag, ``-drag * mass * |v| * v``, to each body's force."""
    tid = wp.tid()
    v = wp.spatial_top(body_qd[tid])
    force = -drag * body_mass[tid] * wp.length(v) * v
    body_f[tid] = body_f[tid] + wp.spatial_vector(force, wp.vec3(0.0))


def random_quaternion(rng: np.random.Generator) -> np.ndarray:
    """Return a uniformly distributed random unit quaternion ``(x, y, z, w)``."""
    # A normalized 4D Gaussian sample is uniformly distributed over rotations.
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the product ``a * b`` of two quaternions ``(x, y, z, w)``."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def random_tilted_quaternion(rng: np.random.Generator, max_tilt: float) -> np.ndarray:
    """Return a random unit quaternion ``(x, y, z, w)`` that lays a cable nearly flat.

    The cable's local +Z axis is rolled about itself and turned to a random
    heading, at most ``max_tilt`` [rad] above or below horizontal.
    """
    roll = rng.uniform(0.0, 2.0 * math.pi)
    pitch = 0.5 * math.pi - rng.uniform(-max_tilt, max_tilt)
    yaw = rng.uniform(0.0, 2.0 * math.pi)
    q_roll = np.array([0.0, 0.0, math.sin(0.5 * roll), math.cos(0.5 * roll)])
    q_pitch = np.array([0.0, math.sin(0.5 * pitch), 0.0, math.cos(0.5 * pitch)])
    q_yaw = np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)])
    return quaternion_multiply(q_yaw, quaternion_multiply(q_pitch, q_roll))


def rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Return the 3x3 rotation matrix of the unit quaternion ``(x, y, z, w)``."""
    x, y, z, w = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def helix_points(
    length: float,
    segments: int,
    windings: float,
    coil_fraction: float,
    radius: float,
    min_pitch_diameters: float = MIN_PITCH_DIAMETERS,
) -> np.ndarray:
    """Return ``segments + 1`` centerline points of a helix with the given arc length.

    Args:
        length: Cable length [m].
        segments: Number of capsule segments.
        windings: Requested number of helix turns; reduced when the cable is too
            short or too coarsely segmented to represent them.
        coil_fraction: Fraction of the length spent going around the coil, in
            ``[0, 1)``; the remainder advances along the helix axis.
        radius: Cable radius [m], used to keep adjacent turns from overlapping.
        min_pitch_diameters: Smallest distance between adjacent turns, in cable diameters.
    """
    segment_length = length / segments
    diameter = 2.0 * radius
    # Each turn needs enough axial length to clear its neighbor and at least six
    # segments to resolve the curve.
    windings = min(windings, 0.9 * length / (min_pitch_diameters * diameter), segments / 6.0)
    t = np.linspace(0.0, 1.0, segments + 1)
    if windings < 1.0e-3:
        points = np.stack([np.zeros_like(t), np.zeros_like(t), length * t], axis=1)
    else:
        pitch_limit = math.sqrt(1.0 - (min_pitch_diameters * diameter * windings / length) ** 2)
        coil_fraction = min(coil_fraction, pitch_limit)
        coil_radius = coil_fraction * length / (2.0 * math.pi * windings)
        # Keep the coil wider than the cable and the segments that trace it.
        min_coil_radius = max(2.0 * diameter, segment_length)
        if coil_radius < min_coil_radius:
            windings = max(coil_fraction * length / (2.0 * math.pi * min_coil_radius), 0.0)
            coil_radius = min_coil_radius
        height = math.sqrt(max(length**2 - (2.0 * math.pi * coil_radius * windings) ** 2, 0.0))
        angle = 2.0 * math.pi * windings * t
        points = np.stack([coil_radius * np.cos(angle), coil_radius * np.sin(angle), height * t], axis=1)
    # The polyline cuts the helix's corners; rescale so the cable has the requested length.
    polyline_length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    points *= length / polyline_length
    return points - points.mean(axis=0)


@wp.kernel
def segment_transforms(
    body_q: wp.array[wp.transform],
    shape_body: wp.array[int],
    shape_world: wp.array[int],
    shape_transform: wp.array[wp.transform],
    segment_index: wp.array[int],
    world_offsets: wp.array[wp.vec3],
    has_offsets: int,
    xforms: wp.array[wp.transform],
):
    """World transforms of the capsule segments."""
    i = wp.tid()
    shape = segment_index[i]
    xform = wp.transform_multiply(body_q[shape_body[shape]], shape_transform[shape])
    if has_offsets != 0:
        p = wp.transform_get_translation(xform) + world_offsets[shape_world[shape]]
        xform = wp.transform(p, wp.transform_get_rotation(xform))
    xforms[i] = xform


@dataclass
class PileLayout:
    """Release poses of a pile's cables.

    Each cable is one of ``shapes`` (centerline points about their centroid)
    rotated by its quaternion and moved to its position.
    """

    shapes: list[np.ndarray]
    shape_index: np.ndarray
    quaternions: np.ndarray
    positions: np.ndarray

    def __len__(self) -> int:
        return len(self.shape_index)

    def cable_points(self, cable: int) -> np.ndarray:
        """Return the world-space centerline points of a cable."""
        shape = self.shapes[self.shape_index[cable]]
        return shape @ rotation_matrix(self.quaternions[cable]).T + self.positions[cable]

    @property
    def top(self) -> float:
        """Height of the highest centerline point [m]."""
        return max(float(self.cable_points(i)[:, 2].max()) for i in range(len(self)))


def _connector_samples(end: np.ndarray, direction: np.ndarray, size: tuple[float, float, float], pitch: float):
    """Return points filling the cylinder that encloses a connector box.

    The cylinder starts at the cable ``end``, extends along ``direction`` by the
    box length, and is wide enough to hold the box at any roll about the cable.
    Neighboring points are at most ``pitch`` apart, so the overlap test that
    keeps cable centerlines apart also keeps connectors apart.
    """
    length, width, height = size
    axis = direction / np.linalg.norm(direction)
    # Any two unit vectors that complete ``axis`` to an orthogonal frame.
    u = np.cross(axis, (1.0, 0.0, 0.0) if abs(axis[0]) < 0.9 else (0.0, 1.0, 0.0))
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    radius = 0.5 * math.hypot(width, height)
    section = [np.zeros(3)]
    for ring in np.linspace(0.0, radius, math.ceil(radius / pitch) + 1)[1:]:
        angles = np.linspace(0.0, 2.0 * math.pi, math.ceil(2.0 * math.pi * ring / pitch), endpoint=False)
        section.extend(ring * (math.cos(angle) * u + math.sin(angle) * v) for angle in angles)
    along = np.linspace(0.0, length, math.ceil(length / pitch) + 1)
    return (end + along[:, None, None] * axis + np.array(section)[None]).reshape(-1, 3)


def _stacked_poses(
    samples: list[np.ndarray],
    cable_radius: float,
    drop_height: float,
    height_range: float,
    spawn_radius: float,
    sides: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the quaternions and positions that stack cables in polygon layers.

    Args:
        samples: Points covering each cable about its centroid, with the cable's
            axis along local +Z. Every point is the center of a sphere of
            ``cable_radius`` that the cable occupies.
    """
    num_cables = len(samples)
    num_layers = (num_cables + 1) // 2
    # Smallest gap left between neighboring cables.
    margin = cable_radius
    lay_flat = np.array([0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)])  # local +Z to world +X

    quaternions = np.empty((num_cables, 4))
    half_height = np.zeros(num_layers)
    half_width = np.zeros(num_layers)
    normals = np.empty((num_layers, 3))
    for i in range(num_cables):
        layer = i // 2
        heading = 2.0 * math.pi * layer / sides
        normals[layer] = (-math.sin(heading), math.cos(heading), 0.0)
        turn = np.array([0.0, 0.0, math.sin(0.5 * heading), math.cos(0.5 * heading)])
        quaternions[i] = quaternion_multiply(turn, lay_flat)
        points = samples[i] @ rotation_matrix(quaternions[i]).T
        half_height[layer] = max(half_height[layer], np.abs(points[:, 2]).max() + cable_radius)
        half_width[layer] = max(half_width[layer], np.abs(points @ normals[layer]).max() + cable_radius)

    # Layer heights: as close as the layers fit, then spread over the height range.
    steps = half_height[:-1] + half_height[1:] + margin
    if num_layers > 1:
        steps += max(height_range - steps.sum(), 0.0) / (num_layers - 1)
    heights = drop_height + half_height[0] + np.concatenate([[0.0], np.cumsum(steps)])

    positions = np.empty((num_cables, 3))
    for i in range(num_cables):
        layer = i // 2
        # The two cables of a layer sit on opposite sides, at least far enough
        # from the center to clear each other.
        offset = max(spawn_radius, half_width[layer] + 0.5 * margin) * (1.0 if i % 2 == 0 else -1.0)
        positions[i] = offset * normals[layer] + (0.0, 0.0, heights[layer])
    return quaternions, positions


def create_pile_layout(
    num_cables: int,
    cable_length: float,
    segments: int,
    cable_radius: float = DEFAULT_CABLE_RADIUS,
    max_windings: float = DEFAULT_MAX_WINDINGS,
    drop_height: float = DEFAULT_DROP_HEIGHT,
    height_range: float = DEFAULT_HEIGHT_RANGE,
    spawn_radius: float | None = None,
    seed: int = DEFAULT_SEED,
    max_tilt: float | None = None,
    connector_size: tuple[float, float, float] | None = None,
    layout: str = "random",
    stack_sides: int = DEFAULT_STACK_SIDES,
    min_windings: float = 0.0,
    winding_variants: int = WINDING_VARIANTS,
    packing_fraction: float = PILE_PACKING_FRACTION,
    min_pitch_diameters: float = MIN_PITCH_DIAMETERS,
) -> PileLayout:
    """Return the release pose of each cable.

    With the ``"random"`` layout each cable gets a random point of the drop
    zone, a random orientation, and a random height within ``height_range``
    above ``drop_height``. A pose that would overlap a cable placed earlier is
    drawn again, and the height range grows a little on every rejection, so
    large piles are released from a taller column instead of failing to fit.

    With the ``"stacked"`` layout cables lie flat in layers of two parallel
    cables on opposite sides of a regular polygon with ``stack_sides`` sides and
    an inscribed radius of ``spawn_radius``. Each layer is turned by one side
    relative to the layer below, and the layers are spread evenly over
    ``height_range``, or stacked as closely as they fit if that is taller.

    Args:
        max_tilt: Largest angle between a cable's axis and the horizontal [deg].
            ``None`` orients cables uniformly at random.
        connector_size: Length, width, and height [m] of a box that extends each
            cable end along its tangent, or ``None`` for bare cables. Release
            poses keep the boxes clear of each other and of other cables.
        min_windings: Fewest helix turns requested for a cable. Each cable is
            coiled with a random number of turns between ``min_windings`` and
            ``max_windings``.
        winding_variants: Number of distinct coil shapes that cables share.
        packing_fraction: Fraction of the default drop zone's volume that the
            settled cables fill; sizes the default ``spawn_radius``.
        min_pitch_diameters: Smallest distance between adjacent helix turns, in
            cable diameters.
    """
    if num_cables < 1:
        raise ValueError("num_cables must be at least 1")
    if segments < 2:
        raise ValueError("segments must be at least 2")
    if not (math.isfinite(cable_length) and cable_length > 0.0):
        raise ValueError("cable_length must be positive")
    if not (math.isfinite(cable_radius) and cable_radius > 0.0):
        raise ValueError("cable_radius must be positive")
    # A segment shorter than the cable diameter makes capsules that are two segments
    # apart on the same cable overlap at rest, so they would always be in contact.
    if cable_length / segments < 2.0 * cable_radius * (1.0 - 1.0e-9):
        raise ValueError("segments must be at most cable_length / (2 * cable_radius)")
    if max_windings < 0.0:
        raise ValueError("max_windings must be non-negative")
    if not 0.0 <= min_windings <= max_windings:
        raise ValueError("min_windings must be between 0 and max_windings")
    if winding_variants < 1:
        raise ValueError("winding_variants must be at least 1")
    if not (math.isfinite(packing_fraction) and 0.0 < packing_fraction <= 1.0):
        raise ValueError("packing_fraction must be in (0, 1]")
    if not (math.isfinite(min_pitch_diameters) and min_pitch_diameters > 0.0):
        raise ValueError("min_pitch_diameters must be positive")
    if drop_height < 0.0:
        raise ValueError("drop_height must be non-negative")
    if not (math.isfinite(height_range) and height_range > 0.0):
        raise ValueError("height_range must be positive")
    if spawn_radius is None:
        pile_volume = num_cables * math.pi * cable_radius**2 * cable_length / packing_fraction
        spawn_radius = max(0.2 * cable_length, 0.63 * pile_volume ** (1.0 / 3.0))
    if spawn_radius < 0.0:
        raise ValueError("spawn_radius must be non-negative")
    if max_tilt is not None and not 0.0 <= max_tilt <= 90.0:
        raise ValueError("max_tilt must be between 0 and 90 degrees")
    if connector_size is not None and not all(math.isfinite(s) and s > 0.0 for s in connector_size):
        raise ValueError("connector_size must be positive")
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}")
    if stack_sides < 3:
        raise ValueError("stack_sides must be at least 3")

    rng = np.random.default_rng(seed)
    shapes = [
        helix_points(
            cable_length,
            segments,
            windings=rng.uniform(min_windings, max_windings),
            coil_fraction=rng.uniform(0.5, 0.98),
            radius=cable_radius,
            min_pitch_diameters=min_pitch_diameters,
        )
        for _ in range(min(num_cables, winding_variants))
    ]
    shape_index = np.arange(num_cables)
    shape_index[len(shapes) :] = rng.integers(len(shapes), size=max(num_cables - len(shapes), 0))

    # Occupancy grid of the cables placed so far. Cables are tested at sample
    # points spaced ``spacing`` apart along the centerline. Two centerlines whose
    # samples are at least one cell apart are separated by more than a diameter,
    # so marking the 3x3x3 cells around every sample of a placed cable is enough
    # to reject every later cable that could touch it.
    segment_length = cable_length / segments
    subdivisions = min(8, max(1, math.ceil(segment_length / (2.0 * cable_radius))))
    spacing = segment_length / subdivisions
    t = np.arange(subdivisions) / subdivisions
    samples = []
    for shape in shapes:
        points = [(shape[:-1, None] + (shape[1:] - shape[:-1])[:, None] * t[None, :, None]).reshape(-1, 3), shape[-1:]]
        if connector_size is not None:
            for end, neighbor in ((shape[0], shape[1]), (shape[-1], shape[-2])):
                points.append(_connector_samples(end, end - neighbor, connector_size, min(spacing, 2.0 * cable_radius)))
        samples.append(np.concatenate(points))
    if layout == "stacked":
        quaternions, positions = _stacked_poses(
            [samples[index] for index in shape_index],
            cable_radius,
            drop_height,
            height_range,
            spawn_radius,
            stack_sides,
        )
        return PileLayout(shapes, shape_index, quaternions, positions)

    half_extent = spawn_radius + 0.5 * cable_length + (0.0 if connector_size is None else connector_size[0])
    # The grid resolution is capped to bound memory; larger cells stay conservative.
    cell = max(spacing + 3.0 * cable_radius, 2.0 * half_extent / 192.0)
    cells_xy = math.ceil(2.0 * half_extent / cell) + 3
    occupied = np.zeros((cells_xy, cells_xy, 64), dtype=bool)
    neighbors = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]

    quaternions = np.empty((num_cables, 4))
    positions = np.empty((num_cables, 3))
    for i in range(num_cables):
        while True:
            if max_tilt is None:
                quaternion = random_quaternion(rng)
            else:
                quaternion = random_tilted_quaternion(rng, math.radians(max_tilt))
            points = samples[shape_index[i]] @ rotation_matrix(quaternion).T
            # Uniform over the drop-zone disk.
            r = spawn_radius * math.sqrt(rng.uniform())
            phi = rng.uniform(0.0, 2.0 * math.pi)
            # Centerlines stay a radius above the drop height.
            lift = drop_height + cable_radius - points[:, 2].min() + rng.uniform(0.0, height_range)
            position = np.array([r * math.cos(phi), r * math.sin(phi), lift])
            ix, iy, iz = ((points + position + (half_extent, half_extent, 0.0)) / cell).astype(int).T + 1
            if iz.max() + 2 > occupied.shape[2]:
                occupied = np.pad(occupied, ((0, 0), (0, 0), (0, iz.max() + 2)))
            if not occupied[ix, iy, iz].any():
                break
            height_range *= 1.0 + 1.0 / num_cables
        for dx, dy, dz in neighbors:
            occupied[ix + dx, iy + dy, iz + dz] = True
        quaternions[i] = quaternion
        positions[i] = position
    return PileLayout(shapes, shape_index, quaternions, positions)


class _PileBuilder(newton.ModelBuilder):
    """Model builder that skips enumerating every candidate shape pair.

    ``finalize()`` lists all shape pairs in Python for the explicit broad phase,
    which takes minutes for a large pile. The broad phases used here find pairs
    on the fly and do not read that list. If Newton renames this internal hook
    the override is simply unused and setup is slower.
    """

    def _find_shape_contact_pairs(self, model):
        model.shape_contact_pairs = wp.empty(0, dtype=wp.vec2i, device=model.device)
        model.shape_contact_pair_count = 0


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.args = args

        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = int(args.substeps)
        self.sim_iterations = int(args.vbd_iterations)
        if self.sim_substeps < 1 or self.sim_iterations < 1:
            raise ValueError("substeps and vbd_iterations must be at least 1")
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.num_cables = int(args.num_cables)
        if self.num_cables > MAX_NUM_CABLES:
            raise ValueError(f"num_cables must be at most {MAX_NUM_CABLES}")
        self.cable_length = float(args.cable_length)
        self.segments = int(args.segments)
        self.cable_radius = float(args.cable_radius)
        self.max_windings = float(args.max_windings)
        self.min_windings = float(args.min_windings)
        self.winding_variants = int(args.winding_variants)
        self.packing_fraction = float(args.packing_fraction)
        self.min_pitch_diameters = float(args.min_pitch_diameters)
        self.container_thickness = float(args.container_thickness)
        if self.container_thickness <= 0.0:
            raise ValueError("container_thickness must be positive")
        self.drop_height = float(args.drop_height)
        self.height_range = float(args.height_range)
        self.spawn_radius = None if args.spawn_radius is None else float(args.spawn_radius)
        self.seed = int(args.seed)
        self.terminal_velocity = float(args.terminal_velocity)
        if self.terminal_velocity < 0.0:
            raise ValueError("terminal_velocity must be non-negative")

        # Material. Rigidities left unset follow from Young's modulus and the radius.
        self.cable_mass = args.cable_mass
        self.youngs_modulus = float(args.youngs_modulus)
        self.stretch_rigidity = args.stretch_rigidity
        self.shear_rigidity = args.shear_rigidity
        self.bend_rigidity = args.bend_rigidity
        self.twist_rigidity = args.twist_rigidity
        self.bend_damping_time = float(args.bend_damping_time)
        self.twist_damping_time = args.twist_damping_time
        for name in ("cable_mass", "youngs_modulus", "stretch_rigidity", "shear_rigidity", "bend_rigidity"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be positive")
        for name in ("twist_rigidity", "bend_damping_time", "twist_damping_time"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be non-negative")

        # Contact.
        self.contact_gap = float(args.contact_gap)
        self.friction = float(args.friction)
        self.contact_stiffness = float(args.contact_stiffness)
        self.contact_damping = float(args.contact_damping)
        self.contact_buffer_size = int(args.contact_buffer_size)
        if min(self.contact_gap, self.friction, self.contact_damping) < 0.0:
            raise ValueError("contact_gap, friction, and contact_damping must be non-negative")
        if self.contact_stiffness <= 0.0 or self.contact_buffer_size < 1:
            raise ValueError("contact_stiffness and contact_buffer_size must be positive")

        # Scene.
        self.max_tilt = args.max_tilt
        self.layout_name = str(args.layout)
        self.stack_sides = int(args.stack_sides)
        self.connectors = bool(args.connectors)
        self.connector_size = None if args.connector_size is None else tuple(float(s) for s in args.connector_size)
        self.connector_mass = args.connector_mass
        self.connector_friction = args.connector_friction
        if self.connector_mass is not None and self.connector_mass <= 0.0:
            raise ValueError("connector_mass must be positive")
        if self.connector_friction is not None and self.connector_friction < 0.0:
            raise ValueError("connector_friction must be non-negative")
        self.container_shape = str(args.container_shape)
        if self.container_shape not in CONTAINER_SHAPES:
            raise ValueError(f"container_shape must be one of {', '.join(CONTAINER_SHAPES)}")
        self.container_size = args.container_size
        self.container_height = args.container_height
        if self.container_size is not None and self.container_size <= 0.0:
            raise ValueError("container_size must be positive")
        if self.container_height is not None and self.container_height <= 0.0:
            raise ValueError("container_height must be positive")
        if (
            self.container_shape == "bowl"
            and None not in (self.container_size, self.container_height)
            and self.container_height > 0.5 * self.container_size
        ):
            raise ValueError("a bowl's container_height must be at most half its container_size")
        self.num_worlds = int(args.num_worlds)
        if self.num_worlds < 1:
            raise ValueError("num_worlds must be at least 1")
        self.render_mode = str(args.render_mode)
        if self.render_mode not in RENDER_MODES:
            raise ValueError(f"render_mode must be one of {', '.join(RENDER_MODES)}")
        self.broad_phase = str(args.broad_phase)
        if self.broad_phase not in BROAD_PHASES:
            raise ValueError(f"broad_phase must be one of {', '.join(BROAD_PHASES)}")

        self._respawn_requested = False
        self.build()

        if hasattr(self.viewer, "set_camera"):
            # Frame the whole drop zone.
            reach = float(np.linalg.norm(self.layout.positions[:, :2], axis=1).max())
            distance = max(self.cable_length, 1.5 * reach) + 0.5
            self.viewer.set_camera(wp.vec3(distance, -distance, 0.7 * distance), pitch=-25.0, yaw=135.0)

    def _new_builder(self, builder_type: type[newton.ModelBuilder] = newton.ModelBuilder) -> newton.ModelBuilder:
        """Return an empty builder with this pile's contact settings."""
        builder = builder_type()
        builder.rigid_gap = self.contact_gap
        builder.default_shape_cfg.mu = self.friction
        builder.default_shape_cfg.ke = self.contact_stiffness
        builder.default_shape_cfg.kd = self.contact_damping
        return builder

    def _connector_size(self) -> tuple[float, float, float] | None:
        """Return the connector box's length, width, and height [m], or ``None`` without connectors."""
        if not self.connectors:
            return None
        if self.connector_size is not None:
            return self.connector_size
        return tuple(s * self.cable_radius for s in CONNECTOR_SIZE_RADII)

    def _build_cable(self, points: np.ndarray) -> newton.ModelBuilder:
        """Return a builder holding one cable with the given centerline points."""
        segment_length = self.cable_length / self.segments
        area = math.pi * self.cable_radius**2
        # Section rigidities of a solid rod unless given: EA [N] and EI [N*m^2].
        # Shear follows stretch and twist follows bend, as for Newton's rods.
        stretch_rigidity = self.stretch_rigidity or self.youngs_modulus * area
        shear_rigidity = self.shear_rigidity or stretch_rigidity
        bend_rigidity = self.bend_rigidity or self.youngs_modulus * area * self.cable_radius**2 / 4.0
        twist_rigidity = bend_rigidity if self.twist_rigidity is None else self.twist_rigidity
        twist_damping_time = self.bend_damping_time if self.twist_damping_time is None else self.twist_damping_time

        builder = self._new_builder()
        rod = newton.Rod([wp.vec3(*(float(v) for v in p)) for p in points], radius=self.cable_radius)
        segment_bodies, joints = builder.add_rod(
            rod=rod,
            # Without a cable mass, the mass comes from the default density.
            total_mass=self.cable_mass,
            stretch_stiffness=stretch_rigidity / segment_length,
            shear_stiffness=shear_rigidity / segment_length,
            bend_stiffness=bend_rigidity / segment_length,
            bend_damping=self.bend_damping_time * bend_rigidity / segment_length,
            twist_stiffness=twist_rigidity / segment_length,
            twist_damping=twist_damping_time * twist_rigidity / segment_length,
            # With connectors the cable's root is the first connector instead.
            wrap_in_articulation=not self.connectors,
        )
        # Segment lengths differ by rounding error only. Give every capsule the
        # exact same size so the viewer draws them all as instances of one mesh
        # instead of generating a mesh per segment.
        builder.shape_scale = [(self.cable_radius, 0.5 * segment_length, 0.0)] * builder.shape_count

        if self.connectors:
            # A box body past each end, aligned with the end segment (local +Z
            # along the cable) and welded to it.
            length, width, height = self._connector_size()
            connector_cfg = builder.default_shape_cfg.copy()
            if self.connector_mass is not None:
                connector_cfg.density = self.connector_mass / (length * width * height)
            if self.connector_friction is not None:
                connector_cfg.mu = self.connector_friction
            half_segment = wp.vec3(0.0, 0.0, 0.5 * segment_length)
            half_connector = wp.vec3(0.0, 0.0, 0.5 * length)
            identity = wp.quat_identity()
            connectors = []
            for point, quaternion, outward in (
                (points[0], rod.quaternions[0], -1.0),
                (points[-1], rod.quaternions[-1], 1.0),
            ):
                q = wp.quat(*(float(v) for v in quaternion))
                center = wp.vec3(*(float(v) for v in point)) + outward * wp.quat_rotate(q, half_connector)
                body = builder.add_link(xform=wp.transform(center, q))
                builder.add_shape_box(
                    body, hx=0.5 * width, hy=0.5 * height, hz=0.5 * length, cfg=connector_cfg, color=(0.8, 0.8, 0.8)
                )
                connectors.append(body)
            joints = [
                *joints,
                builder.add_joint_free(child=connectors[0]),
                builder.add_joint_fixed(
                    parent=connectors[0],
                    child=segment_bodies[0],
                    parent_xform=wp.transform(half_connector, identity),
                    child_xform=wp.transform(-half_segment, identity),
                ),
                builder.add_joint_fixed(
                    parent=segment_bodies[-1],
                    child=connectors[1],
                    parent_xform=wp.transform(half_segment, identity),
                    child_xform=wp.transform(-half_connector, identity),
                ),
            ]
            builder.add_articulation(sorted(joints))
        return builder

    def _add_container(self, builder: newton.ModelBuilder):
        """Add an open-top box, cup, or bowl on the ground, centered under the drop zone."""
        if self.drop_height < self.container_thickness:
            raise ValueError(
                f"drop_height must be at least the container floor thickness, {self.container_thickness} m"
            )
        if self.container_shape == "box":
            self._add_box_container(builder)
        else:
            self._add_round_container(builder)

    def _add_box_container(self, builder: newton.ModelBuilder):
        """Add a square open-top box."""
        thickness = self.container_thickness
        half = 0.5 * self.container_size
        wall_height = 0.25 * self.container_size if self.container_height is None else self.container_height
        outer = half + thickness
        wall_z = thickness + 0.5 * wall_height
        boxes = [
            ((0.0, 0.0, 0.5 * thickness), (outer, outer, 0.5 * thickness)),
            ((-half - 0.5 * thickness, 0.0, wall_z), (0.5 * thickness, outer, 0.5 * wall_height)),
            ((half + 0.5 * thickness, 0.0, wall_z), (0.5 * thickness, outer, 0.5 * wall_height)),
            ((0.0, -half - 0.5 * thickness, wall_z), (half, 0.5 * thickness, 0.5 * wall_height)),
            ((0.0, half + 0.5 * thickness, wall_z), (half, 0.5 * thickness, 0.5 * wall_height)),
        ]
        for center, (hx, hy, hz) in boxes:
            builder.add_shape_box(
                -1,
                xform=wp.transform(wp.vec3(*center), wp.quat_identity()),
                hx=hx,
                hy=hy,
                hz=hz,
                color=CONTAINER_COLOR,
            )

    def _add_round_container(self, builder: newton.ModelBuilder):
        """Add a cup (straight cylindrical wall) or bowl (spherical wall).

        The wall is a ring of thin box panels laid along the inner profile.
        """
        thickness = self.container_thickness
        radius = 0.5 * self.container_size
        if self.container_shape == "cup":
            height = self.container_size if self.container_height is None else self.container_height
            profile = [(radius, 0.0), (radius, height)]
            floor_radius = radius + thickness
        else:
            height = 0.5 * self.container_size if self.container_height is None else self.container_height
            # Sphere through the bottom point and the rim circle.
            sphere = (radius**2 + height**2) / (2.0 * height)
            top = math.acos(1.0 - height / sphere)
            angles = np.linspace(0.0, top, BOWL_RINGS + 1)
            profile = [(sphere * math.sin(a), sphere * (1.0 - math.cos(a))) for a in angles]
            floor_radius = profile[1][0]
            profile = profile[1:]

        builder.add_shape_cylinder(
            -1,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.5 * thickness), wp.quat_identity()),
            radius=floor_radius,
            half_height=0.5 * thickness,
            color=CONTAINER_COLOR,
        )
        half_angle = math.pi / CONTAINER_PANELS
        for (r0, z0), (r1, z1) in itertools.pairwise(profile):
            dr, dz = r1 - r0, z1 - z0
            length = math.hypot(dr, dz)
            slope = np.array([dr, 0.0, dz]) / length  # in the radial plane, pointing up the wall
            outward = np.array([dz, 0.0, -dr]) / length  # panel normal, pointing away from the cavity
            mid_r = 0.5 * (r0 + r1) + 0.5 * thickness * outward[0]
            mid_z = thickness + 0.5 * (z0 + z1) + 0.5 * thickness * outward[2]
            half_width = 1.05 * (max(r0, r1) + thickness) * math.tan(half_angle)
            for k in range(CONTAINER_PANELS):
                phi = 2.0 * math.pi * k / CONTAINER_PANELS
                c, s_ = math.cos(phi), math.sin(phi)
                yaw = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
                # Panel axes: x tangential, y up the wall, z outward.
                axes = yaw @ np.column_stack(([0.0, 1.0, 0.0], slope, outward))
                center = yaw @ np.array([mid_r, 0.0, mid_z])
                builder.add_shape_box(
                    -1,
                    xform=wp.transform(wp.vec3(*center), wp.quat_from_matrix(wp.mat33(*axes.flatten()))),
                    hx=half_width,
                    hy=0.5 * length + 0.5 * thickness,
                    hz=0.5 * thickness,
                    color=CONTAINER_COLOR,
                )

    def build(self):
        """Build the model, solver, and state for the current pile settings."""
        self.sim_time = 0.0
        # Smoothed timings [ms] for the side panel: GPU time of one simulated frame
        # and wall time of one render call. None until measured.
        self._sim_ms = None
        self._render_ms = None
        self._sim_events = None
        self._sim_recorded = False
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.layout = create_pile_layout(
            self.num_cables,
            self.cable_length,
            self.segments,
            cable_radius=self.cable_radius,
            max_windings=self.max_windings,
            min_windings=self.min_windings,
            winding_variants=self.winding_variants,
            packing_fraction=self.packing_fraction,
            min_pitch_diameters=self.min_pitch_diameters,
            drop_height=self.drop_height,
            height_range=self.height_range,
            spawn_radius=self.spawn_radius,
            seed=self.seed,
            max_tilt=self.max_tilt,
            connector_size=self._connector_size(),
            layout=self.layout_name,
            stack_sides=self.stack_sides,
        )
        self.release_top = self.layout.top + self.cable_radius
        if self.connectors:
            self.release_top += self._connector_size()[0]

        builder = self._new_builder(_PileBuilder)
        builder.add_ground_plane()
        if self.container_size is not None:
            self._add_container(builder)

        cables = [self._build_cable(points) for points in self.layout.shapes]
        # Segment bodies of each cable in order, and its two connector bodies if
        # any. With several worlds these index the first world.
        self.cable_bodies = []
        self.connector_bodies = []
        for i in range(self.num_cables):
            body_start, shape_start = builder.body_count, builder.shape_count
            builder.add_builder(
                cables[self.layout.shape_index[i]],
                xform=wp.transform(
                    wp.vec3(*(float(v) for v in self.layout.positions[i])),
                    wp.quat(*(float(v) for v in self.layout.quaternions[i])),
                ),
                label_prefix=f"cable_{i}",
            )
            color = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.65, 0.9)
            builder.shape_color[shape_start : shape_start + self.segments] = [color] * self.segments
            self.cable_bodies.append(list(range(body_start, body_start + self.segments)))
            self.connector_bodies.append(list(range(body_start + self.segments, builder.body_count)))

        builder.color()
        if self.num_worlds > 1:
            # Every world is a copy of the same pile. Worlds do not interact, so
            # the coloring of one world is repeated for the others instead of
            # coloring the whole model.
            world = builder
            builder = self._new_builder(_PileBuilder)
            builder.replicate(world, self.num_worlds)
            offsets = world.body_count * np.arange(self.num_worlds)[:, None]
            builder.body_color_groups = [
                (np.asarray(group)[None, :] + offsets).reshape(-1) for group in world.body_color_groups
            ]
        self.model = builder.finalize()

        # Size persistent contact history before graph capture. Both broad phases
        # find candidate pairs on the fly, which a pile of tens of thousands of segments needs.
        shape_count = self.model.shape_count
        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            broad_phase="sap",
            contact_matching="sticky",
            rigid_contact_max=max(8 * shape_count, 4096),
            shape_pairs_max=max(32 * shape_count, 4096),
        )
        if self.broad_phase == "bvh":
            # The pipeline only constructs its own broad phases, so the BVH takes the place of sweep and prune.
            self.collision_pipeline.broad_phase = BroadPhaseBVH(self.model)
        self.contacts = self.collision_pipeline.contacts()
        self.solver = SolverVBD(
            self.model,
            iterations=self.sim_iterations,
            rigid_body_contact_buffer_size=self.contact_buffer_size,
            rigid_contact_history=True,
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        self._setup_segment_tubes()
        self.viewer.set_model(self.model)
        if self.num_worlds > 1 and hasattr(self.viewer, "set_world_offsets"):
            # Worlds share the origin in simulation; spread them out for display.
            reach = float(np.linalg.norm(self.layout.positions[:, :2], axis=1).max()) + self.cable_length
            spacing = 2.0 * max(reach, 0.5 * (self.container_size or 0.0) + self.container_thickness)
            self.viewer.set_world_offsets((spacing, spacing, 0.0))

        self.graph = None
        if self.model.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            if self.terminal_velocity > 0.0:
                # Drag balances gravity at the terminal velocity, so cables released
                # from the top of a tall column do not hit the pile at high speed.
                wp.launch(
                    apply_air_drag,
                    dim=self.model.body_count,
                    inputs=[self.state_0.body_qd, self.model.body_mass, GRAVITY / self.terminal_velocity**2],
                    outputs=[self.state_0.body_f],
                )
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self._respawn_requested:
            self._respawn_requested = False
            if hasattr(self.viewer, "clear_model"):
                self.viewer.clear_model()
                # Clearing the model also drops the side panel; put it back.
                if hasattr(self.viewer, "register_ui_callback"):
                    self.viewer.register_ui_callback(self.gui, position="side")
            self.build()
        timed = self.model.device.is_cuda
        if timed:
            if self._sim_events is None or self._sim_events[0].device != self.model.device:
                self._sim_events = (
                    wp.Event(self.model.device, enable_timing=True),
                    wp.Event(self.model.device, enable_timing=True),
                )
            elif self._sim_recorded:
                # The previous frame has finished by now: rendering waits for it.
                self._smooth("_sim_ms", wp.get_event_elapsed_time(*self._sim_events))
            wp.record_event(self._sim_events[0])
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        if timed:
            wp.record_event(self._sim_events[1])
            self._sim_recorded = True
        self.sim_time += self.frame_dt

    def _setup_segment_tubes(self):
        """In tube mode, hide the cable capsules and prepare to draw open tubes instead."""
        self._segment_index = None
        if self.render_mode != "tubes":
            return
        model = self.model
        shape_type = model.shape_type.numpy()
        capsules = np.flatnonzero((shape_type == int(newton.GeoType.CAPSULE)) & (model.shape_body.numpy() >= 0))
        if capsules.size == 0:
            return
        # Hidden shapes still collide. Connectors and the container stay visible.
        flags = model.shape_flags.numpy()
        flags[capsules] &= ~int(newton.ShapeFlags.VISIBLE)
        model.shape_flags.assign(flags)
        scale = model.shape_scale.numpy()[capsules[0]]  # (radius, half length, 0), same for every segment
        device = model.device
        self._segment_index = wp.array(capsules, dtype=int, device=device)
        self._no_offsets = wp.zeros(1, dtype=wp.vec3, device=device)
        self._segment_scales = wp.array(
            np.tile([scale[0], scale[0], scale[1]], (capsules.size, 1)), dtype=wp.vec3, device=device
        )
        self._segment_colors = wp.array(model.shape_color.numpy()[capsules], dtype=wp.vec3, device=device)
        self._segment_xforms = wp.empty(capsules.size, dtype=wp.transform, device=device)
        self._tube_mesh_logged = False

    def _log_tube_mesh(self):
        """A unit open tube along Z (radius 1, half length 1) with smooth normals."""
        angles = np.linspace(0.0, 2.0 * np.pi, TUBE_SIDES, endpoint=False)
        ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        points = np.concatenate([np.c_[ring, -np.ones(TUBE_SIDES)], np.c_[ring, np.ones(TUBE_SIDES)]])
        normals = np.concatenate([np.c_[ring, np.zeros(TUBE_SIDES)]] * 2)
        k = np.arange(TUBE_SIDES)
        k2 = (k + 1) % TUBE_SIDES
        indices = np.concatenate([np.c_[k, k2, k + TUBE_SIDES], np.c_[k2, k2 + TUBE_SIDES, k + TUBE_SIDES]])
        self.viewer.log_mesh(
            TUBE_MESH,
            wp.array(points, dtype=wp.vec3),
            wp.array(indices.reshape(-1), dtype=wp.int32),
            normals=wp.array(normals, dtype=wp.vec3),
            hidden=True,  # a prototype for the instances, not an object to draw
            backface_culling=False,
        )
        self._tube_mesh_logged = True

    def _smooth(self, name, value, weight=0.1):
        """Exponential moving average of a timing, stored as an attribute."""
        old = getattr(self, name)
        setattr(self, name, value if old is None else old + weight * (value - old))

    def render(self):
        # Finish queued simulation work first, so it is not counted as render time.
        # The GPU runs simulation and drawing one after the other anyway.
        wp.synchronize_device(self.model.device)
        start = time.perf_counter()
        self._render_frame()
        self._smooth("_render_ms", 1.0e3 * (time.perf_counter() - start))

    def _render_frame(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        if self._segment_index is not None and hasattr(self.viewer, "log_instances"):
            if not self._tube_mesh_logged:
                self._log_tube_mesh()
            offsets = getattr(self.viewer, "world_offsets", None)
            wp.launch(
                segment_transforms,
                dim=self._segment_index.shape[0],
                inputs=[
                    self.state_0.body_q,
                    self.model.shape_body,
                    self.model.shape_world,
                    self.model.shape_transform,
                    self._segment_index,
                    offsets if offsets is not None else self._no_offsets,
                    int(offsets is not None),
                ],
                outputs=[self._segment_xforms],
            )
            self.viewer.log_instances(
                "/cable_pile/tubes", TUBE_MESH, self._segment_xforms, self._segment_scales, self._segment_colors, None
            )
        self.viewer.end_frame()

    def _gui_timings(self, ui):
        """Show how fast the simulation and the viewer run, each on its own."""
        if self._sim_ms is not None:
            ui.text(f"Simulation: {1.0e3 / self._sim_ms:6.1f} fps  ({self._sim_ms:5.1f} ms / frame)")
            ui.text(f"  real time x{1.0e3 * self.frame_dt / self._sim_ms:.2f}")
        if self._render_ms is not None:
            ui.text(f"Rendering:  {1.0e3 / self._render_ms:6.1f} fps  ({self._render_ms:5.1f} ms / frame)")
        ui.separator()

    def gui(self, ui):
        self._gui_timings(ui)

        def optional(label, value, fmt="%.4g"):
            """Edit a setting that is derived automatically while it is zero."""
            changed, edited = ui.input_float(f"{label} (0 = auto)", value or 0.0, format=fmt)
            if not changed:
                return value
            return edited if edited > 0.0 else None

        ui.text("Cable pile")
        _, self.num_cables = ui.slider_int("Cables", self.num_cables, 1, MAX_NUM_CABLES)
        _, self.cable_length = ui.slider_float("Length [m]", self.cable_length, 0.2, 5.0)
        _, self.cable_radius = ui.slider_float("Radius [m]", self.cable_radius, 0.001, 0.05, "%.4f")
        max_segments = max(2, int(self.cable_length / (2.0 * self.cable_radius)))
        _, self.segments = ui.slider_int("Segments", min(self.segments, max_segments), 2, min(200, max_segments))
        _, self.max_windings = ui.slider_float("Max windings", self.max_windings, 0.0, 10.0)
        _, self.min_windings = ui.slider_float("Min windings", min(self.min_windings, self.max_windings), 0.0, 10.0)
        self.min_windings = min(self.min_windings, self.max_windings)
        _, self.seed = ui.input_int("Seed", self.seed)

        if ui.tree_node("Release layout"):
            _, index = ui.combo("Layout", LAYOUTS.index(self.layout_name), list(LAYOUTS))
            self.layout_name = LAYOUTS[index]
            if self.layout_name == "stacked":
                _, self.stack_sides = ui.slider_int("Polygon sides", self.stack_sides, 3, 24)
            else:
                _, limit_tilt = ui.checkbox("Lay cables flat", self.max_tilt is not None)
                if limit_tilt:
                    _, self.max_tilt = ui.slider_float("Max tilt [deg]", self.max_tilt or 0.0, 0.0, 90.0)
                else:
                    self.max_tilt = None
            _, self.drop_height = ui.slider_float("Drop height [m]", self.drop_height, self.container_thickness, 5.0)
            _, self.height_range = ui.slider_float("Height range [m]", self.height_range, 0.01, 10.0)
            self.spawn_radius = optional("Spawn radius [m]", self.spawn_radius)
            _, self.terminal_velocity = ui.slider_float("Terminal velocity [m/s]", self.terminal_velocity, 0.0, 30.0)
            ui.tree_pop()

        if ui.tree_node("Cable material"):
            self.cable_mass = optional("Cable mass [kg]", self.cable_mass)
            _, self.youngs_modulus = ui.input_float("Young's modulus [Pa]", self.youngs_modulus, format="%.3g")
            self.youngs_modulus = max(self.youngs_modulus, 1.0)
            self.stretch_rigidity = optional("Stretch rigidity [N]", self.stretch_rigidity)
            self.shear_rigidity = optional("Shear rigidity [N]", self.shear_rigidity)
            self.bend_rigidity = optional("Bend rigidity [N m^2]", self.bend_rigidity)
            self.twist_rigidity = optional("Twist rigidity [N m^2]", self.twist_rigidity)
            _, self.bend_damping_time = ui.slider_float("Bend damping time [s]", self.bend_damping_time, 0.0, 0.5)
            self.twist_damping_time = optional("Twist damping time [s]", self.twist_damping_time)
            ui.tree_pop()

        if ui.tree_node("Contact"):
            _, self.contact_gap = ui.slider_float("Contact gap [m]", self.contact_gap, 0.0, 0.01, "%.4f")
            _, self.friction = ui.slider_float("Friction", self.friction, 0.0, 2.0)
            _, self.contact_stiffness = ui.input_float("Contact stiffness [N/m]", self.contact_stiffness, format="%.3g")
            self.contact_stiffness = max(self.contact_stiffness, 1.0)
            _, self.contact_damping = ui.input_float("Contact damping [N s/m]", self.contact_damping, format="%.3g")
            self.contact_damping = max(self.contact_damping, 0.0)
            _, self.contact_buffer_size = ui.slider_int("Contacts per body", self.contact_buffer_size, 16, 512)
            ui.tree_pop()

        if ui.tree_node("Connectors and container"):
            _, self.connectors = ui.checkbox("Connectors", self.connectors)
            if self.connectors:
                changed, size = ui.input_float3("Connector size [m]", list(self._connector_size()), format="%.4f")
                if changed and min(size) > 0.0:
                    self.connector_size = tuple(size)
                self.connector_mass = optional("Connector mass [kg]", self.connector_mass)
                friction = self.friction if self.connector_friction is None else self.connector_friction
                changed, friction = ui.slider_float("Connector friction", friction, 0.0, 2.0)
                if changed:
                    self.connector_friction = friction
            _, container = ui.checkbox("Container", self.container_size is not None)
            if container:
                _, index = ui.combo(
                    "Container shape", CONTAINER_SHAPES.index(self.container_shape), list(CONTAINER_SHAPES)
                )
                self.container_shape = CONTAINER_SHAPES[index]
                _, self.container_size = ui.slider_float("Container width [m]", self.container_size or 1.0, 0.1, 5.0)
                self.container_height = optional("Container height [m]", self.container_height)
            else:
                self.container_size = None
            ui.tree_pop()

        if ui.tree_node("Simulation"):
            _, self.num_worlds = ui.slider_int("Worlds", self.num_worlds, 1, 64)
            _, self.sim_substeps = ui.slider_int("Substeps", self.sim_substeps, 1, 40)
            _, self.sim_iterations = ui.slider_int("VBD iterations", self.sim_iterations, 1, 40)
            _, index = ui.combo("Broad phase", BROAD_PHASES.index(self.broad_phase), list(BROAD_PHASES))
            self.broad_phase = BROAD_PHASES[index]
            ui.tree_pop()

        if ui.button("Drop new pile"):
            self._respawn_requested = True

    def test_final(self):
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()
        assert np.isfinite(body_q).all(), "Non-finite body transforms"
        assert np.isfinite(body_qd).all(), "Non-finite body velocities"
        z = body_q[:, 2]
        assert z.min() > -self.cable_radius, f"Cable penetrated the ground: min z = {z.min():.4f} m"
        assert z.max() < self.release_top, f"Cable rose above its release height: max z = {z.max():.4f} m"
        # Free fall from the top of the release stack bounds every body's speed.
        max_speed = math.sqrt(2.0 * GRAVITY * self.release_top) + 1.0
        speed = np.linalg.norm(body_qd[:, :3], axis=1).max()
        assert speed < max_speed, f"Cable speed {speed:.3f} m/s exceeds the free-fall bound {max_speed:.3f} m/s"

    @staticmethod
    def create_parser():
        parser = examples.create_parser()
        parser.set_defaults(num_frames=math.ceil(EXAMPLE_DURATION * 60))
        parser.add_argument(
            "--num-cables",
            type=int,
            default=DEFAULT_NUM_CABLES,
            help=f"Number of cables to drop, at most {MAX_NUM_CABLES}.",
        )
        parser.add_argument("--cable-length", type=float, default=DEFAULT_CABLE_LENGTH, help="Cable length [m].")
        parser.add_argument("--segments", type=int, default=DEFAULT_SEGMENTS, help="Capsule segments per cable.")
        parser.add_argument("--cable-radius", type=float, default=DEFAULT_CABLE_RADIUS, help="Cable radius [m].")
        parser.add_argument(
            "--max-windings",
            type=float,
            default=DEFAULT_MAX_WINDINGS,
            help="Each cable is coiled with a random number of turns between --min-windings and this value.",
        )
        parser.add_argument(
            "--min-windings",
            type=float,
            default=0.0,
            help="Fewest turns of a cable's coil; at most --max-windings.",
        )
        parser.add_argument(
            "--winding-variants",
            type=int,
            default=WINDING_VARIANTS,
            help="Number of distinct coil shapes that cables share.",
        )
        parser.add_argument(
            "--packing-fraction",
            type=float,
            default=PILE_PACKING_FRACTION,
            help="Fraction of the default drop zone's volume that the settled cables fill, in (0, 1]. "
            "Sets the default --spawn-radius.",
        )
        parser.add_argument(
            "--min-pitch-diameters",
            type=float,
            default=MIN_PITCH_DIAMETERS,
            help="Smallest distance between adjacent turns of a coil, in cable diameters.",
        )
        parser.add_argument(
            "--drop-height", type=float, default=DEFAULT_DROP_HEIGHT, help="Height of the lowest cable [m]."
        )
        parser.add_argument(
            "--height-range",
            type=float,
            default=DEFAULT_HEIGHT_RANGE,
            help="Cables are released at random heights within this range above the drop height [m]. "
            "The range grows automatically until every cable fits without overlap.",
        )
        parser.add_argument(
            "--spawn-radius",
            type=float,
            default=None,
            help="Radius of the drop zone that cable centers are scattered over [m]. Defaults to 0.2 x cable length, "
            "or wider when the settled pile needs more room.",
        )
        parser.add_argument(
            "--terminal-velocity",
            type=float,
            default=DEFAULT_TERMINAL_VELOCITY,
            help="Fall speed at which air drag balances gravity [m/s]. Set to 0 to disable drag.",
        )
        parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for the pile layout.")
        parser.add_argument("--substeps", type=int, default=10, help="Simulation substeps per rendered frame.")
        parser.add_argument("--vbd-iterations", type=int, default=5, help="VBD iterations per substep.")
        parser.add_argument(
            "--max-tilt",
            type=float,
            default=None,
            help="Largest angle between a cable's axis and the horizontal [deg]. "
            "By default cables are oriented uniformly at random.",
        )
        parser.add_argument(
            "--layout",
            choices=LAYOUTS,
            default="random",
            help="How cables are released: 'random' scatters them at random poses; 'stacked' lays them flat in "
            "layers of two parallel cables on opposite sides of a polygon, each layer turned by one side.",
        )
        parser.add_argument(
            "--stack-sides",
            type=int,
            default=DEFAULT_STACK_SIDES,
            help="Number of sides of the stacked layout's polygon; layers turn by 360 / sides degrees.",
        )
        parser.add_argument(
            "--num-worlds", type=int, default=1, help="Number of independent copies of the pile to simulate."
        )
        parser.add_argument(
            "--render-mode",
            choices=RENDER_MODES,
            default="capsules",
            help="How the viewer draws cables: 'capsules' draws capsule meshes; 'tubes' draws low-polygon "
            "open tubes of the same thickness, which render several times faster for large piles.",
        )
        parser.add_argument(
            "--broad-phase",
            choices=BROAD_PHASES,
            default="sap",
            help="How collision detection finds candidate shape pairs: 'sap' sweeps the shapes sorted along one "
            "axis; 'bvh' queries a bounding volume hierarchy, which is faster for large piles.",
        )

        material = parser.add_argument_group("cable material")
        material.add_argument(
            "--cable-mass",
            type=float,
            default=None,
            help="Mass of each cable [kg]. Defaults to a density of 1000 kg/m^3.",
        )
        material.add_argument(
            "--youngs-modulus",
            type=float,
            default=YOUNGS_MODULUS,
            help="Young's modulus [Pa] that sets every rigidity not given explicitly.",
        )
        material.add_argument(
            "--stretch-rigidity", type=float, default=None, help="Axial rigidity EA [N]. Defaults to E x area."
        )
        material.add_argument(
            "--shear-rigidity", type=float, default=None, help="Shear rigidity [N]. Defaults to the stretch rigidity."
        )
        material.add_argument(
            "--bend-rigidity",
            type=float,
            default=None,
            help="Bending rigidity EI [N*m^2]. Defaults to E x pi x radius^4 / 4.",
        )
        material.add_argument(
            "--twist-rigidity",
            type=float,
            default=None,
            help="Torsional rigidity GJ [N*m^2]. Defaults to the bending rigidity.",
        )
        material.add_argument(
            "--bend-damping-time",
            type=float,
            default=BEND_DAMPING_TIME,
            help="Bend damping as a multiple of bend stiffness [s].",
        )
        material.add_argument(
            "--twist-damping-time",
            type=float,
            default=None,
            help="Twist damping as a multiple of twist stiffness [s]. Defaults to the bend damping time.",
        )

        contact = parser.add_argument_group("contact")
        contact.add_argument(
            "--contact-gap",
            type=float,
            default=0.0,
            help="Distance at which shapes start generating contacts before they touch [m].",
        )
        contact.add_argument(
            "--friction", type=float, default=DEFAULT_FRICTION, help="Friction coefficient of cables and ground."
        )
        contact.add_argument(
            "--contact-stiffness", type=float, default=DEFAULT_CONTACT_STIFFNESS, help="Contact stiffness [N/m]."
        )
        contact.add_argument("--contact-damping", type=float, default=0.0, help="Contact damping [N*s/m].")
        contact.add_argument(
            "--contact-buffer-size",
            type=int,
            default=DEFAULT_CONTACT_BUFFER_SIZE,
            help="Maximum number of contacts the solver keeps per body.",
        )

        scene = parser.add_argument_group("connectors and container")
        scene.add_argument(
            "--connectors", action="store_true", help="Weld a rigid box connector to both ends of every cable."
        )
        scene.add_argument(
            "--connector-size",
            type=float,
            nargs=3,
            default=None,
            metavar=("LENGTH", "WIDTH", "HEIGHT"),
            help="Connector box size [m]. Defaults to 16 x 6 x 6 cable radii.",
        )
        scene.add_argument(
            "--connector-mass", type=float, default=None, help="Mass of each connector [kg]. Defaults to 1000 kg/m^3."
        )
        scene.add_argument(
            "--connector-friction",
            type=float,
            default=None,
            help="Friction coefficient of the connectors. Defaults to --friction.",
        )
        scene.add_argument(
            "--container-size",
            type=float,
            default=None,
            help="Drop the cables into an open container with this inner width [m] (diameter for a cup or bowl). "
            "By default there is no container.",
        )
        scene.add_argument(
            "--container-shape",
            choices=CONTAINER_SHAPES,
            default="box",
            help="Container shape: a square box, a cup with a vertical round wall, or a bowl with a spherical wall.",
        )
        scene.add_argument(
            "--container-thickness",
            type=float,
            default=CONTAINER_THICKNESS,
            help="Thickness of the container's floor and walls [m].",
        )
        scene.add_argument(
            "--container-height",
            type=float,
            default=None,
            help="Wall height of the container [m]. Defaults to a quarter of the width for a box, the width for a cup, "
            "and half the width for a bowl (a hemisphere), which is also its maximum.",
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = examples.init(parser)
    example = Example(viewer, args)
    examples.run(example, args)
