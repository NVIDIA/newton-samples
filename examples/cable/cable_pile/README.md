# Cable Pile

[Back to Newton Samples](../../../README.md#examples) ·
[Source](example_cable_pile.py)

![Coiled cables falling onto a tangled pile of cables](images/preview.jpg)

A configurable number of VBD cables fall from the sky, collide with each other,
and settle into a tangled pile on the ground. Each cable is authored as a helix
with a random number of windings and coil radius, rotated to a random
orientation, and released from a random height above a shared drop zone. Piles
of up to 2048 cables are supported.

## Run

After completing the repository's [setup](../../../README.md#quickstart), drop
the default pile of 24 cables:

```bash
uv run -m examples cable_pile --viewer gl
```

Set the number of cables, their length, their segmentation, and their
thickness:

```bash
uv run -m examples cable_pile --num-cables 200 --cable-length 2.5 --segments 60 --cable-radius 0.02
uv run -m examples cable_pile --help
```

The same settings are available in the viewer's side panel; **Drop new pile**
rebuilds the scene with the current values.

## Configuration

| Option | Description | Default |
| --- | --- | --- |
| `--num-cables` | Number of cables to drop, at most 2048. | `24` |
| `--cable-length` | Length of each cable in meters. | `1.5` |
| `--segments` | Capsule segments per cable, at most `cable length / (2 x cable radius)`. | `40` |
| `--cable-radius` | Cable radius in meters. Sets the cable's mass and stiffness as well as its thickness. | `0.012` |
| `--min-windings` | Fewest turns of a cable's coil; at most `--max-windings`. | `0` |
| `--max-windings` | Each cable is coiled with a random number of turns between `--min-windings` and this value. | `3` |
| `--winding-variants` | Number of distinct coil shapes that cables share. | `32` |
| `--packing-fraction` | Fraction of the default drop zone's volume that the settled cables fill, in (0, 1]. Sets the default `--spawn-radius`. | `0.15` |
| `--min-pitch-diameters` | Smallest distance between adjacent turns of a coil, in cable diameters. | `3` |
| `--drop-height` | Height of the lowest cable in meters. | `1` |
| `--height-range` | Cables are released at random heights within this range above the drop height, in meters. The range grows automatically until every cable fits. | `4` |
| `--spawn-radius` | Radius of the drop zone that cable centers are scattered over, in meters. | `0.2 x cable length`, or wider for large piles |
| `--terminal-velocity` | Fall speed at which air drag balances gravity, in meters per second. `0` disables drag. | `12` |
| `--seed` | Random seed for the pile layout. | `0` |
| `--substeps` | Simulation substeps per frame. | `10` |
| `--vbd-iterations` | VBD iterations per substep. | `5` |
| `--layout` | How cables are released: `random` or `stacked` (see [Release layouts](#release-layouts)). | `random` |
| `--stack-sides` | Number of sides of the stacked layout's polygon. | `10` |
| `--max-tilt` | Largest angle between a cable's axis and the horizontal in the random layout, in degrees. | uniformly random orientation |
| `--num-worlds` | Number of independent copies of the pile to simulate. | `1` |
| `--render-mode` | How the viewer draws cables: `capsules` or `tubes` (8-sided open tubes of the same thickness; about 6x faster per frame at 1000 cables). | `capsules` |
| `--broad-phase` | How collision detection finds candidate shape pairs: `sap` or `bvh` (see [Broad phase](#broad-phase)). | `sap` |

Cable material. Rigidities are per unit length, so they do not depend on
`--segments`; per-joint stiffness is the rigidity divided by the segment length.

| Option | Description | Default |
| --- | --- | --- |
| `--cable-mass` | Mass of each cable in kilograms. | density of 1000 kg/m³ |
| `--youngs-modulus` | Young's modulus in pascals; sets every rigidity not given explicitly. | `3e7` |
| `--stretch-rigidity` | Axial rigidity EA in newtons. | `E x area` |
| `--shear-rigidity` | Shear rigidity in newtons. | stretch rigidity |
| `--bend-rigidity` | Bending rigidity EI in N·m². | `E x pi x radius^4 / 4` |
| `--twist-rigidity` | Torsional rigidity GJ in N·m². | bending rigidity |
| `--bend-damping-time` | Bend damping as a multiple of bend stiffness, in seconds. | `0.1` |
| `--twist-damping-time` | Twist damping as a multiple of twist stiffness, in seconds. | bend damping time |

Contact:

| Option | Description | Default |
| --- | --- | --- |
| `--contact-gap` | Distance at which shapes start generating contacts before they touch, in meters. | `0` |
| `--friction` | Friction coefficient of cables, ground, and container. | `0.8` |
| `--contact-stiffness` | Contact stiffness in N/m. | `1e5` |
| `--contact-damping` | Contact damping in N·s/m. | `0` |
| `--contact-buffer-size` | Maximum number of contacts the solver keeps per body. | `64` |

Connectors and container:

| Option | Description | Default |
| --- | --- | --- |
| `--connectors` | Weld a rigid box connector to both ends of every cable. | off |
| `--connector-size` | Connector length, width, and height in meters. | `16 x 6 x 6` cable radii |
| `--connector-mass` | Mass of each connector in kilograms. | density of 1000 kg/m³ |
| `--connector-friction` | Friction coefficient of the connectors. | `--friction` |
| `--container-size` | Drop the cables into an open container with this inner width, in meters (the diameter for a cup or bowl). | no container |
| `--container-shape` | `box` is a square box, `cup` has a vertical round wall, and `bowl` has a spherical wall. | `box` |
| `--container-thickness` | Thickness of the container's floor and walls in meters. | `0.02` |
| `--container-height` | Wall height of the container in meters. A bowl's height is at most half its width. | a quarter of the width for a box, the width for a cup, half the width for a bowl |

The runner follows Newton's example command-line conventions. Common options
include:

| Option | Description |
| --- | --- |
| `--viewer gl` | Open the interactive OpenGL viewer (default). |
| `--viewer null` | Run without rendering. |
| `--device cuda:0` | Select the compute device. |
| `--num-frames <count>` | Set the number of simulation frames. |
| `--test` | Run the sample's built-in validation checks. |
| `--help` | List all runner and sample-specific options. |

### Example launches

A large pile of tangled cables:

```bash
uv run -m examples cable_pile --num-cables 500
```

A flat layered stack in an open box:

```bash
uv run -m examples cable_pile --num-cables 60 --layout stacked --stack-sides 12 --container-size 1.0
```

Long, heavily coiled cables with connectors in a bowl:

```bash
uv run -m examples cable_pile --num-cables 150 --cable-length 2 --max-windings 6 --min-windings 2 --max-tilt 15 --connectors --container-size 1.5 --container-shape bowl
```

Short cables with connectors in four worlds:

```bash
uv run -m examples cable_pile --num-cables 20 --cable-length 0.5 --connectors --container-size 0.8 --num-worlds 4
```

### Release layouts

`--layout random` (the default) gives each cable a random point of the drop
zone, a random orientation, and a random height. A pose that would overlap a
cable placed earlier is drawn again, and the height range grows on every
rejection, so large piles are released from a tall column. Air drag limits the
fall speed of cables released from the top of the column.

`--layout stacked` lays the cables flat in layers of two parallel cables on
opposite sides of a regular polygon. `--stack-sides` sets the number of sides,
so each layer is turned by `360 / sides` degrees relative to the one below, and
`--spawn-radius` is the distance from the center to each cable. The layers are
spread evenly over `--height-range`, or stacked as closely as they fit if that
is taller. The poses do not depend on `--seed`.

### Cable model

Cables use Newton's `Rod` API and the VBD solver with compliant ALM contacts.
They are modeled as solid elastic rods: per-joint stretch and bend stiffness
follow from the radius and the segment length, so changing `--segments` refines
a cable without changing how stiff it is, while a thicker cable is heavier and
stiffer. The coiled shape is each cable's rest shape, so cables with more
windings stay curled in the pile. Collision detection runs every substep, and
the frame is captured as a CUDA graph on CUDA devices.

A cable that is too short or too coarsely segmented for its sampled winding
count gets fewer turns. `--segments` may not exceed
`cable length / (2 x cable radius)`: a segment must be at least as long as the
cable diameter, or segments two apart on the same cable would overlap. Piles with more cables than `--winding-variants`
reuse that many random coil shapes, each instanced at its own random pose.

### Broad phase

`--broad-phase` selects how collision detection finds the pairs of shapes that
may touch. Both choices find the same pairs, so the choice only changes the
speed.

- `sap` (the default) is Newton's sweep and prune. It sorts the shapes along
  one fixed axis and tests every pair whose intervals overlap on that axis. In
  a dense pile most of those pairs are far apart on the other two axes: a
  settled pile of 1000 cables tests about 390 pairs for each pair it keeps.
- `bvh` rebuilds a bounding volume hierarchy of the shapes
  ([`warp.Bvh`](https://nvidia.github.io/warp/)) every substep and queries it
  with each shape's bounding box. The rebuild has a fixed cost, so `bvh` is
  slower for small piles and faster for large ones.

Time of one frame (10 substeps) of a settled pile with default settings on an
NVIDIA RTX 6000 Ada:

| Cables | Segments | `sap` | `bvh` |
| --- | --- | --- | --- |
| 24 | 960 | 5.4 ms | 6.9 ms |
| 100 | 4,000 | 6.7 ms | 8.9 ms |
| 200 | 8,000 | 8.8 ms | 9.6 ms |
| 500 | 20,000 | 16.8 ms | 12.6 ms |
| 1000 | 40,000 | 52.4 ms | 16.5 ms |

The BVH broad phase is in [`broad_phase_bvh.py`](broad_phase_bvh.py).
`newton.CollisionPipeline` has no option for a custom broad phase, so the
example builds the pipeline with sweep and prune and then replaces its broad
phase. The BVH broad phase does not support speculative contacts.

## Validation

Run the default drop headlessly with the sample's built-in checks:

```bash
uv run -m examples cable_pile --viewer null --test
```

The default run lasts 600 frames at 60 simulation frames per second. Validation
checks for finite body state and verifies that no cable penetrates the ground,
rises above its release height, or exceeds the free-fall speed bound.

CPU tests cover the pile layout: cable count, length, and segmentation; random
heights, orientations, and windings; reproducibility by seed; coil shape
options; overlap-free release poses for thin and thick cables; flat-laid
cables; connector clearance; the stacked layout's polygon layers; invalid
configuration; and that the BVH broad phase finds the same shape pairs as sweep
and prune in several worlds. CUDA regression tests drop a pile with each broad
phase and check that it settles into
a single heap with inextensible cables, rebuild the scene with new settings,
check how thickness sets mass and stiffness, check that drag limits the fall
speed, build the 2048-cable maximum, drop cables into cup and bowl containers,
and drop cables with connectors into a box in several worlds with explicit
mass, rigidities, and contact settings. Run the regression tests from the repository root:

```bash
uv sync --locked --dev
uv run --locked pytest -m "not cuda"
uv run --locked pytest -m cuda --require-cuda
```
