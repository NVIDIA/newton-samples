# Revo3 YCB Tactile Grasp

[Back to Newton Samples](../../../README.md#examples) · [Source](example_revo3_ycb_tactile_grasp.py)

![Newton simulation during the hold phase: a jointed proxy hand closes around the textured YCB apple, with orange markers at the five fingertip pads.](images/preview.png)

The Revo3 right hand closes around one of six objects, squeezes, holds, and releases.
The five fingertip gels are simulated volumes (7,756 nodes and 26,546 tetrahedra),
not animated surface meshes. The authors' Warp FEM/IPC solver computes their deformation,
friction and contact forces using Newton model and state containers. Finger motion is
prescribed; the object stays fixed, as in the original demonstration. This is a
tactile squeeze, not a pick-and-lift task. The preview is frame 44 (hold) from a
Newton OpenGL run. The proxy hand follows the live joint poses; orange spheres mark
the centers of the simulated pads. The apple is rendered from the
[YCB scan (Calli et al., CC BY 4.0)](../../../THIRD_PARTY_NOTICES.md#revo3-ycb-tactile-grasp).

## Run

From the repository root, with an NVIDIA CUDA GPU and Git installed:

```sh
uv sync --locked --dev --python 3.12
uv run --locked -m examples revo3_ycb_tactile_grasp --device cuda:0 --object 013_apple --viewer gl
```

Add `--proxy-hand` for the view shown in the preview. Without it the viewer
displays the detailed hand links and deforming gel surfaces. Both views use the
same simulation and object scan; only the hand's display geometry changes.

On a remote Linux machine, run and validate a complete grasp without opening a window:

```sh
uv run --locked -m examples revo3_ycb_tactile_grasp \
  --device cuda:0 --object 013_apple --viewer null --num-frames 81 --test
```

To save the animation instead, change `--viewer null` to `--viewer usd` and give it a filename:

```sh
uv run --locked -m examples revo3_ycb_tactile_grasp \
  --device cuda:0 --object 025_mug --viewer usd --num-frames 81 --test --output-path revo3-mug.usd
```

The USD contains animated hand links, deforming gel surfaces, the fixed scan and a
`GraspView` camera. The scan references the original `texture_map.png` on disk;
when moving the USD to another computer, also collect or repath that texture.
Newton uses its own lighting and hand materials. The authors' separate path-traced
Isaac Sim render used a textured silver-hand USD not included in their public checkout.

## Choose an object

Pass a different `--object` value to use its matching scan, collision mesh and grasp plan:

- `013_apple`, `017_orange`, `011_banana`
- `005_tomato_soup_can`, `025_mug`, `006_mustard_bottle`

The mug uses the authors' shallower closure. On the mustard bottle only thumb, index
and middle finger should make contact; the ring and little fingers intentionally stop short.

## Where the original assets come from

The first run fetches the [pinned upstream checkout](https://github.com/DavidLXu/revo3-ycb-tactile-grasp/tree/cf555642878f3e4b0c7864fde86a3fd547f01c84)
into the Newton user cache; set `NEWTON_CACHE_PATH` to choose its parent directory.
Subsequent runs use the same checkout offline. No Isaac Sim, browser server, asset
conversion, or separate installation of the upstream Python project is required.
The first CUDA run also compiles the solver kernels.

If you already have the original repository locally, append
`--original-assets ../revo3-ycb-tactile-grasp` to a run command, or set
`REVO3_GRASP_SOURCE` to its path. Use revision `cf555642878f3e4b0c7864fde86a3fd547f01c84`:
the plans, meshes and solver are used together. There is no procedural substitute.

## Validation

The scripted run takes 81 steps at 30 Hz: 24 approach, 18 squeeze, 18 hold, 15
release and 6 rest. The interactive viewer shows live pad forces in newtons;
`--test` checks that the planned contacts sustained a load and unloaded at rest,
then prints the five peak forces. Allow all 81 frames when using `--test`.

```sh
uv run --locked pytest examples/multiphysics/revo3_ycb_tactile_grasp/tests --require-cuda --sample-time-budget 180
```

CPU tests cover trajectory generation, force validation and USD mesh export. The
CUDA regression runs a complete apple grasp, checks the fixed object pose, solver
convergence and element volume on every frame, then checks the measured pad forces.

## Credits

Original demonstration by **Lixin Xu and Ke Zhang**:
[project](https://github.com/DavidLXu/revo3-ycb-tactile-grasp) and
[NewtonRepoCollection demo 02](https://github.com/XiangXiao128/NewtonRepoCollection/tree/main/demos_newton/demo02).
The right hand and gels come from their Revo3 assets; the scanned objects are from
YCB (Calli et al.). See [third-party notices](../../../THIRD_PARTY_NOTICES.md#revo3-ycb-tactile-grasp).
