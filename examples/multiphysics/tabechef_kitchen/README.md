# TabeChef Kitchen: Franka OpenBox

[Back to Newton Samples](../../../README.md#examples) · [Source](example_tabechef_kitchen.py)

![A Franka FR3 grips the rim of a teal kitchen box and swings its lid open on a countertop.](images/preview.png)

The FR3 opens a passive lid as in [TabeChef OpenBox](https://github.com/TabeChef/TabeChef/blob/d16c749500a071e7f43db6ad4172310e138346f7/runtime/skills/open_box.py):
one finger opens a gap, then both fingers regrasp at a different point and lift.
Only the arm and fingers are driven; measured contact forces determine when the arm can move on.

## Run

After [setup](../../../README.md#quickstart), run from the repository root:

```sh
uv run --locked -m examples tabechef_kitchen
uv run --locked -m examples tabechef_kitchen --viewer null --test
```

Newton downloads and caches the pinned [FR3 and RoboCasa kitchen assets](../../../THIRD_PARTY_NOTICES.md#tabechef-kitchen-tasks)
on first use. No TabeChef checkout is required. CUDA is preferred; use `--device cpu` for CPU.
For a remote session, forward port 8080 and run:

```sh
uv run --locked --with 'viser>=1.1.1' -m examples tabechef_kitchen --viewer viser
```

## Validation

`--test` runs 450 frames and checks for a loaded 6.5° handoff, release, and
two-finger regrasp, in order, followed by a supported opening of at least 131.5°.
The tests also verify that the lid cannot open without finger contact:

```sh
uv run --locked pytest examples/multiphysics/tabechef_kitchen/tests
```

## Optional modes

For just the initial Cartesian probe, use `--handoff-only --num-frames 120`.
It uses a procedural probe unless you supply the authors' box and finger via
`--original-assets /path/to/TabeChef` or `TABECHEF_SOURCE`.

`collect --list` lists all six upstream tasks without an installation. To run one,
follow the [pinned TabeChef setup](https://github.com/TabeChef/TabeChef/blob/d16c749500a071e7f43db6ad4172310e138346f7/README.md#install)
in a separate Linux environment, then run:

```sh
uv run --locked -m examples tabechef_kitchen collect --list
uv run --locked -m examples tabechef_kitchen collect pour_tea --seed 0 --original-assets /path/to/TabeChef
```

Only native tasks that use cuRobo on `sm_120` need the [Blackwell planner helper](prepare_blackwell.sh).
