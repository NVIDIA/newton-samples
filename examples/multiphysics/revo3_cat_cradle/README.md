# Revo3 Cat's Cradle

![Single-hand star at the end of the forward motion](images/preview.png)

The Revo3 left hand forms a star with a closed rope loop and reverses the
motion. The 21 joints follow recorded commands, including the little-finger
pickup correction. Newton XPBD solves the rope using dynamic particles,
stretch and bend springs, fingertip contact, friction and self-contact. An
ideal active take-up controller adjusts spring rest lengths from strain.
The rope slides freely around the fingers. The viewer shows the collision
proxies and the simulated strand.

## Run

From the repository root:

```sh
uv run --locked -m examples revo3_cat_cradle --device cpu
uv run --locked -m examples revo3_cat_cradle --viewer null --device cpu --test
```

The first run downloads a checksum-verified left-hand URDF from BrainCo.
For offline use, pass `--urdf /path/to/revo3_left.urdf`. The model cache
uses `NEWTON_CACHE_PATH` or `~/.cache/newton`. The single-hand forward
and inverse joint recordings are included with the sample.

## What to look for

Watch the little finger move under the strand between the middle finger and
thumb, make contact, then lift it while the thumb delivers the strand.
The 11.5-second forward recording and the 12-second inverse recording each
run in eight simulated seconds. The inverse motion inherits the forward rope
positions, velocities and controlled rest lengths. The final pose is held
for another two seconds. Each 30 Hz frame uses 96 XPBD substeps with
32 iterations. This reference configuration prioritizes contact accuracy.
A full CPU cycle can take several wall-clock minutes.

The full-run check follows material particle IDs on the target strand,
measures their distance to the little fingertip during the pickup window,
and requires a median lift above 25 mm. It checks maximum edge stretch
against the current controlled rest lengths, then compares projected strand
crossings across the palm at the forward turn and after the return. The end
state must also keep the rope within 1 mm of a contact surface on each finger.

## Sources

Adapted from Lixin Xu's [Revo3 Newton Cat's Cradle](https://github.com/DavidLXu/Revo3-Newton-CatCradle/tree/b93f0ad2e1c8e78d12ec3fb2acb699bef014bff0).
The simulation uses BrainCo's pinned kinematic description. Source revisions
and attributions appear in the [third-party notices](../../../THIRD_PARTY_NOTICES.md).

## Short physics regression

```sh
uv run --locked pytest examples/multiphysics/revo3_cat_cradle/tests
```

The short test resumes at frame 89 and simulates through frame 108 on each
available device. Its fixture contains the rope positions, velocities and
controlled rest lengths after 89 default CPU steps under Newton 1.7.0. All
subsequent motion and contact are recomputed. The interactive example and
the full-run check always start with the initial unmanipulated loop.
