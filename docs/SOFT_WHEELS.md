# Attached soft wheels

Racetral has a dedicated attached-wheel adapter for driven, deformable tires.
It is a physics primitive, not a complete vehicle controller. The adapter keeps
the rigid carrier for mass, inertia, torque, and revolute joints, while a coarse
radial `SoftBody` supplies the tire's contact surface and deformation.

## Architecture

The implementation is centered in `crates/physics/src/deformation/wheel.rs`:

- `SoftBody::attach_wheel` centers and scales the source tire mesh to a rigid
  cylinder carrier, then replaces the automatic layout with `radial_segments`
  tread samples in each of `width_rows` axial rows. The default is 32 x 3 = 96
  particles per tire.
- The carrier owns the rigid mass and inertia. Tire particle velocities are
  relative deformation velocities; rigid translation and rotation are
  transported explicitly with the carrier instead of integrating the tire a
  second time.
- The world runs attached tires inside its rigid substep loop. The carrier's
  ordinary rigid collision shape is disabled, including when a direct Rust
  caller forgets to set the flag. Dynamic contact obstacles receive equal and
  opposite impulses. Ordinary soft models retain the one-way rigid-obstacle
  behavior described in [PHYSICS.md](PHYSICS.md).
- Existing `SoftBody` vertex bindings drive the full render mesh. A separate
  `visual_shape` on a rigid spawn can draw a small rigid rim inside the larger
  deformable tire without making the rim a second physics body.

The three existing deformation variants share the wheel contact and transport
code but use different elastic solvers:

| Variant | Wheel-specific elastic path |
| --- | --- |
| `vbd_mesh` | Bounded local distance/edge updates inspired by VBD. |
| `particle_xpbd` | Surface-biased particle distance constraints with an XPBD-style multiplier recurrence. |
| `shape_matching` | A cheap 2D radial shape fit for each axial row, followed by bounded distance constraints. This avoids a general 3D polar decomposition for every row and iteration. |

Radial springs, rest-shape recovery, damping, and a maximum deflection limit
keep the tread bounded. A zero `max_deflection_ratio` keeps the tread at its
rest shape, and the radial layout must fit `DeformationSettings::max_particles`.
Contact candidates use an expanded carrier AABB and
particle motion sweeps. Contacts with the same obstacle and similar normals are
combined into patches; the resultant is evaluated at the tire midplane so a
wide patch does not invent roll or yaw. Normal response combines a compliant
spring/damper with a fast-impact non-penetration impulse. Friction uses the full
rotational surface velocity. Positional contact correction primarily moves the
tread, not the carrier, and does not add artificial elastic recoil velocity.

The adapter uses the world's rigid substep count. The supplied scenarios use
`settings.substeps: 1`; the generic soft-body `substeps` setting is not a second
attached-wheel integration loop.

## Harness commands and regressions

The headless API supports:

- `spawn` with `visual_shape` for the rim/presentation shape and
  `body.collision_enabled` for rigid collision filtering.
- `spawn_model` followed by `attach_soft_wheel`, with `SoftWheelSettings` for
  tread resolution, contact skin, deflection limit, recovery, spring/damper,
  compliance, and positional correction.
- `add_revolute_joint` and per-step `torques` on the carrier.
- `follow_camera` for a body-relative side/follow view.
- `benchmark_soft_wheel` for repeatable multi-instance direct solver timings.
- Snapshots with wheel metadata, including the carrier ID, radius, width, rim
  radius, and effective wheel settings.

The built-in menu IDs are `soft-cylinder-rolling`, `soft-car`,
`soft-dragster`, and `soft-heavy`. Their JSON definitions are in
`scenarios/tests/`. For example, run one through the menu API with:

```bash
cargo build --release
printf '%s\n' '{"commands":[{"type":"run_test","id":"soft-car"}]}' \
  | target/release/racetral --no-render --scenario -
```

`crates/physics/tests/soft_wheel.rs` covers a dropping/rolling tire, rear-torque
wheelspin, huge torque on a slippery floor, a super-heavy chassis with roughly
half-radius compression, two-way dynamic-obstacle reaction, a zero deflection
limit, and all three variants in the rolling/car and dragster cases.
`tests/headless_smoke.rs` runs all four menu entries and checks
completion and finite tire state.

Run the focused checks with:

```bash
cargo test -p racetral-physics --test soft_wheel
cargo test --test headless_smoke soft_wheel_menu_tests_run_to_completion
python3 -m unittest discover -s tools -p 'test_*.py'
```

## Visual scenarios and videos

The annular tire asset can be regenerated with Blender (the generator uses the
engine's local-Y axle convention):

```bash
blender -b --factory-startup --python-exit-code 1 \
  --python tools/modeling/make_soft_wheel.py
```

`tools/soft_wheel_scenarios.py` generates deterministic scenes and
`tools/soft_wheel_videos.py` captures them through the in-engine screenshot API.
FFmpeg only assembles the captured PNG sequence; it does not synthesize or
interpolate physics motion.

### Drop and 30-degree ramp/cliff

The wheel starts at `[-3, 4, 0]`, with radius 0.8, half-width 0.4, mass 80, and
220 N·m torque from the beginning. It drops onto the floor, drives up a 30-degree
ramp, rolls over the vertical edge, and falls to the lower floor. The scenario
uses five axial rows, contact stiffness 700, and a 600-tick fixed-step run.
The follow camera is a side view with a slight elevation so the contact patch
and cliff are visible.

### High-torque bumpy terrain

The second scene uses a radius-0.65, half-width-0.3 wheel with 500 N·m torque on
low-friction (0.12) floor and twelve paired inclined-box spikes. It starts at
rest and runs for 720 ticks. This exercises repeated contact-patch changes and
large spin without requiring a special terrain renderer.

Build the release binary and capture all six variant/scenario combinations:

```bash
cargo build --release
python3 tools/soft_wheel_videos.py \
  --binary target/release/racetral \
  --stride 4 --fps 15 --width 800 --height 450 \
  --output artifacts/soft_wheels/final_videos
```

On a machine where local inference occupies the GPU, run the same command as a
single blocking job through `~/Projects/basalt-unload/basalt-gpu`; do not
background that wrapper while inference is active.

The final artifacts are:

```text
artifacts/soft_wheels/final_videos/drop_ramp/<variant>/video.mp4
artifacts/soft_wheels/final_videos/bumpy/<variant>/video.mp4
artifacts/soft_wheels/final_videos/drop_ramp/comparison.mp4
artifacts/soft_wheels/final_videos/bumpy/comparison.mp4
```

`<variant>` is `vbd_mesh`, `particle_xpbd`, or `shape_matching`. Individual
clips are 800 x 450 at 15 fps (11 seconds for the ramp and 13 seconds for the
spikes). Comparisons are aligned three-way 2400 x 450 clips with variant labels.
Each run directory also contains its generated `scenario.json`, `process.log`,
source `frames/`, dense `snapshots/`, `metadata.json`, and FFprobe results in the
manifest. Physics-only validation without rendering is available with
`--physics-only --output artifacts/soft_wheels/final_physics`.

## Optimization benchmarks

The final raw results are `artifacts/soft_wheels/benchmark.json` (solver-only)
and `artifacts/soft_wheels/benchmark-render.json` (physics plus tire/rim
rendering). Both contain 24 results: three variants x eight wheel counts.

Measurements below are from the release binary in this development container
(Intel Core Ultra 9 275HX, NVIDIA GeForce RTX 5070 Ti Laptop GPU). They are
hardware-specific and are not a guarantee for another machine or a full game
scene.

### Solver-only direct sweep

The direct command is:

```bash
python3 tools/benchmark_soft_wheels.py \
  --binary target/release/racetral --ticks 60 \
  --output artifacts/soft_wheels/benchmark.json
```

It uses a fresh world per run, a grid with 3-unit spacing, radius 0.5,
half-width 0.25, mass 20, 32 x 3 radial particles, and 60 fixed steps at 120 Hz
with `--no-render`. The grid wheels start unpowered; this isolates solver and
contact cost rather than a full dragster torque workload. Values are median /
p95 milliseconds per `World::step`; all 60 steps are included. Maximum step
times and wall times remain in the JSON.

| Wheels | VBD median / p95 (ms) | XPBD median / p95 (ms) | Shape matching median / p95 (ms) |
|---:|---:|---:|---:|
| 1 | 0.09 / 0.10 | 0.09 / 0.10 | 0.12 / 0.12 |
| 4 | 0.37 / 0.38 | 0.38 / 0.38 | 0.49 / 0.49 |
| 8 | 0.74 / 0.75 | 0.75 / 0.76 | 0.96 / 0.97 |
| 16 | 1.22 / 1.50 | 1.18 / 1.43 | 1.51 / 1.86 |
| 32 | 2.38 / 2.41 | 2.37 / 2.51 | 3.16 / 3.27 |
| 64 | 4.80 / 4.83 | 4.72 / 4.83 | 6.05 / 6.11 |
| 128 | 9.61 / 9.67 | 9.88 / 10.10 | 12.56 / 12.65 |
| 256 | 19.44 / 19.61 | 19.89 / 20.32 | 25.63 / 25.82 |

### Rendered offscreen sweep

The rendered command is:

```bash
python3 tools/benchmark_soft_wheels_rendered.py \
  --binary target/release/racetral --frames 40 \
  --output artifacts/soft_wheels/benchmark-render.json
```

It renders a 640 x 360 offscreen grid with all wheels in view, measures 40
pumped frames, and discards the first five intervals (34 measured intervals).
Values are median / p95 milliseconds per pumped frame, including physics and
tire/rim rendering. The JSON also contains maximum frame time and median
uncapped headless FPS. That FPS is not a vsync-capped gameplay FPS measurement.

| Wheels | VBD median / p95 (ms) | XPBD median / p95 (ms) | Shape matching median / p95 (ms) |
|---:|---:|---:|---:|
| 1 | 2.14 / 2.95 | 2.02 / 2.85 | 2.07 / 3.69 |
| 4 | 2.07 / 3.67 | 2.54 / 3.72 | 2.61 / 4.18 |
| 8 | 2.66 / 4.02 | 2.48 / 3.93 | 3.22 / 4.62 |
| 16 | 3.12 / 4.71 | 3.47 / 4.51 | 3.44 / 4.86 |
| 32 | 4.11 / 5.47 | 4.33 / 5.28 | 5.14 / 6.11 |
| 64 | 7.25 / 8.38 | 7.38 / 8.32 | 9.71 / 11.41 |
| 128 | 14.47 / 16.19 | 14.41 / 16.62 | 19.53 / 21.67 |
| 256 | 27.72 / 30.72 | 28.32 / 31.19 | 36.00 / 38.49 |

As a conservative p95 screening on this setup, all three variants fit the
60 Hz budget (16.67 ms) at 64 wheels and the 120 Hz budget (8.33 ms) at 32
wheels. At 128 wheels, `shape_matching` exceeds the 60 Hz p95 budget; at 64
wheels, `vbd_mesh` and `shape_matching` exceed the 120 Hz p95 budget (`particle_xpbd`
is borderline at about 8.32 ms). These are screening results for this isolated
benchmark, not a claim that the complete game will hold those rates; rendering,
UI, other vehicles, and windowed presentation can add substantial work.

## Limitations and next work

- The tread is intentionally coarse and mostly radial. It does not provide
  full 3D tire self-collision, detailed sidewall contact, or a complete
  soft-body damage model.
- Attached wheels skip the generic soft-soft pass. Point contacts can miss
  triangle interiors, and curved/cylinder contacts remain discrete
  approximations; there is no general soft-body continuous collision solver.
- Positional correction and the deflection clamp are stability safeguards, not
  a substitute for a fully compliant contact formulation. Extreme impacts can
  still produce visible approximation artifacts.
- The carrier is not a suspension or steering system. Wheels do not detach or
  suffer scripted engine/HP damage in this adapter. The adapter excludes direct
  joint-connected bodies from its tire obstacle list to avoid self-contact;
  this is not a complete collision-filtering system for jointed assemblies.
- VBD, XPBD, and shape matching remain approximations, not complete AVBD or
  AGIPC implementations. The cheap radial shape match is wheel-specific and
  should not be mistaken for the general 3D shape-matching solver.
- The benchmarks isolate attached wheels and start the grid unpowered. A full
  vehicle benchmark with driven wheels, suspension, chassis contacts, terrain,
  and rendering is still needed before using these numbers as a gameplay
  performance target.
