# Physics engine status

This is a rigid-body and constraint stage with an early, renderer-independent
soft-body deformation implementation, not a complete vehicle physics
implementation.

## Current features

### Rigid bodies and constraints

- Fixed-step, renderer-independent `World` with stable body IDs.
- Static and dynamic boxes, spheres, capsules, and cylinders (local Y axis).
- Mass-derived inverse mass and local inverse inertia.
- Gravity, linear/angular damping, friction, restitution, and initial velocities.
- Deterministic spatial-hash broad phase with a separate large-AABB path and
  analytic sphere contacts, SAT/face-clipped box contacts, support-feature
  cylinder/box manifolds, segment-based curved contacts, and sampled
  capsule/box contacts.
- Sequential impulses with accumulated normal and Coulomb friction impulses.
- Rigid revolute joints with fixed anchors, aligned axle axes, and free spin
  around the axle. Joint correction is solved together with contacts.
- Queued world-space torque, integrated over the substeps of one fixed step;
  equal-and-opposite torques can be queued on two bodies for a motor reaction.
- Restitution gated below impact speed to avoid resting jitter.
- Positional correction with a contact slop and motion-adaptive substeps.

### Soft-body deformation

- `World` owns renderer-independent `SoftBody` instances with stable
  `SoftBodyId`s. A fixed-step caller still drives simulation through
  `World::step`; no Bevy, window, asset, or render-target type is required by
  the physics crate.
- Three selectable `DeformationVariant`s:
  - `vbd_mesh`: an AVBD-inspired local tetrahedral vertex-block/edge solver with
    bounded Gauss–Seidel updates and multiplier-based positional contacts.
  - `particle_xpbd`: an XPBD-style particle distance-constraint solver with
    dimensionless compliance, intended especially for surfaces, sheets, and
    open assets.
  - `shape_matching`: rigid rotation/translation goals fitted to global and
    local particle clusters, with bounded corrections and affine transport of
    approximate vertex bindings.
- Automatic physical-spacing particle layouts. Closed meshes receive interior
  and surface samples; open meshes use surface samples. A triangle BVH supports
  layout queries, and a spatial particle grid bounds binding searches. The
  layout is intended to be independent of source tessellation, subject to
  floating-point behavior and `max_particles`.
- Automatic normalized affine/barycentric bindings over at most four nearby
  particles for render and collision vertices, with inverse-distance/affine
  fallbacks for vertices outside the local particle span.
- The full source/render mesh is preserved for rendering, with source/UV vertex
  mappings retained by the presentation layer. A deterministic physical-grid
  collision LOD is generated separately for dense meshes. When binding contacts
  are enabled, every vertex in the actual collision LOD is visited by that
  contact pass; the render mesh is never decimated.
- Rigid-body contact projection and friction, plus a separate approximate
  particle-based soft–soft pair pass between different soft bodies.
- Static soft bodies are pinned (zero inverse mass), while explicit crush,
  affine-scale, and reset authoring commands remain available for deterministic
  scenes.
- Harness support for synchronous GLB import/model spawning, radial crush,
  affine scale, reset, and repeatable deformation benchmarks.
- Velocity is integrated from forces before positional constraint and contact
  projections. Those projections update particles, bindings, and both meshes
  without feeding artificial elastic recoil velocity back into the simulation;
  contact response still removes relative normal velocity instead of bouncing.

## Deliberate boundaries and approximations

- **AVBD and AGIPC are not fully implemented.** `vbd_mesh` is AVBD-inspired, not
  AVBD's complete line-search/block solver; it does not use a logarithmic volume
  term or a hard inverted-volume/minimum-volume constraint. AGIPC solver
  acceleration is a future work item and is not implemented here.
- **Ordinary soft-body contacts are one-way.** Even a dynamic rigid body is an
  immutable input to `SoftBody::step`; its velocity can participate in contact
  friction, but the contact does not apply a reaction impulse to that rigid
  body. Attached soft wheels are the exception: `World` supplies their mutable
  carrier and applies equal-and-opposite impulses to dynamic contact obstacles.
- **There is no self-collision within one soft body.** The separate soft–soft
  pass is between different ordinary `SoftBody` instances and is only an
  approximate particle-separation pass. Attached wheels skip this pass; it is
  not intra-body self-collision or full surface contact.
- **Collision LOD and point contacts are approximations.** The collision LOD can
  remove small details, and point contacts can miss triangle interiors. Box and
  sphere sweeps reduce some tunnelling, but capsule/cylinder contacts remain
  discrete approximations and there is no general soft-body continuous
  collision solver.
- **Rendered FPS is a separate measurement.** `benchmark_deformation` reports
  physics-step timings, and `--no-render` reports simulation/update-loop work.
  Neither is rendered FPS. Use the Python driver's rendered mode for offscreen
  rendered frame intervals, and measure windowed FPS separately if that is the
  target metric.

The physics crate still does not implement a complete vehicle, suspension,
automatic collision filtering for jointed assemblies in the ordinary rigid
solver, terrain meshes, sleeping, or a complete swept continuous-collision
solver. The attached-wheel adapter excludes direct joint-connected obstacles
from its tire contacts, but that is not a complete assembly-filtering system.
Capsule/box collision uses a bounded
union-of-spheres approximation, capsule inertia is approximated by a bounding
box, and capsule/capsule currently has a single-point manifold (parallel capsule
manifolds need more work). These are documented starting points, not claims of
production accuracy.

Cylinder/box contacts use support features for flat face contacts: a line along
the side and a sampled disk manifold on a cap. Other cylinder pairs currently
use the capsule-style curved-segment approximation, and cylinder edge/edge cases
still need a dedicated manifold. These are starting points, not claims of
production accuracy.

## Regression and performance tests

- `crates/physics/tests/rolling.rs` covers high, low, and zero surface friction,
  spin-to-roll transition, dropping without bounce, and flat-cap support.
- `crates/physics/tests/joints.rs` covers fixed-step torque integration and a
  revolute joint holding its anchor while allowing free axle spin.
- `crates/physics/tests/vehicle.rs` builds a box chassis with four independent
  cylinder wheels and rigid, zero-travel joints. It applies 1000 N·m to both
  rear wheels (with chassis reaction), checks early longitudinal slip, and
  verifies that the wheels do not bounce or separate from their anchors.
- `crates/physics/tests/cubes.rs` runs a deterministic 10 × 10 × 10 lattice of
  1,000 dynamic cubes and checks finite transforms, bounded speeds, floor
  containment, and a subquadratic broad-phase candidate count.
- `crates/physics/tests/deformation.rs` covers automatic layout/bindings,
  tessellation independence, all three variants under extreme flattening,
  open/disconnected meshes, rigid contacts, collision-LOD completeness, pinned
  bodies, soft–soft contacts, world integration, and bounded authored-crush
  recovery without floor-launch velocity.
- `crates/physics/tests/soft_wheel.rs` covers rolling, rear-torque driving,
  slippery huge-torque stability, a half-compressed super-heavy vehicle, and
  all three attached-wheel variants. See [SOFT_WHEELS.md](SOFT_WHEELS.md) for
  the coarse radial solver, visual scenarios, and optimization measurements.
- `tests/model_import.rs` checks that the supplied GLBs import without rendering,
  including mesh, UV/normal, material-image, and deformable-part data.

Run the focused tests with:

```bash
cargo test -p racetral-physics --test deformation
cargo test --test model_import
cargo test --workspace
```

`crates/physics/examples/cube_benchmark.rs` is the repeatable rigid-body
wall-clock benchmark. Run it in release mode for meaningful numbers:

```bash
cargo run -p racetral-physics --release --example cube_benchmark -- 120
```

The broad phase reports its most recent candidate count as
`World::broad_phase_candidate_pairs`; this is a diagnostic, not a solver
accuracy guarantee.

The interactive Tests menu also exposes visual versions of sphere settling,
box stacking, cylinder rolling, the cube benchmark, the car regression, the
three-variant deformation comparison, and four attached-soft-wheel regressions
in `scenarios/tests/` and `src/test_defs.rs`. These use the same physics world
and scenario commands as the headless harness; they are not a separate
rendering-only simulation. The car scenario uses revolute joints and per-step
torque just like `tests/vehicle.rs`, and the cube menu entry reports benchmark
timing and broad-phase diagnostics.

## Deformation scenarios and benchmarks

The checked-in scenarios exercise impact, explicit flattening of pinned models,
a side-by-side variant comparison, and multiple instance counts:

```bash
cargo run --release -- --headless \
  --scenario scenarios/deformation/variant_comparison.json \
  --output-dir artifacts/deformation/variants
cargo run --release -- --headless \
  --scenario scenarios/deformation/model_flattening.json \
  --output-dir artifacts/deformation/flattening
cargo run --release -- --no-render \
  --scenario scenarios/deformation/impact.json \
  --output-dir artifacts/deformation/impact
cargo run --release -- --no-render \
  --scenario scenarios/deformation/performance.json \
  --output-dir artifacts/deformation/performance-scenario
```

For elevated pole-impact rest/dent views of every model and variant, use:

```bash
python3 tools/pole_impact_screenshots.py --binary target/release/racetral
```

The driver writes generated scenarios, logs, PNGs, and snapshots under
`artifacts/deformation/pole_impact/<model>/<variant>/`. Its gravity-enabled
horizontal approach starts above the floor so the pole dent is not preempted by
floor collapse; the existing cylinder/point-contact and one-way soft/rigid
limitations still apply.

The `benchmark_deformation` scenario command emits
`deformation_benchmark_complete` events with particle/vertex counts, spawn time,
average `step_ms`, `max_step_ms`, and a finite-state check. It measures physics
steps directly, not rendered frames; use `clear` between independent runs as the
performance scenario does.

For end-to-end headless-loop measurements, build a release binary and use the
Python driver. This command measures rendered offscreen frames:

```bash
cargo build --release
python3 tools/benchmark_deformation.py \
  --binary target/release/racetral \
  --counts 1 4 8 16 \
  --variants vbd_mesh particle_xpbd shape_matching \
  --model classic_coupe \
  --frames 30 \
  --output artifacts/deformation/performance-render.json
```

For a smaller physics/update-only sweep, use `--no-render` and a separate
output:

```bash
python3 tools/benchmark_deformation.py \
  --binary target/release/racetral \
  --counts 1 4 8 \
  --variants vbd_mesh \
  --model classic_coupe \
  --frames 30 \
  --no-render \
  --output artifacts/deformation/performance-physics.json
```

The script writes one JSON result per run and a JSON array to `--output`; it
discards startup intervals and checks finite particle/render/collision state. A
`--no-render` result's `median_fps` is **not** rendered FPS. Rendered FPS must be
measured separately from physics-step timings, with the mode, resolution,
hardware, and configuration recorded.

For a solver-only cross-check, `tools/benchmark_deformation_direct.py` invokes
the harness's `benchmark_deformation` command and times `World::step` directly:

```bash
python3 tools/benchmark_deformation_direct.py \
  --binary target/release/racetral \
  --models classic_coupe --counts 1 4 8 16 32 64 128 256 \
  --ticks 120 --output artifacts/deformation/performance-direct.json
```

Its `step_ms` and `max_step_ms` values exclude Bevy update, rendering, PNG
readback, and FFmpeg work. They are useful for comparing deformation solvers,
but are not rendered FPS or a complete gameplay frame-rate measurement. Use
`--models` and `--counts` to sweep the other supplied assets; counts are
limited to the harness maximum of 256.

For slow-motion pole and 45-degree wall captures, see
[IMPACT_VIDEOS.md](IMPACT_VIDEOS.md).

All scenario and benchmark output under `artifacts/` is gitignored.

## Deformation benchmark results

Measured with the release binary on an Intel Core Ultra 9 275HX (24 threads),
NVIDIA GeForce RTX 5070 Ti Laptop GPU (driver 620.85.02), and Bazzite
`7.3.9-ogc1.1`. The Python driver used 24 pumped frames per run and discarded
the first five startup intervals, leaving 18 measured intervals. Rendered
runs used a 640 × 360 offscreen target. All runs used dynamic, zero-gravity
models, a static floor, `target_spacing=0.5`, `max_particles=512`,
`iterations=2`, `substeps=1`, `stiffness=0.2`, `damping=0.05`, and collision
contacts enabled. Grid spacing was 6 m for the coupe/buggy and 12 m for the
wider aircraft to avoid unintended soft–soft contacts.

The screening criterion is deliberately conservative: **both median and p95
frame time must be at most 16.667 ms (60 Hz)**. It is a measurement on this
machine, not a guarantee for other hardware or windowed gameplay.

| Model | Variant | No-render max count | Rendered offscreen max count |
| --- | --- | ---: | ---: |
| classic_coupe | vbd_mesh | 32 | 4 |
| classic_coupe | particle_xpbd | 32 | 4 |
| classic_coupe | shape_matching | 32 | 4 |
| light_aircraft | vbd_mesh | 32 | 8 |
| light_aircraft | particle_xpbd | 32 | 8 |
| light_aircraft | shape_matching | 32 | 8 |
| tube_buggy | vbd_mesh | 32 | 4 |
| tube_buggy | particle_xpbd | 32 | 4 |
| tube_buggy | shape_matching | 32 | 4 |

Thus the common count across all three models and all three variants is **32
in the no-render/update-loop mode** and **4 in rendered offscreen mode** on
this setup. The aircraft is the rendered exception, reaching 8 for every
variant. At 32 rendered instances, coupe/buggy median frame times were roughly
49–61 ms (p95 about 62–68 ms), while aircraft medians were roughly 25–27 ms
(p95 about 30–31 ms); this is why the common rendered screening count is not
32. No windowed FPS was measured, and no-render `median_fps` values are not
rendered FPS.

Separate per-variant raw arrays and reports are also available under
`artifacts/deformation/per-variant/<variant>/` (`report.json` and `report.md`),
with `norender-<model>.json` and `render-<model>.json` source arrays. These are
separate runs of the same driver, not windowed gameplay measurements.

Raw results and a generated table are in the gitignored files
`artifacts/deformation/performance-report.json` and
`artifacts/deformation/performance-report.md`; the six source JSON arrays are
`performance-norender.json`, `performance-aircraft-norender.json`,
`performance-buggy-norender.json`, `performance-render.json`,
`performance-aircraft-render.json`, and `performance-buggy-render.json` under
the same directory. Regenerate the report with:

```bash
python3 tools/report_deformation.py \
  artifacts/deformation/performance-norender.json \
  artifacts/deformation/performance-aircraft-norender.json \
  artifacts/deformation/performance-buggy-norender.json \
  artifacts/deformation/performance-render.json \
  artifacts/deformation/performance-aircraft-render.json \
  artifacts/deformation/performance-buggy-render.json \
  --output-json artifacts/deformation/performance-report.json \
  --output-md artifacts/deformation/performance-report.md
```
