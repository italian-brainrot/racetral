# Racetral

Racetral is being built as a racing game with a custom, renderer-independent
physics engine. This repository currently contains rigid-body physics, an
early soft-body deformation stage, and headless development tools; it does
**not** contain gameplay yet. Three visual vehicle models are included, and
their GLBs can also be imported and spawned as deformable soft bodies.

## Quick start

```bash
cargo test --workspace
cargo run
```

`cargo run` opens the interactive main menu. It currently has three buttons:
**Free play**, **Sandbox**, and **Tests**. Free play and Sandbox are placeholders;
Tests is fully implemented. The test browser includes sphere drop, box stack,
cylinder rolling, the 1,000-cube benchmark, the four-wheel car rear-torque
regression, and a three-variant deformation comparison. During playback, use the
on-screen controls or **Space** (pause/resume), **R** (restart), and **Escape**
(test list). Physics bodies use a shared, mipmapped grid texture while retaining
their scenario colors, making translation and rotation easier to inspect.

The physics benchmark and existing scripted scenarios are still available:

```bash
cargo run -p racetral-physics --release --example cube_benchmark -- 120
cargo run -- --headless --scenario scenarios/physics_sandbox.json \
  --output-dir artifacts/sandbox
```

The last command runs the real Bevy application without creating an OS
window. It steps the physics simulation, writes a JSON snapshot, and captures
an offscreen PNG. Use `--no-render` for a fast physics-only run:

```bash
cargo run -- --no-render --scenario scenarios/physics_sandbox.json \
  --output-dir artifacts/physics-only
```

## Deformation and model automation

The deformation scenarios use the same scenario API as the rigid-body tests.
For example, compare all three solver variants with rendered offscreen images:

```bash
cargo run --release -- --headless \
  --scenario scenarios/deformation/variant_comparison.json \
  --output-dir artifacts/deformation/variants
```

Flatten pinned models with explicit affine authoring, or run the physics-only
performance scenario:

```bash
cargo run --release -- --headless \
  --scenario scenarios/deformation/model_flattening.json \
  --output-dir artifacts/deformation/flattening
cargo run --release -- --no-render \
  --scenario scenarios/deformation/performance.json \
  --output-dir artifacts/deformation/performance-scenario
```

`spawn_model` synchronously imports a GLB and creates a soft body; `crush`,
`scale_deformation`, `reset_deformation`, and `benchmark_deformation` provide
authoring and benchmark commands. See [docs/HEADLESS.md](docs/HEADLESS.md) for
the command schemas and [docs/MODELS.md](docs/MODELS.md) for model coordinates,
part selection, and rebuilding.

To capture elevated pole-impact rest/dent views for every model and variant:

```bash
python3 tools/pole_impact_screenshots.py --binary target/release/racetral
```

The images and snapshots are written under
`artifacts/deformation/pole_impact/<model>/<variant>/`.

To render slow-motion pole impacts and matching 45-degree wall crashes for all
models and deformation variants, including three-way comparison videos:

```bash
python3 tools/impact_videos.py --binary target/release/racetral
```

The clips use true overhead cameras and continue through a measured settling
phase. The approach and impact retain the original settings; a separate
post-impact command damps only the capture settling phase. Adaptive source
frames are expanded to constant-rate playback, and all variants in a comparison
share the same timeline. The clips, source scenarios, frames, snapshots, and
manifest are written under `artifacts/deformation/impact_videos/`. FFmpeg and
ffprobe are required for encoding and validation. See
[docs/IMPACT_VIDEOS.md](docs/IMPACT_VIDEOS.md) for the scenario geometry,
settling thresholds, timing, and validation.

For a release-mode benchmark through the real headless loop, build the binary
and run the Python driver (rendered offscreen mode is the default):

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

Add `--no-render` for a physics/update-only run and choose a different
`--output` path. **Rendered FPS must be measured separately**: the scenario
benchmark's `step_ms` and a `--no-render` run are not rendered frame-rate
measurements. On the recorded test machine, the common 60 Hz screening count
across all supplied models and variants was 32 no-render instances and 4
rendered offscreen instances (the aircraft reached 8 rendered for every
variant). See
[docs/PHYSICS.md](docs/PHYSICS.md) for the hardware, settings, per-variant
results, and raw report paths.

All output under `artifacts/` is gitignored, including JSON snapshots, PNGs,
MP4s, and benchmark JSON. Use those files as local diagnostics rather than
source fixtures.

## Menu and headless automation

The same menu, buttons, and test player can be driven without a window or a
window manager:

```bash
cargo run -- --headless --scenario scenarios/menu_tests.json \
  --output-dir artifacts/menu --width 1280 --height 720
```

This scenario activates the Tests button, selects Sphere drop, waits for an
exact physics tick, and writes menu/test PNGs and a JSON snapshot. Add
`--no-render` to run the same control flow quickly; screenshot commands then
emit `screenshot_skipped` events instead of writing images.

See [docs/HEADLESS.md](docs/HEADLESS.md) for the complete JSON control API and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module boundaries.

## Visual vehicle assets

The original Blender/GLB models are a rounded classic coupe, a light aircraft,
and an exposed-tube buggy. They include simple interiors and embedded PBR
textures. The synchronous importer works in both rendered and `--no-render`
runs, and `spawn_model` can automatically tessellate and bind the imported
mesh for deformation. There is still no gameplay or complete vehicle
controller. See [docs/MODELS.md](docs/MODELS.md) for spawn roots, coordinates,
part names, deformation behavior, and rebuild commands.

## Layout

- `crates/physics`: pure Rust rigid-body and soft-body world, shapes, collision
  detection, spatial-hash broad phase, revolute joints, queued torque, deformation
  solvers, and the sequential-impulse/position-based solvers. It has no Bevy
  dependency.
- `src/app.rs`: main menu, test registry/browser, playback, and shared button
  actions.
- `src/test_defs.rs`: programmatic cube-benchmark, car, and deformation scenes.
- `src/harness.rs`: scenario commands, headless navigation, GLB model spawning,
  JSON snapshots, and screenshot capture.
- `src/physics.rs`: Bevy resource owning the physics world and model/template
  caches.
- `src/model.rs`: synchronous, renderer-independent GLB import.
- `src/model_rendering.rs`: material-grouped rendering of deformed model meshes.
- `src/rendering.rs`: windowed/offscreen cameras, lights, meshes, and transform
  sync.
- `scenarios`: reproducible physics scenes and headless menu automation.
- `scenarios/deformation`: impact, model-flattening, variant-comparison, and
  performance scenarios.
- `scenarios/tests`: built-in visual physics tests loaded by the test browser.
- `assets/models`: editable Blender vehicle sources, self-contained GLB exports,
  PBR textures, and the generated spawn manifest.
- `tools/modeling`: reproducible Blender modeling, texture, showroom, and GLB
  validation scripts.
- `tools/benchmark_deformation.py`: release-mode deformation benchmark driver.
- `tools/report_deformation.py`: combines benchmark arrays into raw tables and
  a conservative 60 Hz screening summary.
- `tools/pole_impact_screenshots.py`: generates elevated pole-impact rest/dent
  screenshots and snapshots for all model/variant combinations.
- `tools/impact_videos.py`: captures and encodes slow-motion, fully settled
  overhead pole and 45-degree wall impacts, including aligned three-way
  comparison videos.
- `tools/benchmark_deformation_direct.py`: measures pure `World::step` solver
  timings separately from rendered/update-loop performance.
- `docs/IMPACT_VIDEOS.md`: impact-video scenarios, timing, and validation.

The initial rigid shapes are boxes, spheres, capsules, and cylinders. Static and
dynamic bodies support mass, friction, restitution, damping, gravity scale,
position, rotation, and initial linear/angular velocity. Soft bodies additionally
support three renderer-independent deformation variants, automatic particle
layouts and vertex bindings, a separate collision LOD, and explicit crush/scale/
reset authoring. See [docs/PHYSICS.md](docs/PHYSICS.md) for solver details,
regression tests, benchmark commands, limitations, and the measured results
section.
