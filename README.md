# Racetral

Racetral is being built as a racing game with a custom, renderer-independent
physics engine. This repository currently contains the first physics and
headless-development stage; it does **not** contain gameplay yet. Three visual
vehicle models are included for future physics and rendering work.

## Quick start

```bash
cargo test --workspace
cargo run
```

`cargo run` opens the interactive main menu. It currently has three buttons:
**Free play**, **Sandbox**, and **Tests**. Free play and Sandbox are placeholders;
Tests is fully implemented. The test browser includes sphere drop, box stack,
cylinder rolling, the 1,000-cube benchmark, and the four-wheel car rear-torque
regression. During playback, use the on-screen controls or
**Space** (pause/resume), **R** (restart), and **Escape** (test list).
Physics bodies use a shared, mipmapped grid texture while retaining their
scenario colors, making translation and rotation easier to inspect.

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
textures, but no gameplay or physics bindings. See [docs/MODELS.md](docs/MODELS.md)
for spawn roots, coordinates, part names, and rebuild commands.

## Layout

- `crates/physics`: pure Rust rigid-body world, shapes, collision detection,
  spatial-hash broad phase, revolute joints, queued torque, and the
  sequential-impulse solver. It has no Bevy dependency.
- `src/app.rs`: main menu, test registry/browser, playback, and shared button
  actions.
- `src/test_defs.rs`: programmatic cube-benchmark and car test scenes.
- `src/harness.rs`: scenario commands, headless navigation, JSON snapshots,
  and screenshot capture.
- `src/physics.rs`: Bevy resource owning the physics world.
- `src/rendering.rs`: windowed/offscreen cameras, lights, meshes, and transform
  sync.
- `scenarios`: reproducible physics scenes and headless menu automation.
- `scenarios/tests`: built-in visual physics tests loaded by the test browser.
- `assets/models`: editable Blender vehicle sources, self-contained GLB exports,
  PBR textures, and the generated spawn manifest.
- `tools/modeling`: reproducible Blender modeling, texture, showroom, and GLB
  validation scripts.

The initial shapes are boxes, spheres, capsules, and cylinders. Static and
dynamic bodies support mass, friction, restitution, damping, gravity scale,
position, rotation, and initial linear/angular velocity. See
[docs/PHYSICS.md](docs/PHYSICS.md) for solver details, rolling and cube
regression tests, and known limitations.
