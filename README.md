# Racetral

Racetral is being built as a racing game with a custom, renderer-independent
physics engine. This repository currently contains the first physics and
headless-development stage; it does **not** contain cars or gameplay yet.

## Quick start

```bash
cargo test --workspace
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

See [docs/HEADLESS.md](docs/HEADLESS.md) for the JSON control API and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module boundaries.

## Layout

- `crates/physics`: pure Rust rigid-body world, shapes, collision detection,
  spatial-hash broad phase, revolute joints, queued torque, and the
  sequential-impulse solver. It has no Bevy dependency.
- `src/physics.rs`: Bevy resource owning the physics world.
- `src/rendering.rs`: offscreen camera, lights, meshes, and transform sync.
- `src/harness.rs`: scenario commands, JSON snapshots, and screenshot capture.
- `scenarios`: reproducible physics scenes for future development sessions.

The initial shapes are boxes, spheres, capsules, and cylinders. Static and
dynamic bodies support mass, friction, restitution, damping, gravity scale,
position, rotation, and initial linear/angular velocity. See
[docs/PHYSICS.md](docs/PHYSICS.md) for solver details, rolling and cube
regression tests, and known limitations.
