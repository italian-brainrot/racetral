# Headless control and screenshots

## Running

```bash
cargo run -- --headless --scenario scenarios/physics_sandbox.json \
  --output-dir artifacts/sandbox
```

No game window is created. The app disables winit and renders a camera into a
GPU `Image` render target. It does not need Xvfb, a window manager, keypress
injection, or focus changes. `--no-render` omits the renderer for fast tests
and emits `screenshot_skipped` events for screenshot commands; use the default
rendering mode when you need actual PNGs.

Use `--scenario -` to read a scenario from stdin. `--width` and `--height`
control the offscreen image size. Output paths in commands are relative to
`--output-dir` unless they are absolute.

The program prints one machine-readable line per event:

```text
RACETRAL_EVENT {"type":"spawned","id":"box","body_id":1}
RACETRAL_EVENT {"type":"stepped","ticks":180,"tick":180}
RACETRAL_EVENT {"type":"screenshot","path":"..."}
```

Errors are emitted as a `error` event and produce a failing exit status.

## Scenario format

A scenario has a name, fixed physics tick rate, gravity, optional camera, and an
ordered command list:

```json
{
  "name": "drop-test",
  "tick_rate": 120,
  "gravity": [0, -9.81, 0],
  "camera": { "position": [8, 6, 10], "target": [0, 1, 0] },
  "commands": [
    {
      "type": "spawn",
      "id": "floor",
      "shape": { "type": "box", "half_extents": [5, 0.5, 5] },
      "body": { "static": true, "position": [0, -0.5, 0] }
    },
    {
      "type": "spawn",
      "id": "ball",
      "shape": { "type": "sphere", "radius": 0.5 },
      "body": { "mass": 1, "position": [0, 3, 0] }
    },
    { "type": "step", "ticks": 240 },
    { "type": "snapshot", "path": "state.json" },
    { "type": "screenshot", "path": "state.png" },
    { "type": "quit" }
  ]
}
```

### Shapes and bodies

Shapes use a `type` tag:

- `{ "type": "box", "half_extents": [x, y, z] }`
- `{ "type": "sphere", "radius": r }`
- `{ "type": "capsule", "radius": r, "half_height": h }`
- `{ "type": "cylinder", "radius": r, "half_height": h }`

A capsule's and cylinder's segment/axis is along local Y. A capsule's
`half_height` excludes the hemispherical caps; a cylinder's `half_height` is
half of its total height, including the flat caps. Box half extents and
sphere/capsule/cylinder radii must be positive. Capsule half-height may be
zero; cylinder half-height must be greater than zero.

See `scenarios/cylinder_rolling.json` for a spinning-cylinder friction sweep.

The optional `body` object accepts:

- `static` (boolean; default `false`) or `mass` (positive for dynamic bodies)
- `position`: `[x, y, z]`
- `rotation`: quaternion `[x, y, z, w]` (default identity)
- `linear_velocity`: `[x, y, z]` in units/second
- `angular_velocity`: `[x, y, z]` in world-space radians/second
- `friction` (default `0.5`), `restitution` (default `0`)
- `linear_damping`, `angular_damping` (defaults `0`)
- `gravity_scale` (default `1`)

An optional top-level `color` is `[r, g, b, a]`, with components in `0..=1`.
It is visual data and is not stored in the physics body.

### Commands

- `spawn`: create a body and its visual. `id` must be unique during the current
  scenario; it is also the name in snapshots.
- `step`: advance exactly `ticks` fixed physics steps (default `1`). Rendering
  frame rate does not affect the result.
- `snapshot`: emit the current state as JSON. Optional `path` also writes a
  pretty-printed JSON file.
- `screenshot`: capture the offscreen camera to `path` (for example `frame.png`)
  and wait for the asynchronous capture before continuing.
- `set_camera`: set `position` and `target` in world space.
- `clear`: remove all bodies and reset the physics tick and ID map.
- `quit`: finish successfully after preceding commands complete.

If the command list ends without `quit`, the harness finishes after the last
command. A snapshot with no `path` is useful for assertions in automation.

## Development workflow

1. Add or edit a scenario under `scenarios/`.
2. Run it with `--no-render` to check deterministic state quickly.
3. Run the normal headless command to inspect the PNG and snapshot.
4. Use `cargo test --workspace` for solver regression tests and the physics-only
   subprocess smoke test.
5. On a machine with a working headless GPU, run the optional capture test:
   `cargo test --test headless_smoke offscreen_scenario_captures_a_png -- --ignored`.

All control and capture happens through this in-engine API; no external window
manager commands are involved.
