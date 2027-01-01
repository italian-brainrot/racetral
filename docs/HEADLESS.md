# Headless control and screenshots

## Running

Open the interactive menu with a normal window:

```bash
cargo run
```

Run the same application without creating an OS window by supplying a scenario:

```bash
cargo run -- --headless --scenario scenarios/menu_tests.json \
  --output-dir artifacts/menu
```

No game window, Xvfb, window manager, keypress injection, or focus change is
needed. The app disables winit in headless mode and renders a camera into a GPU
`Image` render target. UI roots explicitly target that camera, so screenshots
include both the menu and the physics scene. `--width` and `--height` control
the offscreen image size; the UI scales down to fit small captures.

Use `--no-render` for a fast logic-only run:

```bash
cargo run -- --no-render --scenario scenarios/menu_tests.json \
  --output-dir artifacts/menu-logic
```

This omits the renderer and emits `screenshot_skipped` events for screenshot
commands. Navigation, button activation, test selection, pause/resume, and
physics snapshots still work. A scenario is required in headless mode; use
`--scenario -` to read JSON from stdin. Output paths in commands are relative
to `--output-dir` unless they are absolute.

The program prints one machine-readable line per event:

```text
RACETRAL_EVENT {"type":"spawned","id":"box","body_id":1}
RACETRAL_EVENT {"type":"stepped","ticks":180,"tick":180}
RACETRAL_EVENT {"type":"screen","screen":"tests"}
RACETRAL_EVENT {"type":"screenshot","path":"..."}
```

Errors are emitted as an `error` event and produce a failing exit status.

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

Legacy physics-only scenarios remain UI-free. To use the menu, include a
navigation or activation command such as `show_main_menu`, `show_tests`, or
`activate` in the scenario.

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

Each spawn can also have a `color` `[r, g, b, a]`, with components in `0..=1`.
It is visual data and is not stored in the physics body.

### Physics commands

- `spawn`: create a body and its visual. `id` must be unique during the current
  scenario; it is also the name in snapshots.
- `step`: advance exactly `ticks` fixed physics steps (default `1`). An
  optional `torques` array applies world-space torques before every step:
  `{"body": "wheel-0", "torque": [0, 0, -1000]}`. Multiple entries for one
  body accumulate, which is useful for motor reaction torques. In a legacy
  scripted scenario steps are immediate; in a test player they are paced by
  the playback clock.
- `add_revolute_joint`: connect two scenario bodies using `body_a`, `body_b`,
  `anchor_a_local`, `anchor_b_local`, `axis_a_local`, and `axis_b_local`.
  Anchors and axes use each body's local coordinates, matching the physics
  API. Joints are solved by the same world as contacts and torque.
- `snapshot`: emit the current state as JSON. Optional `path` also writes a
  pretty-printed JSON file.
- `screenshot`: capture the offscreen camera to `path` (for example `frame.png`)
  and wait for the asynchronous capture before continuing. In `--no-render`
  mode this emits `screenshot_skipped`.
- `set_camera`: set `position` and `target` in world space.
- `clear`: remove all bodies and reset the physics tick and ID map.
- `quit`: finish successfully after preceding commands complete.

If a legacy command list ends without `quit`, the harness finishes after the
last command. A snapshot with no `path` is useful for assertions in automation.

### Menu and playback commands

These commands drive the same actions as the on-screen buttons:

- `show_main_menu`: open the main menu.
- `show_tests`: open the physics test browser.
- `select_test` with `id`: select a test without starting it.
- `run_test` with `id`: select and start a test.
- `start_test`: start the currently selected test.
- `activate` with `id`: invoke a button action. IDs are `free_play`, `sandbox`,
  `tests`, `test:<test-id>`, `main_menu`, `menu`, `test_list`, `pause`, and
  `restart`.
- `pause` and `resume`: pause or resume the active test. The on-screen
  Pause/resume button and Space toggle between these states.
- `restart`: restart the current or selected test.
- `back`: return to the test browser.
- `wait_for_test` with `ticks`: wait until the active test advances by that
  many fixed physics steps. This is the deterministic way to take a screenshot
  at a chosen simulation time.
- `quit`: finish the headless scenario.

Built-in test IDs are `sphere-drop`, `box-stack`, `cylinder-rolling`,
`cube-benchmark`, and `car`. The first three definitions live in
`scenarios/tests/`; the cube lattice and car are generated programmatically in
`src/test_defs.rs` to avoid thousands of repetitive JSON entries and to mirror
the standalone physics regressions. Test definitions contain scene/setup
commands and `step` commands. Screenshots and application navigation belong
in the outer automation scenario, not in a test definition.

The cube benchmark runs the same 10 × 10 × 10 lattice for 60 fixed steps. In
addition to the usual playback events, it emits `benchmark_complete` with
`steps`, `body_count`, `elapsed_ms`, `ms_per_step`,
`broad_phase_candidate_pairs`, and `finite`. A non-finite result fails the
run. Snapshots also include `body_count` and the latest broad-phase candidate
count. The car test runs the four-wheel rear-torque regression for 360 ticks,
including revolute joints and reaction torques.

In windowed mode, playback uses a fixed-timestep accumulator and follows the
frame clock. In the manually pumped headless loop, each playback frame advances
one fixed tick, making command ordering and screenshots deterministic. A
headless `run_test` command without a following automation command lets the
test run to completion before the process exits. If you pause and need later
commands, include `quit` explicitly.

`scenarios/menu_tests.json` is a complete example:

```json
{
  "name": "menu-tests",
  "commands": [
    { "type": "show_main_menu" },
    { "type": "screenshot", "path": "main-menu.png" },
    { "type": "activate", "id": "tests" },
    { "type": "screenshot", "path": "tests.png" },
    { "type": "activate", "id": "test:sphere-drop" },
    { "type": "wait_for_test", "ticks": 120 },
    { "type": "screenshot", "path": "sphere-drop.png" },
    { "type": "snapshot", "path": "sphere-drop-state.json" },
    { "type": "pause" },
    { "type": "quit" }
  ]
}
```

## Development workflow

1. Add or edit a scenario under `scenarios/` or `scenarios/tests/`.
2. Run it with `--no-render` to check deterministic state quickly.
3. Run the normal headless command to inspect the PNG and snapshot.
4. Use `cargo test --workspace` for solver regression tests and the physics-
   only/menu subprocess smoke tests.
5. On a machine with a working headless GPU, run the optional capture tests:

   ```bash
   cargo test --test headless_smoke menu_scenario_captures_pngs -- --ignored
   cargo test --test headless_smoke offscreen_scenario_captures_a_png -- --ignored
   cargo test --test headless_smoke cube_and_car_tests_capture_pngs -- --ignored
   ```

All control and capture happens through this in-engine API; no external window
manager commands are involved.
