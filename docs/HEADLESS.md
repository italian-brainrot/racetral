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
commands. Navigation, button activation, test selection, pause/resume, GLB
import, soft-body simulation, and physics snapshots still work. A scenario is
required in headless mode; use `--scenario -` to read JSON from stdin. Output
paths in commands are relative to `--output-dir` unless they are absolute.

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
- `collision_enabled` (default `true`); attached wheel carriers are disabled
  automatically by `attach_soft_wheel`

Each rigid `spawn` can also have a `color` `[r, g, b, a]`, with components in
`0..=1`, and an optional `visual_shape` using the same shape schema. The visual
shape is presentation only; physics continues to use `shape`. This lets a soft
wheel show a small rigid rim inside its larger deformable tire. Imported models
use their GLB materials instead.

### Physics commands

- `spawn`: create a rigid body and its visual. `id` must be unique during the
  current scenario; it is also the name in snapshots.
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
  pretty-printed JSON file. Set `include_particles: true` for physics-only
  settling probes that need every particle position; ordinary snapshots keep
  the compact diagnostic representation.
- `screenshot`: capture the offscreen camera to `path` (for example `frame.png`)
  and wait for the asynchronous capture before continuing. In `--no-render`
  mode this emits `screenshot_skipped`.
- `set_camera`: set `position` and `target` in world space. Exactly vertical
  poses are supported; the renderer chooses a perpendicular up vector.
- `follow_camera`: set the camera from `body`, a position `offset`, and a
  `target_offset`, both relative to that body's current origin. This is a
  presentation command and does not affect physics.
- `set_deformation_damping`: set `id` and a finite, non-negative `damping` rate
  on an existing soft body. This can be placed after an impact screenshot to
  preserve the approach while damping a demonstration's settling phase.
- `clear`: remove all rigid and soft bodies, reset the physics tick and ID maps,
  and clear model visual instances. Use it between independent benchmark runs.
- `quit`: finish successfully after preceding commands complete.

If a legacy command list ends without `quit`, the harness finishes after the
last command. A snapshot with no `path` is useful for assertions in automation.

## Deformable GLB models

GLB loading is synchronous and is triggered by `spawn_model`; it does not require
the renderer. The importer reads `assets/models/<model>.glb`, combines selected
primitives in root-local coordinates, and creates a soft body with automatic
particle layout and vertex bindings. The full render mesh is retained separately
from the physics collision LOD.

### `spawn_model`

```json
{
  "type": "spawn_model",
  "id": "coupe",
  "model": "classic_coupe",
  "variant": "vbd_mesh",
  "body": { "mass": 300, "position": [0, 4, 0] },
  "settings": {
    "target_spacing": 0.4,
    "max_particles": 768,
    "iterations": 4,
    "substeps": 2,
    "stiffness": 0.35,
    "damping": 0.08,
    "collision_enabled": true,
    "collision_vertex_limit": 4096
  },
  "parts": ["deformable_body_shell"]
}
```

- `id` is the scenario/soft-body name and must be unique among current rigid
  and model IDs.
- `model` is the GLB file stem under `assets/models`.
- `variant` is `vbd_mesh` (the default), `particle_xpbd`, or `shape_matching`.
- `body` uses the placement/motion fields described above. For soft bodies the
  implemented fields are `static`, `mass`, `position`, `rotation`,
  `linear_velocity`, and `gravity_scale`; this is not a rigid vehicle controller.
- `parts` is optional. It filters imported mesh primitives by exact glTF node
  name or inherited `part_role` value; `"*"` selects all parts. If omitted,
  every primitive is included. Organizational group nodes such as `BODY` are
  not themselves mesh primitives, so use a primitive name or a role such as
  `deformable_body_shell`, not the group name `BODY`. Selecting parts changes
  the combined mesh, not the vehicle dynamics model.
- `attach_soft_wheel` connects an existing `spawn_model` tire `id` to a rigid
  cylinder carrier `body`. The command replaces the automatic particle layout
  with a coarse radial tread and disables the carrier's ordinary collision
  shape. The carrier remains available to torque and revolute-joint commands.
  See [SOFT_WHEELS.md](SOFT_WHEELS.md) for settings and solver details.
- `settings` is optional and uses these defaults when fields are omitted:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `target_spacing` | `0.25` | Desired particle spacing in mesh units (metres for the supplied models). |
| `max_particles` | `2048` | Hard upper bound on generated particles. |
| `iterations` | `6` | Solver iterations per substep. |
| `substeps` | `2` | Integration substeps per soft-body step. |
| `stiffness` | `1.0` | Dimensionless elastic stiffness; zero disables elastic constraints. |
| `damping` | `0.05` | Velocity damping rate per second. |
| `collision_enabled` | `true` | Enable rigid-body contact projection and friction. |
| `collision_vertex_limit` | `4096` | Vertex budget for the automatic collision LOD. Zero disables binding contacts while retaining particle contacts and the full render mesh. |

The three variants are renderer-independent approximations, not complete AVBD
or AGIPC implementations. Ordinary rigid bodies are kinematic obstacles for
soft-body contacts. Attached soft wheels are the two-way-carrier exception;
there is still no self-collision within one soft body. See
[PHYSICS.md](PHYSICS.md) and [SOFT_WHEELS.md](SOFT_WHEELS.md)
for the detailed limitations and wheel adapter.

A successful spawn emits `model_spawned` with the model, soft-body ID, variant,
particle count, and selected part count.

### Crush, scale, and reset

- `crush` takes `id`, world-space `center`, `radius`, world-space `displacement`,
  and optional `strength` (default `1`). It applies a smooth radial falloff to
  nearby particles and emits `deformation_applied`.
- `scale_deformation` takes `id`, world-space `center`, and component-wise
  `scale`. It applies an affine scale about that center and emits
  `deformation_scaled`. For example, `[1, 0.025, 1]` flattens along Y.
- `reset_deformation` takes `id`, restores the initial world-space particle
  layout, zeroes particle velocities, and emits `deformation_reset`.

These commands also work on pinned (`body.static: true`) soft bodies, which are
useful for deterministic flattening comparisons. They are authoring/test
primitives, not a replacement for contact-driven gameplay damage.

### Deformation snapshots and benchmark command

Snapshots include a `soft_bodies` array in addition to ordinary rigid `bodies`.
Each soft-body entry includes its variant/settings, particle count and finiteness,
mass, maximum displacement, particle/render bounds, particle center, velocity
finiteness and speed statistics, binding diagnostics, and render/collision mesh
counts and finiteness. Collision vertices are sampled in the JSON; the full
render mesh is not serialized. Dense probes additionally include
`particle_positions` when requested.

`benchmark_deformation` takes:

- `model`, `count` (1–256), and `ticks` (positive);
- optional `variant` and `settings` as above;
- optional `columns` (default `4`) and grid `spacing` (default `6`).

It requires the world to have no existing soft models (rigid obstacles such as
a floor may remain), then appends a grid of dynamic, zero-gravity model
instances, steps the physics world directly, and emits
`deformation_benchmark_complete` with `spawn_ms`, average `step_ms`,
`max_step_ms`, particle/source/collision vertex counts, and `finite`. It does
**not** measure rendered frames. Use `clear` between independent runs, as
`scenarios/deformation/performance.json` does.

### Deformation scenarios and benchmark driver

Run the checked-in scenarios with the real application loop:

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

The first two commands produce offscreen PNGs and JSON snapshots. The impact
command uses `--no-render`, so its screenshot event is skipped; remove that flag
to capture the impact image. The performance scenario emits physics-only
benchmark events.

For elevated, dent-focused pole-impact views of all three models and all three
variants, use the scenario driver:

```bash
python3 tools/pole_impact_screenshots.py --binary target/release/racetral
```

It writes `artifacts/deformation/pole_impact/<model>/<variant>/` with generated
`scenario.json`, `process.log`, and rest/impact PNG and JSON files. The scenario
uses a static cylinder pole, a gravity-enabled horizontal approach starting
above the floor, and an angled camera; `--model` and `--variant` can limit a run
to one combination. The cylinder/point-contact approximation and ordinary
soft-body contacts' lack of two-way response still apply, so these are
deformation demonstrations rather than a complete crash simulator.

To render slow-motion videos of those pole scenarios and matching 45-degree
wall crashes for every model and deformation variant, use:

```bash
python3 tools/impact_videos.py --binary target/release/racetral
```

This writes individual MP4s, three-way comparison MP4s, source scenarios,
frame PNGs, snapshots, and logs under `artifacts/deformation/impact_videos/`.
The cameras are angled to show pitch and roll, and each clip ends shortly after
impact with gravity still enabled. Adaptive source frames are expanded to
constant-rate playback; the default quantum of 1 gives 4× slow motion at 15 fps,
and all variants in a comparison share the same timeline. FFmpeg and ffprobe are
required only for encoding and validation; all scene capture uses the in-engine
screenshot API. See [IMPACT_VIDEOS.md](IMPACT_VIDEOS.md) for the wall geometry,
24 m/s approach, timing, output layout, filters, and validation tests.

For repeated end-to-end measurements, build a release binary and run
`tools/benchmark_deformation.py`. Rendered offscreen mode is the default:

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

Add `--no-render` and use a different output path for physics/update-only
measurements. The script generates temporary scenarios, uses one `step` command
per pumped frame, discards startup intervals, writes JSON results to `--output`,
and fails rather than accepting a non-finite/incomplete result.
**Rendered FPS must be measured separately**: `step_ms` and `--no-render`
timings are not rendered FPS, and a `--no-render` `median_fps` value must not be
reported as one. See the measured results section in
[PHYSICS.md](PHYSICS.md). Use `tools/report_deformation.py` to combine
multiple result arrays into a raw table and conservative 60 Hz screening summary.

For separate variant reports, invoke the benchmark driver once per variant (the
`--variants` option accepts one value), then pass only that variant's model and
mode arrays to `tools/report_deformation.py`. The resulting files are
`artifacts/deformation/per-variant/<variant>/report.json` and `report.md`; the
individual `norender-<model>.json` and `render-<model>.json` files retain the raw
measurements.

All scenario screenshots, snapshots, and benchmark output under `artifacts/` are
gitignored.

## Menu and playback commands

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
`soft-cylinder-rolling`, `soft-car`, `soft-dragster`, `soft-heavy`,
`cube-benchmark`, `car`, and `deformation`. The sphere/box/cylinder and four
soft-wheel definitions live in `scenarios/tests/`; the cube lattice, car, and
three-variant deformation scene are generated programmatically in
`src/test_defs.rs` to avoid repetitive JSON entries and to mirror the Rust
regressions. Test definitions contain
scene/setup commands and `step` commands. Screenshots and application navigation
belong in the outer automation scenario, not in a test definition.

The cube benchmark runs the same 10 × 10 × 10 lattice for 60 fixed steps. In
addition to the usual playback events, it emits `benchmark_complete` with
`steps`, `body_count`, `elapsed_ms`, `ms_per_step`,
`broad_phase_candidate_pairs`, and `finite`. A non-finite result fails the
run. Snapshots also include `body_count` and the latest broad-phase candidate
count. The car test runs the four-wheel rear-torque regression for 360 ticks,
including revolute joints and reaction torques. The deformation test spawns the
same coupe with all three variants, applies radial crush, and advances 45 ticks.
The four soft-wheel entries run the rolling, rear-torque car, slippery dragster,
and super-heavy regressions; `tests/headless_smoke.rs` runs all four through the
menu API. Their scenarios and capture/benchmark drivers are documented in
[SOFT_WHEELS.md](SOFT_WHEELS.md).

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
4. Use `cargo test --workspace` for solver/model regressions and the physics-
   only/menu subprocess smoke tests. Focused deformation and GLB checks are:

   ```bash
   cargo test -p racetral-physics --test deformation
   cargo test --test model_import
   ```

5. On a machine with a working headless GPU, run the optional capture tests:

   ```bash
   cargo test --test headless_smoke menu_scenario_captures_pngs -- --ignored
   cargo test --test headless_smoke offscreen_scenario_captures_a_png -- --ignored
   cargo test --test headless_smoke cube_and_car_tests_capture_pngs -- --ignored
   ```

All control and capture happens through this in-engine API; no external window
manager commands are involved.
