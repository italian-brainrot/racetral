# Slow-motion impact videos

`tools/impact_videos.py` renders dynamic pole-impact and 45-degree wall setups
through Racetral's headless scenario API. It does not use an OS window, window
manager, keypress injection, or external screen capture. FFmpeg is used only to
encode the PNG frames produced by the engine.

The vehicles are dynamic soft bodies with `gravity_scale: 1`. They start 2 m
above the floor so the approach does not collapse them against the floor before
the obstacle. The clips intentionally end shortly after impact, while rotation
and deformation are still visible; there is no artificial settling phase,
capture-only damping, or gravity toggle.

## Requirements and build

- A release `racetral` binary and the supplied GLB models.
- `ffmpeg` and `ffprobe` on `PATH`.
- A working headless GPU for rendered captures. Use `--no-render` scenarios for
  physics-only checks instead; screenshot commands are skipped in that mode.

Build and render everything with:

```bash
cargo build --release
python3 tools/impact_videos.py --binary target/release/racetral
```

The default is both scenarios, all three models, and all three deformation
variants. It writes 18 individual 1280×720 H.264 clips and six three-way
comparison clips under `artifacts/deformation/impact_videos/`. Individual clips
are at:

```text
<scenario>/<model>/<variant>/impact.mp4
```

The comparisons are at:

```text
<scenario>/<model>/comparison.mp4
```

Each variant directory contains its generated `scenario.json`, source frame
PNGs, hard-linked playback frames, rest/impact/final JSON snapshots, process and
FFmpeg logs, and a `manifest.json` entry with video metadata. The top-level
manifest separates `videos` from `comparisons`.

Limit a run with `--scenario pole`, `--scenario wall45`, `--model`, or
`--variant`. For example:

```bash
python3 tools/impact_videos.py \
  --binary target/release/racetral \
  --scenario wall45 --model classic_coupe --width 1280 --height 720
```

## Impact setup and cameras

The pole scenarios use a 6 m/s horizontal approach and a static cylinder. The
saved reference frames remain tick 24 for the coupe/buggy and tick 27 for the
aircraft, followed by 12 post-impact ticks. The pole is 6 m tall and the model
starts at Y=2, keeping the airborne approach and impact in the same scene.

The wall scenarios use:

- a 6 m-high static box wall whose plane is X/Y at Z=0;
- a +45° yaw around Y and a **24 m/s** velocity rotated by the same angle, so
  the trajectory is 45° to both the wall plane and its normal;
- a 4 m approach, giving nominal source-vertex contact at tick 10;
- the actual transformed GLB vertices to place each model, rather than an AABB
  approximation (the spawn origin is not necessarily the geometric center);
- reference impact frame 12, when the current collision LOD/contact skin
  registers contacts for the supplied models, followed by 24 post-impact ticks.

Both scenarios use angled cameras rather than exactly vertical views. This is
intentional: an overhead view hides pitch and roll, which are important when an
off-center wing or body panel hits an obstacle. The driver fails if the
reference frame has no contacts or if particles, render meshes, collision
meshes, or particle velocities become non-finite. It also checks that the saved
model snapshot still has gravity enabled.

## Playback and capture timing

The simulation runs at 60 ticks/s. The approach and impact are sampled every
tick. If a custom timing extends beyond the early capture window, later source
frames are sampled at a stride of 6 to avoid rendering a long static tail.
`encode_video` expands those source frames into a constant-rate playback
sequence using hard links; it does not interpolate or alter the simulated
motion.

`playback_quantum` is the greatest common divisor of the source tick
intervals. The encoded rate is:

```text
output_fps = 60 / (playback_quantum * slow_motion_factor)
```

Thus the default quantum of 1 and `--slow-motion 4` produce **4× slow motion at
15 fps**. A final 15-encoded-frame hold makes the last dynamic state easy to
inspect. `--capture-every` starts with a regular sampling grid, while required
impact and final ticks can still be inserted off-grid. Mixed intervals are
handled by the quantum calculation rather than by changing simulation time.
The manifest records both the source tick/repeat map and the resulting frame
count.

All variants in a comparison use the same source schedule and playback repeat
map. The comparison driver rejects any schedule, rate, or frame-count mismatch
instead of silently comparing different simulation times.

## Validation

Run the scenario-generator and direct-benchmark regression tests with:

```bash
python3 -m unittest \
  tools/test_impact_videos.py tools/test_benchmark_deformation_direct.py -v
cargo test --workspace
```

The tests cover the 45° velocity/yaw math, actual-mesh contact placement,
gravity-enabled dynamic spawns, fixed impact/final timing, adaptive and off-grid
playback timing, shared schedules, local particle-motion detection, and label
escaping. Encoded videos are additionally checked with `ffprobe` for H.264
format, dimensions, frame count, and frame rate. Comparison videos are checked
for the shared frame count, rate, and 1920×420 layout.

The captures are deformation demonstrations, not a complete vehicle crash
controller. In particular, the approximate one-way rigid/soft contact model and
cylinder/point-contact approximation remain intentional limitations. A final
snapshot is not claimed to be at rest; it is a finite dynamic post-impact state.

## Performance measurements are separate

PNG readback and FFmpeg encoding are deliberately excluded from performance
measurements. Use `tools/benchmark_deformation.py` for end-to-end rendered or
no-render loop measurements, and `tools/benchmark_deformation_direct.py` for
pure `World::step` timings. See [PHYSICS.md](PHYSICS.md) for the benchmark
configuration and the distinction between those measurements. Existing benchmark
data does not need to be regenerated for these video-only changes.
