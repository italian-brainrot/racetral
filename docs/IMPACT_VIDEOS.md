# Slow-motion impact videos

`tools/impact_videos.py` renders the existing pole-impact setup and a matching
45-degree wall setup through Racetral's headless scenario API. It does not use
an OS window, window manager, keypress injection, or external screen capture.
FFmpeg is used only to encode the PNG frames produced by the engine.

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
PNGs, hard-linked playback frames, rest/impact/settled/settle-check/final JSON
snapshots, process and FFmpeg logs, and a `manifest.json` entry with video
metadata. The top-level manifest separates `videos` from `comparisons`.
Physics-only settling probes are under `settling/<scenario>/<model>/<variant>/`.

Limit a run with `--scenario pole`, `--scenario wall45`, `--model`, or
`--variant`. For example:

```bash
python3 tools/impact_videos.py \
  --binary target/release/racetral \
  --scenario wall45 --model classic_coupe --width 1280 --height 720
```

## Playback and capture timing

The simulation runs at 60 ticks/s. The approach and impact are sampled every
tick. The longer settling tail is sampled adaptively to avoid spending render
time on almost-static frames. `encode_video` expands those source frames into a
constant-rate playback sequence using hard links; it does not interpolate or
alter the simulated motion.

`playback_quantum` is the greatest common divisor of the source tick
intervals. The encoded rate is:

```text
output_fps = 60 / (playback_quantum * slow_motion_factor)
```

Thus the default quantum of 1 and `--slow-motion 4` produce **4× slow motion at
15 fps**. A final 15-encoded-frame hold makes the resting state easy to inspect.
`--capture-every` starts with a regular sampling grid, while required impact,
settling, and final ticks can still be inserted off-grid. Mixed intervals are
handled by the quantum calculation rather than by changing simulation time.
The manifest records both the source tick/repeat map and the resulting frame
count.

All variants in a comparison use the same source schedule and playback repeat
map. The comparison driver rejects any schedule, rate, or frame-count mismatch
instead of silently comparing different simulation times.

## Impact setup and overhead cameras

The pole scenarios reuse the original spawns and deformation settings from
`tools/pole_impact_screenshots.py`. The saved reference impact frames are ticks
24 (coupe/buggy) and 27 (aircraft). The wall scenarios use:

- a 3 m-high static box wall whose plane is X/Y at Z=0;
- a +45° yaw around Y and a 6 m/s velocity rotated by the same angle, so the
  trajectory is 45° to both the wall plane and its normal;
- a 4 m approach, giving nominal source-vertex contact at tick 40;
- the actual transformed GLB vertices to place each model, rather than an AABB
  approximation (the spawn origin is not necessarily the geometric center);
- reference impact frame 42, when the current collision LOD/contact skin first
  registers contacts for the supplied models. The probe also records the first
  sampled contact tick in the manifest.

The vehicle retains `gravity_scale: 0` from the original demonstration. This is
an intentional zero-gravity crash study, not a claim of gravitational floor
settling. The original damping remains active through the saved impact frame.
Immediately **after** that frame's screenshot, a
`set_deformation_damping` scenario command changes only the capture damping to
20.0 for the settling phase. The approach and saved impact frame therefore keep
their original 6 m/s setup; this capture-only damping is not a physics benchmark
setting.

Both scenarios use exactly vertical cameras. For non-aircraft models the camera
is 22 m above the target; the aircraft uses 28 m. The target heights keep the
approach, obstacle, and resting vehicle in view. `CameraPose::transform` uses a
perpendicular Z up vector for an exactly vertical view, avoiding the singular
Y-up rotation. In these captures screen up is world +Z.

The driver fails if the reference frame has no contacts or if particles,
render meshes, collision meshes, or particle velocities become non-finite.

## Settling calibration and validation

Before rendering, each selected variant gets a physics-only probe (up to tick
3600) using the same spawns and post-impact damping command as the video. Probe
snapshots request `include_particles: true`, so calibration can measure exact
per-particle displacement rather than relying on velocity alone. Positional
solver corrections can otherwise continue to move a mesh after its velocity has
become zero.

A candidate rest interval must satisfy all of the following:

- maximum particle speed at most `0.001` units/s and finite velocities;
- over a 300-tick window, maximum particle displacement at most `0.10` m,
  particle-center movement at most `0.10` m, and render/particle AABB movement
  at most `0.20` m;
- two consecutive passing probe samples, followed by a passing final hold;
- over the 120-tick hold, stricter limits of `0.05` m particle displacement,
  `0.05` m center movement, and `0.10` m AABB movement.

For a three-variant comparison, the driver selects the earliest common
settled/final pair that passes these checks for **every** variant. The manifest
keeps each variant's original `calibrated_settled_tick` and
`calibrated_final_tick`, as well as the shared `settled_tick` and `final_tick`
used for the aligned videos. The rendered key snapshots are checked again:
velocity, exact particle displacement, center movement, and AABB movement must
pass before FFmpeg is allowed to encode the clip.

The zero-gravity setting and the approximate rigid/soft contact model remain
intentional demonstration boundaries, not a complete vehicle crash controller.

## Validation

Run the scenario-generator and direct-benchmark regression tests with:

```bash
python3 -m unittest \
  tools/test_impact_videos.py tools/test_benchmark_deformation_direct.py -v
cargo test --workspace
```

The tests cover the 45° velocity/yaw math, actual-mesh contact placement,
adaptive and off-grid playback timing, shared schedules, original approach
settings, local particle-motion detection, and label escaping. Encoded videos
are additionally checked with `ffprobe` for H.264 format, dimensions, frame
count, and frame rate. Comparison videos are checked for the shared frame count,
rate, and 1920×420 layout.

## Performance measurements are separate

PNG readback and FFmpeg encoding are deliberately excluded from performance
measurements. The capture-only damping command does not change the solver or
the benchmark scenarios. Use `tools/benchmark_deformation.py` for end-to-end
rendered or no-render loop measurements, and
`tools/benchmark_deformation_direct.py` for pure `World::step` timings. See
[PHYSICS.md](PHYSICS.md) for the benchmark configuration and the distinction
between those measurements. Existing benchmark data does not need to be
regenerated for these video-only changes.
