# Slow-motion impact videos

`tools/impact_videos.py` renders the existing pole-impact setup and a matching
45-degree wall setup through Racetral's headless scenario API. It does not use
an OS window, window manager, keypress injection, or external screen capture.
FFmpeg is used only to encode the PNG frames produced by the engine.

## Requirements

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

Each variant directory also contains its generated `scenario.json`, source
frame PNGs, rest/impact/final JSON snapshots, process and FFmpeg logs, and a
`manifest.json` entry with video metadata. The top-level manifest separates
`videos` from `comparisons`.

Limit a run with `--scenario pole`, `--scenario wall45`, `--model`, or
`--variant`. For example:

```bash
python3 tools/impact_videos.py \
  --binary target/release/racetral \
  --scenario wall45 --model classic_coupe --width 1280 --height 720
```

## Timing and impact setup

The simulation runs at 60 ticks/s. By default every tick is captured and the
PNG sequence is encoded at 15 fps, producing **4× slow motion** without frame
interpolation. `--slow-motion` changes the playback factor and
`--capture-every` changes the sampling interval. Key impact/final ticks must be
on the same sampling grid so the encoded frame intervals remain uniform.

The pole scenarios reuse the exact spawns and deformation settings from
`tools/pole_impact_screenshots.py`. Their reference impact frames remain ticks
24 (coupe/buggy) and 27 (aircraft); the clips end 12 ticks later.

The wall scenarios use:

- a 3 m-high static box wall whose plane is X/Y at Z=0;
- a +45° yaw around Y and a 6 m/s velocity rotated by the same angle, so the
  trajectory is 45° to both the wall plane and its normal;
- a 4 m approach, giving nominal source-vertex contact at tick 40;
- the actual transformed GLB vertices to place each model, rather than an AABB
  approximation (the spawn origin is not necessarily the geometric center);
- reference impact frame 42, when the current collision LOD/contact skin first
  registers contacts for all supplied models, and final frame 66.

Zero gravity and the existing one-way soft/rigid contact approximation are
intentional demonstration settings, not a complete vehicle crash controller.
The driver fails if the reference frame has no contacts or if particles, render
meshes, or collision meshes become non-finite.

## Validation

Run the scenario-generator regression tests with:

```bash
python3 -m unittest \
  tools/test_impact_videos.py tools/test_benchmark_deformation_direct.py -v
```

The tests cover the 45° velocity/yaw math, actual-mesh contact placement,
per-tick frame generation, reuse of pole solver settings, and label escaping.
Encoded videos are additionally checked with `ffprobe` for H.264 format, frame
count, dimensions, and frame rate.

## Performance measurements are separate

PNG readback and FFmpeg encoding are deliberately excluded from performance
measurements. Use `tools/benchmark_deformation.py` for end-to-end rendered or
no-render loop measurements, and `tools/benchmark_deformation_direct.py` for
pure `World::step` timings. See [PHYSICS.md](PHYSICS.md) for the benchmark
configuration and the distinction between those measurements.
