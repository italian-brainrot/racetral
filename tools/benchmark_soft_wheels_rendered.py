#!/usr/bin/env python3
"""Measure soft-wheel physics plus tire/rim rendering in the headless loop."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

if __package__:
    from .soft_wheel_scenarios import VARIANTS, deformation_settings, wheel, wheel_settings
else:
    from soft_wheel_scenarios import VARIANTS, deformation_settings, wheel, wheel_settings

ROOT = Path(__file__).resolve().parents[1]


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))]


def make_scenario(count: int, variant: str, frames: int) -> dict:
    columns = 8
    rows = (count + columns - 1) // columns
    spacing = 2.0
    commands = [
        {
            "type": "spawn",
            "id": "floor",
            "shape": {"type": "box", "half_extents": [200, 0.5, 200]},
            "body": {"static": True, "position": [0, -0.5, 0], "friction": 1.0},
            "color": [0.08, 0.09, 0.11, 1],
        }
    ]
    for index in range(count):
        column = index % columns
        row = index // columns
        x = (column - (columns - 1) * 0.5) * spacing
        z = (row - (rows - 1) * 0.5) * spacing
        commands.extend(
            wheel(
                f"wheel-{index}",
                [x, 0.51, z],
                variant=variant,
                radius=0.5,
                half_width=0.25,
                mass=20.0,
                friction=1.0,
                settings=wheel_settings(),
            )
        )
    commands.extend({"type": "step", "ticks": 1} for _ in range(frames))
    commands.extend([{"type": "snapshot", "path": "state.json"}, {"type": "quit"}])
    return {
        "name": f"soft-wheel-render-{variant}-{count}",
        "tick_rate": 120,
        "gravity": [0, -9.81, 0],
        # Keep the whole grid in the offscreen view so rim culling does not
        # artificially reduce the rendered workload.
        "camera": {"position": [45, 35, 60], "target": [0, 0, 0]},
        "commands": commands,
    }


def run_one(binary: Path, count: int, variant: str, frames: int, width: int, height: int) -> dict:
    if frames < 12:
        raise ValueError("frames must be at least 12")
    with tempfile.TemporaryDirectory(prefix=f"racetral-wheel-{count}-") as temporary:
        directory = Path(temporary)
        scenario_path = directory / "scenario.json"
        scenario_path.write_text(json.dumps(make_scenario(count, variant, frames)))
        output = directory / "output"
        command = [
            str(binary),
            "--headless",
            "--scenario",
            str(scenario_path),
            "--output-dir",
            str(output),
            "--width",
            str(width),
            "--height",
            str(height),
        ]
        log_path = directory / "process.log"
        step_times = []
        snapshot = None
        error = None
        started = time.perf_counter()
        with log_path.open("w+") as log:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                if not line.startswith("RACETRAL_EVENT "):
                    continue
                event = json.loads(line[len("RACETRAL_EVENT ") :])
                if event.get("type") == "stepped":
                    step_times.append(time.perf_counter())
                elif event.get("type") == "snapshot":
                    snapshot = event.get("state")
                elif event.get("type") == "error":
                    error = event.get("message", "unknown harness error")
            return_code = process.wait()
        wall = time.perf_counter() - started
        if return_code != 0 or error:
            raise RuntimeError(f"rendered wheel benchmark failed for {variant}/{count}: {error}\n{log_path.read_text(errors='replace')}")
        if len(step_times) != frames:
            raise RuntimeError(f"executed {len(step_times)} of {frames} steps for {variant}/{count}")
        intervals = [(b - a) * 1000.0 for a, b in zip(step_times, step_times[1:])][5:]
        finite = snapshot is not None and snapshot.get("tick") == frames
        particles = 0
        if snapshot:
            finite = finite and len(snapshot.get("soft_bodies", [])) == count
            for body in snapshot.get("soft_bodies", []):
                particles += body.get("particle_count", 0)
                finite = finite and body.get("particle_finite", False)
                finite = finite and body.get("render_mesh", {}).get("finite", False)
        if not finite or not intervals or particles == 0:
            raise RuntimeError(f"incomplete/non-finite rendered result for {variant}/{count}")
        median = statistics.median(intervals)
        return {
            "count": count,
            "variant": variant,
            "render": True,
            "width": width,
            "height": height,
            "frames_measured": len(intervals),
            "particles": particles,
            "median_frame_ms": median,
            "p95_frame_ms": percentile(intervals, 0.95),
            "max_frame_ms": max(intervals),
            "median_fps": 1000.0 / median if median > 0 else None,
            "finite": finite,
            "wall_seconds": wall,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/racetral")
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/soft_wheels/benchmark-render.json")
    arguments = parser.parse_args()
    binary = arguments.binary.resolve()
    if not binary.is_file():
        parser.error(f"binary does not exist: {binary}; build it first")
    results = []
    for variant in arguments.variants:
        for count in arguments.counts:
            result = run_one(binary, count, variant, arguments.frames, arguments.width, arguments.height)
            results.append(result)
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(json.dumps(results, indent=2) + "\n")
            print(json.dumps(result), flush=True)
    print(f"wrote {len(results)} rendered soft wheel results to {arguments.output}")


if __name__ == "__main__":
    main()
