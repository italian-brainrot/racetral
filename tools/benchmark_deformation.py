#!/usr/bin/env python3
"""Measure deformable GLB instances through Racetral's real headless loop.

The scenario uses one `step` command per pumped frame. Timestamps are taken
when the harness emits `stepped`, so the intervals include physics, Bevy update,
GPU submission/poll, and (unless --no-render is used) rendering. No window
manager or synthetic input is involved.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("vbd_mesh", "particle_xpbd", "shape_matching")
MODELS = ("classic_coupe", "light_aircraft", "tube_buggy")


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def run_one(
    binary: Path, count: int, variant: str, frames: int, render: bool, model: str
) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"racetral-def-{count}-") as temporary:
        directory = Path(temporary)
        output = directory / "output"
        columns = 4
        # The aircraft is wider than the coupe/buggy; extra spacing prevents
        # unintended soft/soft contacts from dominating its instance benchmark.
        grid_spacing = 12.0 if model == "light_aircraft" else 6.0
        rows = (count + columns - 1) // columns
        commands = [
            {
                "type": "spawn",
                "id": "floor",
                "shape": {"type": "box", "half_extents": [100, 0.5, 100]},
                "body": {"static": True, "position": [0, -0.5, 0], "friction": 0.8},
                "color": [0.04, 0.05, 0.07, 1],
            }
        ]
        for index in range(count):
            column = index % columns
            row = index // columns
            x = (column - (columns - 1) / 2) * grid_spacing
            z = (row - (rows - 1) / 2) * grid_spacing
            commands.append(
                {
                    "type": "spawn_model",
                    "id": f"bench-{index}",
                    "model": model,
                    # Zero gravity keeps the authored layout in place while
                    # still exercising dynamic solver and contact work.
                    "body": {"static": False, "gravity_scale": 0, "position": [x, 0, z]},
                    "variant": variant,
                    "settings": {
                        "target_spacing": 0.5,
                        "max_particles": 512,
                        "iterations": 2,
                        "substeps": 1,
                        "stiffness": 0.2,
                        "damping": 0.05,
                        "collision_enabled": True,
                    },
                }
            )
        commands.extend({"type": "step", "ticks": 1} for _ in range(frames))
        commands.extend(
            [
                {"type": "snapshot", "path": "state.json"},
                {"type": "quit"},
            ]
        )
        scenario = {
            "name": f"deformation-performance-{model}-{count}-{variant}",
            "tick_rate": 60,
            "gravity": [0, 0, 0],
            "camera": {"position": [30, 25, 35], "target": [0, 0, 0]},
            "commands": commands,
        }
        scenario_path = directory / "scenario.json"
        scenario_path.write_text(json.dumps(scenario))
        arguments = [str(binary)]
        arguments.append("--headless" if render else "--no-render")
        arguments.extend(["--scenario", str(scenario_path), "--output-dir", str(output)])
        if render:
            arguments.extend(["--width", "640", "--height", "360"])
        log_path = directory / "process.log"
        step_times: list[float] = []
        snapshot = None
        error = None
        started = time.perf_counter()
        with log_path.open("w+") as log:
            process = subprocess.Popen(
                arguments,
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
            raise RuntimeError(
                f"benchmark failed for count={count}, variant={variant}: {error}\n"
                f"{log_path.read_text(errors='replace')}"
            )
        if len(step_times) != frames:
            raise RuntimeError(
                f"benchmark executed {len(step_times)} of {frames} requested steps "
                f"for model={model}, count={count}, variant={variant}\n"
                f"{log_path.read_text(errors='replace')}"
            )
        intervals = [
            (later - earlier) * 1000.0
            for earlier, later in zip(step_times, step_times[1:])
        ]
        # Discard startup and the first few frames while pipelines compile.
        intervals = intervals[5:]
        particles = 0
        source_vertices = 0
        collision_vertices = 0
        finite = snapshot is not None and snapshot.get("tick") == frames
        if snapshot:
            soft_bodies = snapshot.get("soft_bodies", [])
            finite = finite and len(soft_bodies) == count
            for body in soft_bodies:
                particles += body.get("particle_count", 0)
                finite = finite and body.get("particle_finite", False)
                finite = finite and body.get("render_mesh", {}).get("finite", False)
                finite = finite and body.get("collision_mesh", {}).get("finite", False)
                source_vertices += body.get("render_mesh", {}).get("vertex_count", 0)
                collision_vertices += body.get("collision_mesh", {}).get("vertex_count", 0)
        if particles == 0 or source_vertices == 0 or not intervals:
            finite = False
        if not finite:
            raise RuntimeError(
                f"benchmark produced a non-finite or incomplete state for "
                f"model={model}, count={count}, variant={variant}: {snapshot}\n"
                f"{log_path.read_text(errors='replace')}"
            )
        median = statistics.median(intervals)
        return {
            "count": count,
            "model": model,
            "variant": variant,
            "render": render,
            "columns": columns,
            "grid_spacing": grid_spacing,
            "frames_measured": len(intervals),
            "particles": particles,
            "source_vertices": source_vertices,
            "collision_vertices": collision_vertices,
            "median_frame_ms": median,
            "p95_frame_ms": percentile(intervals, 0.95),
            "max_frame_ms": max(intervals, default=0.0),
            "median_fps": 1000.0 / median if median > 0 else None,
            "finite": finite,
            "wall_seconds": wall,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/debug/racetral")
    parser.add_argument(
        "--counts", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32]
    )
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=["vbd_mesh"])
    parser.add_argument("--model", choices=MODELS, default="classic_coupe")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/deformation/performance-render.json"
    )
    arguments = parser.parse_args()
    if arguments.frames < 8:
        parser.error("--frames must be at least 8 so startup frames can be discarded")
    binary = arguments.binary.resolve()
    if not binary.is_file():
        parser.error(f"binary does not exist: {binary}; build it first")
    results = []
    for variant in arguments.variants:
        for count in arguments.counts:
            result = run_one(
                binary,
                count,
                variant,
                arguments.frames,
                not arguments.no_render,
                arguments.model,
            )
            results.append(result)
            print(json.dumps(result), flush=True)
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
