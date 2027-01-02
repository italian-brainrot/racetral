#!/usr/bin/env python3
"""Measure pure deformation-world step time through the headless harness.

Unlike benchmark_deformation.py, this does not pump a rendered or update-loop
frame for every physics step. The harness's benchmark_deformation command
spawns a grid of models and times World::step directly. The resulting step_ms
and max_step_ms are physics-only measurements, not rendered FPS.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("classic_coupe", "light_aircraft", "tube_buggy")
VARIANTS = ("vbd_mesh", "particle_xpbd", "shape_matching")


def make_scenario(model: str, count: int, variant: str, ticks: int) -> dict:
    if not 1 <= count <= 256:
        raise ValueError("count must be in 1..=256")
    if ticks <= 0:
        raise ValueError("ticks must be positive")
    return {
        "name": f"direct-deformation-{model}-{count}-{variant}",
        "tick_rate": 60,
        "gravity": [0, 0, 0],
        "commands": [
            {
                "type": "benchmark_deformation",
                "model": model,
                "count": count,
                "ticks": ticks,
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
                "columns": 4,
                "spacing": 12.0 if model == "light_aircraft" else 6.0,
            },
            {"type": "quit"},
        ],
    }


def run_one(binary: Path, model: str, count: int, variant: str, ticks: int) -> dict:
    scenario = make_scenario(model, count, variant, ticks)
    started = time.perf_counter()
    process = subprocess.run(
        [str(binary), "--no-render", "--scenario", "-"],
        cwd=ROOT,
        input=json.dumps(scenario),
        text=True,
        capture_output=True,
        check=False,
    )
    wall_seconds = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(
            f"direct benchmark failed for {model}/{count}/{variant}:\n"
            f"{process.stdout}\n{process.stderr}"
        )
    event = None
    for line in process.stdout.splitlines():
        if not line.startswith("RACETRAL_EVENT "):
            continue
        candidate = json.loads(line[len("RACETRAL_EVENT ") :])
        if candidate.get("type") == "deformation_benchmark_complete":
            event = candidate
    if event is None or not event.get("finite", False):
        raise RuntimeError(
            f"missing or non-finite direct benchmark result for "
            f"{model}/{count}/{variant}: {process.stdout}\n{process.stderr}"
        )
    event["wall_seconds"] = wall_seconds
    return event


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/racetral")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--ticks", type=int, default=120)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/deformation/performance-direct.json"
    )
    arguments = parser.parse_args()
    if arguments.ticks <= 0:
        parser.error("--ticks must be positive")
    if any(not 1 <= count <= 256 for count in arguments.counts):
        parser.error("--counts values must be in 1..=256")
    binary = arguments.binary.resolve()
    if not binary.is_file():
        parser.error(f"binary does not exist: {binary}; build it first")

    results = []
    for model in arguments.models:
        for variant in arguments.variants:
            for count in arguments.counts:
                result = run_one(binary, model, count, variant, arguments.ticks)
                results.append(result)
                arguments.output.parent.mkdir(parents=True, exist_ok=True)
                arguments.output.write_text(json.dumps(results, indent=2) + "\n")
                print(json.dumps(result), flush=True)
    print(f"wrote {len(results)} direct physics results to {arguments.output}")


if __name__ == "__main__":
    main()
