#!/usr/bin/env python3
"""Benchmark attached soft-wheel variants through the headless physics API.

Each run clears to a fresh world, spawns a floor and a grid of driven wheel
carriers/tires, then times World::step directly. These are solver timings, not
rendered FPS. Use the video driver for visual comparisons and a separate
rendered-loop measurement for gameplay frame rate.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("vbd_mesh", "particle_xpbd", "shape_matching")


def deformation_settings() -> dict:
    return {
        "target_spacing": 0.5,
        "max_particles": 256,
        "iterations": 3,
        "substeps": 1,
        "stiffness": 0.5,
        "damping": 0.1,
        "collision_enabled": True,
        "collision_vertex_limit": 4096,
    }


def wheel_settings(stiffness: float = 500.0, max_deflection: float = 0.35) -> dict:
    return {
        "radial_segments": 32,
        "width_rows": 3,
        "contact_skin": 0.002,
        "max_deflection_ratio": max_deflection,
        "recovery_rate": 8.0,
        "contact_stiffness": stiffness,
        "contact_damping_ratio": 1.0,
        "contact_compliance": 0.25,
        "positional_correction": 0.45,
    }


def make_scenario(
    count: int,
    variant: str,
    ticks: int,
    *,
    radius: float = 0.5,
    half_width: float = 0.25,
    mass: float = 20.0,
    friction: float = 1.0,
    spacing: float = 3.0,
    columns: int = 4,
    contact_stiffness: float = 500.0,
    max_deflection: float = 0.35,
) -> dict:
    if not 1 <= count <= 256:
        raise ValueError("count must be in 1..=256")
    if ticks <= 0:
        raise ValueError("ticks must be positive")
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    return {
        "name": f"soft-wheel-benchmark-{variant}-{count}",
        "tick_rate": 120,
        "gravity": [0, -9.81, 0],
        "commands": [
            {
                "type": "benchmark_soft_wheel",
                "count": count,
                "ticks": ticks,
                "variant": variant,
                "settings": deformation_settings(),
                "wheel_settings": wheel_settings(contact_stiffness, max_deflection),
                "columns": columns,
                "spacing": spacing,
                "radius": radius,
                "half_width": half_width,
                "mass": mass,
                "friction": friction,
            },
            {"type": "quit"},
        ],
    }


def run_one(
    binary: Path,
    count: int,
    variant: str,
    ticks: int,
    **options,
) -> dict:
    scenario = make_scenario(count, variant, ticks, **options)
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
            f"soft wheel benchmark failed for {variant}/{count}:\n"
            f"{process.stdout}\n{process.stderr}"
        )
    event = None
    for line in process.stdout.splitlines():
        if not line.startswith("RACETRAL_EVENT "):
            continue
        candidate = json.loads(line[len("RACETRAL_EVENT ") :])
        if candidate.get("type") == "soft_wheel_benchmark_complete":
            event = candidate
    if event is None or not event.get("finite", False):
        raise RuntimeError(
            f"missing or non-finite soft wheel result for {variant}/{count}: "
            f"{process.stdout}\n{process.stderr}"
        )
    event["wall_seconds"] = wall_seconds
    event["options"] = options
    return event


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/racetral")
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--ticks", type=int, default=60)
    parser.add_argument("--radius", type=float, default=0.5)
    parser.add_argument("--half-width", type=float, default=0.25)
    parser.add_argument("--mass", type=float, default=20.0)
    parser.add_argument("--friction", type=float, default=1.0)
    parser.add_argument("--spacing", type=float, default=3.0)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--contact-stiffness", type=float, default=500.0)
    parser.add_argument("--max-deflection", type=float, default=0.35)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/soft_wheels/benchmark.json")
    arguments = parser.parse_args()
    if arguments.ticks <= 0:
        parser.error("--ticks must be positive")
    if any(not 1 <= count <= 256 for count in arguments.counts):
        parser.error("--counts values must be in 1..=256")
    binary = arguments.binary.resolve()
    if not binary.is_file():
        parser.error(f"binary does not exist: {binary}; build it first")
    options = {
        "radius": arguments.radius,
        "half_width": arguments.half_width,
        "mass": arguments.mass,
        "friction": arguments.friction,
        "spacing": arguments.spacing,
        "columns": arguments.columns,
        "contact_stiffness": arguments.contact_stiffness,
        "max_deflection": arguments.max_deflection,
    }
    results = []
    for variant in arguments.variants:
        for count in arguments.counts:
            result = run_one(binary, count, variant, arguments.ticks, **options)
            results.append(result)
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(json.dumps(results, indent=2) + "\n")
            print(json.dumps(result), flush=True)
    print(f"wrote {len(results)} soft wheel results to {arguments.output}")


if __name__ == "__main__":
    main()
