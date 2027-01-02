#!/usr/bin/env python3
"""Render elevated pole-impact comparisons for every model and variant.

Each run uses Racetral's scenario API: a dynamic GLB approaches a static
cylinder pole with gravity enabled, then the harness captures rest and impact
PNGs plus JSON snapshots. The model starts above the floor so the approach
does not crush it before the pole hit. The script does not create a window or
inject input; run it with a GPU available and use the release binary for
consistent results.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("vbd_mesh", "particle_xpbd", "shape_matching")
POLE_IMPACT_SPEED = 6.0
MODEL_START_HEIGHT = 2.0
POLE_HALF_HEIGHT = 3.0
MODELS = {
    "classic_coupe": {
        "start_z": 3.0,
        "capture_tick": 24,
        "camera": {"position": [5.0, 10.0, -6.0], "target": [0.0, 2.0, 1.0]},
    },
    "light_aircraft": {
        "start_z": 5.0,
        "capture_tick": 27,
        "camera": {"position": [6.0, 12.0, -7.0], "target": [0.0, 2.0, 2.0]},
    },
    "tube_buggy": {
        "start_z": 3.5,
        "capture_tick": 24,
        "camera": {"position": [5.0, 10.0, -6.0], "target": [0.0, 2.0, 1.0]},
    },
}


def make_scenario(model: str, variant: str) -> dict:
    config = MODELS[model]
    capture_tick = config["capture_tick"]
    commands = [
        {
            "type": "spawn",
            "id": "floor",
            "shape": {"type": "box", "half_extents": [30, 0.5, 30]},
            "body": {
                "static": True,
                "position": [0, -0.5, 0],
                "friction": 0.8,
            },
            "color": [0.12, 0.16, 0.21, 1],
        },
        {
            "type": "spawn",
            "id": "pole",
            "shape": {
                "type": "cylinder",
                "radius": 0.12,
                "half_height": POLE_HALF_HEIGHT,
            },
            "body": {"static": True, "position": [0, POLE_HALF_HEIGHT, 0]},
            "color": [0.8, 0.35, 0.08, 1],
        },
        {
            "type": "spawn_model",
            "id": "vehicle",
            "model": model,
            "variant": variant,
            "body": {
                "mass": 300,
                "position": [0, MODEL_START_HEIGHT, config["start_z"]],
                "linear_velocity": [0, 0, -POLE_IMPACT_SPEED],
                "gravity_scale": 1,
            },
            "settings": {
                "target_spacing": 0.4,
                "max_particles": 768,
                "iterations": 2,
                "substeps": 1,
                "stiffness": 0.05,
                "damping": 0.08,
                "collision_enabled": True,
            },
        },
        {"type": "step", "ticks": 3},
        {"type": "snapshot", "path": "rest.json"},
        {"type": "screenshot", "path": "rest.png"},
        {"type": "step", "ticks": capture_tick - 3},
        {"type": "snapshot", "path": "impact.json"},
        {"type": "screenshot", "path": "impact.png"},
        {"type": "quit"},
    ]
    return {
        "name": f"pole-impact-{model}-{variant}",
        "tick_rate": 60,
        "gravity": [0, -9.81, 0],
        "camera": config["camera"],
        "commands": commands,
    }


def check_snapshot(path: Path, expected_tick: int) -> None:
    state = json.loads(path.read_text())
    bodies = state.get("soft_bodies", [])
    if state.get("tick") != expected_tick or len(bodies) != 1:
        raise RuntimeError(f"unexpected snapshot state in {path}: {state}")
    body = bodies[0]
    if not body.get("particle_finite"):
        raise RuntimeError(f"non-finite particles in {path}")
    if not body.get("render_mesh", {}).get("finite"):
        raise RuntimeError(f"non-finite render mesh in {path}")
    if not body.get("collision_mesh", {}).get("finite"):
        raise RuntimeError(f"non-finite collision mesh in {path}")


def run_one(
    binary: Path, model: str, variant: str, output: Path, width: int, height: int
) -> dict:
    directory = output / model / variant
    directory.mkdir(parents=True, exist_ok=True)
    scenario = make_scenario(model, variant)
    capture_tick = MODELS[model]["capture_tick"]
    scenario_path = directory / "scenario.json"
    scenario_path.write_text(json.dumps(scenario, indent=2) + "\n")
    log_path = directory / "process.log"
    arguments = [
        str(binary),
        "--headless",
        "--scenario",
        str(scenario_path),
        "--output-dir",
        str(directory),
        "--width",
        str(width),
        "--height",
        str(height),
    ]
    with log_path.open("w") as log:
        completed = subprocess.run(
            arguments,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"pole impact failed for {model}/{variant}; see {log_path}\n"
            + log_path.read_text(errors="replace")
        )
    for name, tick in (("rest", 3), ("impact", capture_tick)):
        snapshot = directory / f"{name}.json"
        image = directory / f"{name}.png"
        if (
            not snapshot.is_file()
            or not image.is_file()
            or image.stat().st_size == 0
        ):
            raise RuntimeError(
                f"missing screenshot/snapshot for {model}/{variant}: {name}"
            )
        check_snapshot(snapshot, tick)
    result = {
        "model": model,
        "variant": variant,
        "capture_tick": capture_tick,
        "directory": str(directory),
        "rest_png": str(directory / "rest.png"),
        "impact_png": str(directory / "impact.png"),
    }
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/racetral")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/deformation/pole_impact"
    )
    parser.add_argument("--model", choices=sorted(MODELS))
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    arguments = parser.parse_args()
    if arguments.width <= 0 or arguments.height <= 0:
        parser.error("image dimensions must be positive")
    binary = arguments.binary.resolve()
    if not binary.is_file():
        parser.error(f"binary does not exist: {binary}; build it first")
    models = [arguments.model] if arguments.model else list(MODELS)
    variants = [arguments.variant] if arguments.variant else list(VARIANTS)
    output = arguments.output.resolve()
    results = [
        run_one(binary, model, variant, output, arguments.width, arguments.height)
        for model in models
        for variant in variants
    ]
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {len(results)} pole-impact comparisons to {output}")


if __name__ == "__main__":
    main()
