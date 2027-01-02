#!/usr/bin/env python3
"""Capture slow-motion pole and 45-degree wall impact comparisons.

The scenarios are ordinary Racetral headless JSON scenarios. Physics ticks are
advanced only by the scenario API and images are captured by the in-engine
screenshot command; no window manager or synthetic input is involved. FFmpeg
only encodes the captured PNG sequence and does not interpolate the motion.

The models are dynamic soft bodies with gravity enabled. They start above the
floor so the approach does not crush them before the obstacle, and the captured
clips end shortly after impact to show the resulting rotation and deformation.
There is deliberately no artificial settling phase or capture-only gravity
change. By default this renders every supplied model with all three deformation
variants for both impact setups. Use --model, --variant, or --scenario to limit
a run. The output includes individual MP4s, source scenarios, frame PNGs,
snapshots, logs, and a manifest. Three-way comparison MP4s are made when all
variants for a model/scenario are present in the same invocation.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import struct
import subprocess
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

if __package__:
    from .modeling.validate_models import (
        identity_matrix,
        multiply_matrices,
        node_matrix,
        read_glb,
        transform_point,
    )
    from .pole_impact_screenshots import (
        MODEL_START_HEIGHT,
        MODELS as POLE_MODELS,
        POLE_IMPACT_SPEED,
        VARIANTS,
        check_snapshot,
        make_scenario as make_pole_screenshot_scenario,
    )
else:
    from modeling.validate_models import (
        identity_matrix,
        multiply_matrices,
        node_matrix,
        read_glb,
        transform_point,
    )
    from pole_impact_screenshots import (
        MODEL_START_HEIGHT,
        MODELS as POLE_MODELS,
        POLE_IMPACT_SPEED,
        VARIANTS,
        check_snapshot,
        make_scenario as make_pole_screenshot_scenario,
    )

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("pole", "wall45")
TICK_RATE = 60
WALL_IMPACT_SPEED = 24.0
POLE_POST_IMPACT_TICKS = 12
WALL_POST_IMPACT_TICKS = 24
EARLY_CAPTURE_TICKS = 60
TAIL_CAPTURE_STRIDE = 6
FINAL_HOLD_FRAMES = 15
WALL_ANGLE_DEGREES = 45.0
WALL_APPROACH_DISTANCE = 4.0
WALL_HALF_HEIGHT = 3.0
WALL_HALF_THICKNESS = 0.25
WALL_IMPACT_FRAME_DELAY_TICKS = 2
POLE_RADIUS = 0.12


def glb_binary_chunk(path: Path) -> bytes:
    data = path.read_bytes()
    offset = 12
    while offset < len(data):
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk = data[offset : offset + chunk_length]
        offset += chunk_length
        if chunk_type == 0x004E4942:  # BIN
            return chunk
    raise ValueError(f"GLB has no binary chunk: {path}")


@lru_cache(maxsize=None)
def rotated_z_extrema(model: str, angle_degrees: float) -> tuple[float, float]:
    """Return actual root-local Z extrema after a Y-axis rotation.

    The spawn origin is not necessarily the geometric center, and swept wings
    and rounded bodywork do not occupy the corners of their AABB. Reading the
    real vertices avoids placing an impact using an overly large rectangle.
    """
    path = ROOT / "assets/models" / f"{model}.glb"
    document = read_glb(path)
    binary = glb_binary_chunk(path)
    nodes = document.get("nodes", [])
    angle = math.radians(angle_degrees)
    sine = math.sin(angle)
    cosine = math.cos(angle)
    minimum = math.inf
    maximum = -math.inf
    children = {child for node in nodes for child in node.get("children", [])}
    scene_index = document.get("scene", 0)
    scene_roots = document.get("scenes", [{}])[scene_index].get("nodes", [])
    if not scene_roots:
        scene_roots = [i for i in range(len(nodes)) if i not in children]

    def read_positions(accessor_index: int):
        accessor = document["accessors"][accessor_index]
        if accessor.get("componentType") != 5126 or accessor.get("type") != "VEC3":
            raise ValueError(f"{model}: POSITION must be an F32 VEC3 accessor")
        view = document["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        stride = view.get("byteStride", 12)
        for index in range(accessor["count"]):
            yield struct.unpack_from("<fff", binary, start + index * stride)

    def visit(node_index: int, parent: list[list[float]]) -> None:
        nonlocal minimum, maximum
        node = nodes[node_index]
        world = multiply_matrices(parent, node_matrix(node))
        if "mesh" in node:
            for primitive in document["meshes"][node["mesh"]].get("primitives", []):
                if primitive.get("mode", 4) != 4:
                    continue
                for local in read_positions(primitive["attributes"]["POSITION"]):
                    point = transform_point(world, local)
                    rotated_z = -sine * point[0] + cosine * point[2]
                    minimum = min(minimum, rotated_z)
                    maximum = max(maximum, rotated_z)
        for child in node.get("children", []):
            visit(child, world)

    for root in scene_roots:
        visit(root, identity_matrix())
    if not math.isfinite(minimum) or not math.isfinite(maximum):
        raise ValueError(f"{model}: no readable mesh vertices")
    return minimum, maximum


def pole_timing(model: str) -> dict[str, float | int]:
    config = POLE_MODELS[model]
    # The GLB forward direction is -Z. Use the actual foremost vertex, not a
    # centered bounding-box assumption, to estimate nominal pole contact.
    minimum_z, _ = rotated_z_extrema(model, 0.0)
    contact_center_z = POLE_RADIUS - minimum_z
    distance = config["start_z"] - contact_center_z
    contact_tick = distance / POLE_IMPACT_SPEED * TICK_RATE
    reference_tick = int(config["capture_tick"])
    final_tick = (
        max(reference_tick, math.ceil(contact_tick)) + POLE_POST_IMPACT_TICKS
    )
    return {
        "contact_tick": contact_tick,
        "reference_tick": reference_tick,
        "final_tick": final_tick,
        "impact_speed_m_s": POLE_IMPACT_SPEED,
    }


def wall_setup(model: str) -> dict:
    """Return a 45-degree approach aimed at the near face of a Z wall.

    The wall plane is X/Y at Z=0. The car's local forward direction and its
    velocity are both rotated +45 degrees around Y. Thus the trajectory is
    45 degrees to the wall plane (and also 45 degrees to its normal). The
    actual-mesh support places nominal source contact at tick 10 after a
    4 m approach at 24 m/s. The collision LOD/contact skin activates at tick
    12 in the current assets, so the saved impact frame is two ticks later.
    """
    angle = math.radians(WALL_ANGLE_DEGREES)
    sine = math.sin(angle)
    cosine = math.cos(angle)
    # RotY(+angle) maps local -Z to (-sin, 0, -cos). The nearest vertex to
    # the wall determines contact; the spawn origin need not be centered.
    minimum_z, maximum_z = rotated_z_extrema(model, WALL_ANGLE_DEGREES)
    contact_z = WALL_HALF_THICKNESS - minimum_z
    support_z = -minimum_z
    approach = WALL_APPROACH_DISTANCE
    start = [
        approach * sine,
        MODEL_START_HEIGHT,
        contact_z + approach * cosine,
    ]
    forward = [-sine, 0.0, -cosine]
    velocity = [WALL_IMPACT_SPEED * component for component in forward]
    half_angle = angle / 2
    rotation = [0.0, math.sin(half_angle), 0.0, math.cos(half_angle)]
    # These angled poses are retained as reference data for older callers.
    # Video capture uses impact_camera below.
    camera = (
        {
            "position": [-12.0, 13.0, 14.0],
            "target": [0.0, 2.5, 3.0],
        }
        if model == "light_aircraft"
        else {
            "position": [-10.0, 11.0, 12.0],
            "target": [0.0, 2.0, 2.0],
        }
    )
    return {
        "start": start,
        "velocity": velocity,
        "rotation": rotation,
        "camera": camera,
        "contact_tick": approach / WALL_IMPACT_SPEED * TICK_RATE,
        "reference_tick": round(approach / WALL_IMPACT_SPEED * TICK_RATE)
        + WALL_IMPACT_FRAME_DELAY_TICKS,
        "final_tick": round(approach / WALL_IMPACT_SPEED * TICK_RATE)
        + WALL_IMPACT_FRAME_DELAY_TICKS
        + WALL_POST_IMPACT_TICKS,
        "contact_z": contact_z,
        "support_z": support_z,
        "rotated_min_z": minimum_z,
        "rotated_max_z": maximum_z,
        "impact_speed_m_s": WALL_IMPACT_SPEED,
    }


def base_spawns(model: str, variant: str) -> list[dict]:
    """Reuse the pole driver's floor, obstacle, and solver settings."""
    scenario = make_pole_screenshot_scenario(model, variant)
    return copy.deepcopy(scenario["commands"][:3])


def impact_camera(model: str, scenario_kind: str) -> dict:
    """Use an angled view so pitch/roll, not just yaw, is visible."""
    if scenario_kind == "wall45":
        if model == "light_aircraft":
            return {
                "position": [-12.0, 13.0, 14.0],
                "target": [0.0, 2.5, 3.0],
            }
        return {
            "position": [-10.0, 11.0, 12.0],
            "target": [0.0, 2.0, 2.0],
        }
    if model == "light_aircraft":
        return {
            "position": [6.0, 12.0, -7.0],
            "target": [0.0, 2.0, 2.0],
        }
    return {
        "position": [5.0, 10.0, -6.0],
        "target": [0.0, 2.0, 1.0],
    }


def scenario_setup(
    scenario_kind: str, model: str, variant: str
) -> tuple[list[dict], dict, dict, dict | None]:
    if scenario_kind not in SCENARIOS:
        raise ValueError(f"unknown impact scenario: {scenario_kind}")
    if scenario_kind == "pole":
        timing = pole_timing(model)
        return (
            base_spawns(model, variant),
            impact_camera(model, scenario_kind),
            timing,
            None,
        )

    setup = wall_setup(model)
    floor, _, model_spawn = base_spawns(model, variant)
    wall = {
        "type": "spawn",
        "id": "wall",
        "shape": {
            "type": "box",
            "half_extents": [10.0, WALL_HALF_HEIGHT, WALL_HALF_THICKNESS],
        },
        "body": {
            "static": True,
            "position": [0.0, WALL_HALF_HEIGHT, 0.0],
            "friction": 0.8,
        },
        "color": [0.42, 0.45, 0.5, 1.0],
    }
    model_spawn["body"].update(
        {
            "position": setup["start"],
            "rotation": setup["rotation"],
            "linear_velocity": setup["velocity"],
            "gravity_scale": 1.0,
        }
    )
    return (
        [floor, wall, model_spawn],
        impact_camera(model, scenario_kind),
        setup,
        setup,
    )


def impact_timing(scenario_kind: str, model: str) -> dict:
    if scenario_kind == "pole":
        return pole_timing(model)
    if scenario_kind == "wall45":
        return wall_setup(model)
    raise ValueError(f"unknown impact scenario: {scenario_kind}")


def capture_ticks(
    reference_tick: int,
    final_tick: int,
    capture_every: int = 1,
    required_ticks=(),
) -> list[int]:
    """Return source ticks, retaining full-rate approach/impact samples.

    Non-unit capture rates start with a regular grid. Required key ticks are
    added in either mode; playback_quantum below handles any resulting mixed
    intervals without changing simulation time.
    """
    if capture_every <= 0 or TICK_RATE % capture_every:
        raise ValueError("capture_every must be a positive divisor of 60")
    if not 0 <= reference_tick <= final_tick:
        raise ValueError("impact and final ticks must be ordered")
    if capture_every == 1:
        early_end = min(reference_tick + EARLY_CAPTURE_TICKS, final_tick)
        ticks = set(range(0, early_end + 1))
        ticks.update(range(early_end, final_tick + 1, TAIL_CAPTURE_STRIDE))
    else:
        ticks = set(range(0, final_tick + 1, capture_every))
    ticks.update(required_ticks)
    ticks.update({0, reference_tick, final_tick})
    return sorted(tick for tick in ticks if 0 <= tick <= final_tick)


def playback_quantum(ticks: list[int]) -> int:
    """Greatest common tick interval for constant-rate hard-link playback."""
    quantum = 0
    for current, following in zip(ticks, ticks[1:]):
        quantum = math.gcd(quantum, following - current)
    return quantum or 1


def geometry_delta(current: dict, earlier: dict) -> dict[str, float | None]:
    """Measure center, bounds, and exact particle motion between snapshots."""
    body = current["soft_bodies"][0]
    old_body = earlier["soft_bodies"][0]
    center_delta = math.dist(body["particle_center"], old_body["particle_center"])
    aabb_delta = 0.0
    for key in ("current_aabb", "particle_aabb"):
        for bound in ("min", "max"):
            for current_value, old_value in zip(
                body[key][bound], old_body[key][bound]
            ):
                aabb_delta = max(aabb_delta, abs(current_value - old_value))

    positions = body.get("particle_positions")
    old_positions = old_body.get("particle_positions")
    particle_delta = None
    if positions is not None and old_positions is not None:
        if len(positions) != len(old_positions):
            raise RuntimeError("particle count changed between snapshots")
        particle_delta = max(
            (
                math.dist(position, old_position)
                for position, old_position in zip(positions, old_positions)
            ),
            default=0.0,
        )
    return {
        "center": center_delta,
        "aabb": aabb_delta,
        "particle": particle_delta,
    }


def make_scenario(
    scenario_kind: str,
    model: str,
    variant: str,
    capture_every: int = 1,
    timing_override: dict | None = None,
    ticks_override: list[int] | None = None,
) -> tuple[dict, dict]:
    if capture_every <= 0 or TICK_RATE % capture_every:
        raise ValueError("capture_every must be a positive divisor of 60")
    spawns, camera, timing, setup = scenario_setup(scenario_kind, model, variant)
    if timing_override is not None:
        timing = {**timing, **timing_override}

    reference_tick = int(timing["reference_tick"])
    final_tick = int(timing["final_tick"])
    if not 0 <= reference_tick <= final_tick:
        raise ValueError("impact and final ticks must be ordered")
    required_ticks = {0, reference_tick, final_tick}
    if ticks_override is None:
        ticks = capture_ticks(
            reference_tick,
            final_tick,
            capture_every,
            required_ticks,
        )
    else:
        ticks = sorted(set(ticks_override))
        missing = required_ticks.difference(ticks)
        if missing or not ticks or ticks[0] != 0 or ticks[-1] != final_tick:
            raise ValueError(
                f"capture schedule does not contain required ticks {sorted(missing)}"
            )
    quantum = playback_quantum(ticks)

    snapshot_specs = [
        ("rest", 0),
        ("impact", reference_tick),
        ("final", final_tick),
    ]
    commands = copy.deepcopy(spawns)
    frames = []
    for index, tick in enumerate(ticks):
        for name, snapshot_tick in snapshot_specs:
            if snapshot_tick == tick:
                commands.append(
                    {
                        "type": "snapshot",
                        "path": f"{name}.json",
                        "include_particles": True,
                    }
                )
        frame_path = f"frames/frame_{index:04d}.png"
        commands.append({"type": "screenshot", "path": frame_path})
        if index + 1 < len(ticks):
            delta = ticks[index + 1] - tick
            if delta % quantum:
                raise AssertionError("playback quantum does not divide a capture interval")
            repeat = delta // quantum
        else:
            repeat = FINAL_HOLD_FRAMES
        if repeat <= 0:
            raise ValueError("capture intervals must produce positive playback repeats")
        frames.append(
            {
                "index": index,
                "tick": tick,
                "path": frame_path,
                "playback_repeat": repeat,
            }
        )
        if tick != final_tick:
            commands.append({"type": "step", "ticks": ticks[index + 1] - tick})
    assert ticks[-1] == final_tick
    commands.append({"type": "quit"})

    scenario = {
        "name": f"{scenario_kind}-impact-{model}-{variant}",
        "tick_rate": TICK_RATE,
        "gravity": [0, -9.81, 0],
        "camera": camera,
        "commands": commands,
    }
    metadata = {
        "scenario": scenario_kind,
        "model": model,
        "variant": variant,
        "tick_rate": TICK_RATE,
        "capture_every": capture_every,
        "playback_quantum": quantum,
        "contact_tick": timing["contact_tick"],
        "reference_tick": reference_tick,
        "final_tick": final_tick,
        "frames": frames,
        "captured_frame_count": len(frames),
        "frame_count": sum(frame["playback_repeat"] for frame in frames),
        "final_hold_frames": FINAL_HOLD_FRAMES,
        "camera": camera,
        "start_height_m": MODEL_START_HEIGHT,
        "gravity_scale": 1.0,
    }
    if scenario_kind == "wall45":
        metadata.update(
            {
                "wall_angle_degrees": WALL_ANGLE_DEGREES,
                "approach_distance_m": WALL_APPROACH_DISTANCE,
                "impact_speed_m_s": WALL_IMPACT_SPEED,
                "initial_position": setup["start"],
                "initial_velocity": setup["velocity"],
                "initial_rotation_xyzw": setup["rotation"],
                "wall_contact_z": setup["contact_z"],
            }
        )
    else:
        metadata["impact_speed_m_s"] = POLE_IMPACT_SPEED
    return scenario, metadata


def check_impact_snapshot(path: Path, expected_tick: int, variant: str) -> dict:
    check_snapshot(path, expected_tick)
    state = json.loads(path.read_text())
    body = state["soft_bodies"][0]
    if body.get("variant") != variant:
        raise RuntimeError(f"wrong deformation variant in {path}: {body.get('variant')}")
    if not body.get("particle_velocity_finite", False):
        raise RuntimeError(f"non-finite particle velocity in {path}")
    speed = body.get("max_particle_speed")
    if not isinstance(speed, (int, float)) or not math.isfinite(speed):
        raise RuntimeError(f"non-finite particle speed in {path}")
    if body.get("gravity_scale") != 1.0:
        raise RuntimeError(f"impact model is not gravity-enabled in {path}")
    return state


def escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
        .replace(",", "\\,")
    )


def drawtext(text: str, x: int, y: int, size: int) -> str:
    return (
        f"drawtext=text='{escape_drawtext(text)}':x={x}:y={y}:fontsize={size}:"
        "fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=8"
    )


def encode_video(
    directory: Path,
    frames: list[dict],
    output_fps: Fraction,
    label: str,
    video_path: Path,
) -> None:
    # Materialize constant-rate playback using hard links. Each source frame is
    # repeated for its actual tick interval, so adaptive capture does not alter
    # the requested slow-motion timing.
    playback = directory / "playback"
    if playback.exists():
        shutil.rmtree(playback)
    playback.mkdir()
    encoded_count = 0
    for frame in frames:
        source = directory / frame["path"]
        for _ in range(frame["playback_repeat"]):
            target = playback / f"frame_{encoded_count:05d}.png"
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
            encoded_count += 1
    filter_graph = drawtext(label, 24, 24, 28)
    arguments = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        str(output_fps),
        "-start_number",
        "0",
        "-i",
        str(playback / "frame_%05d.png"),
        "-frames:v",
        str(encoded_count),
        "-vf",
        filter_graph,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video_path),
    ]
    with (directory / "ffmpeg.log").open("w") as log:
        completed = subprocess.run(
            arguments, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    if completed.returncode != 0:
        raise RuntimeError(f"FFmpeg failed for {video_path}; see {directory / 'ffmpeg.log'}")


def probe_video(path: Path) -> dict:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(completed.stdout).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"expected one video stream in {path}: {streams}")
    return streams[0]


def run_one(
    binary: Path,
    scenario_kind: str,
    model: str,
    variant: str,
    output: Path,
    width: int,
    height: int,
    capture_every: int,
    slow_motion: int,
    timing: dict | None = None,
    ticks_override: list[int] | None = None,
) -> dict:
    if timing is None:
        timing = impact_timing(scenario_kind, model)
    directory = output / scenario_kind / model / variant
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    scenario, metadata = make_scenario(
        scenario_kind,
        model,
        variant,
        capture_every=capture_every,
        timing_override=timing,
        ticks_override=ticks_override,
    )
    scenario_path = directory / "scenario.json"
    scenario_path.write_text(json.dumps(scenario, indent=2) + "\n")
    output_fps = Fraction(
        TICK_RATE, metadata["playback_quantum"] * slow_motion
    )
    if output_fps <= 0:
        raise ValueError("slow-motion factor produces a non-positive frame rate")
    metadata["output_fps"] = str(output_fps)
    metadata["slow_motion_factor"] = float(
        Fraction(TICK_RATE, metadata["playback_quantum"] * output_fps)
    )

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
            f"impact capture failed for {scenario_kind}/{model}/{variant}; "
            f"see {log_path}\n{log_path.read_text(errors='replace')}"
        )

    frame_by_tick = {frame["tick"]: frame for frame in metadata["frames"]}
    key_ticks = [
        ("rest", 0),
        ("impact", metadata["reference_tick"]),
        ("final", metadata["final_tick"]),
    ]
    states = {}
    for name, tick in key_ticks:
        snapshot = directory / f"{name}.json"
        image = directory / "frames" / Path(frame_by_tick[tick]["path"]).name
        if (
            not snapshot.is_file()
            or not image.is_file()
            or image.stat().st_size == 0
        ):
            raise RuntimeError(
                f"missing capture for {scenario_kind}/{model}/{variant}: {name}"
            )
        state = check_impact_snapshot(snapshot, tick, variant)
        states[name] = state
        if name == "impact" and state.get("soft_body_contacts", 0) <= 0:
            raise RuntimeError(
                f"impact tick {tick} has no contacts for "
                f"{scenario_kind}/{model}/{variant}; adjust the reference tick"
            )
        metadata[f"{name}_soft_body_contacts"] = state.get("soft_body_contacts", 0)
        metadata[f"{name}_max_particle_speed"] = state["soft_bodies"][0].get(
            "max_particle_speed"
        )

    expected_frames = metadata["frames"]
    actual_frames = sorted((directory / "frames").glob("frame_*.png"))
    if len(actual_frames) != len(expected_frames) or any(
        path.stat().st_size == 0 for path in actual_frames
    ):
        raise RuntimeError(
            f"expected {len(expected_frames)} non-empty source frames for "
            f"{scenario_kind}/{model}/{variant}, found {len(actual_frames)}"
        )
    video_path = directory / "impact.mp4"
    label = (
        f"{scenario_kind} | {variant} | "
        f"{metadata['slow_motion_factor']:g}x slow motion"
    )
    encode_video(directory, expected_frames, output_fps, label, video_path)
    probe = probe_video(video_path)
    if (
        probe.get("codec_name") != "h264"
        or int(probe.get("nb_frames", 0)) != metadata["frame_count"]
        or int(probe.get("width", 0)) != width
        or int(probe.get("height", 0)) != height
        or Fraction(probe.get("avg_frame_rate", "0/1")) != output_fps
    ):
        raise RuntimeError(f"unexpected encoded video metadata for {video_path}: {probe}")
    metadata.update(
        {
            "directory": str(directory),
            "video": str(video_path),
            "video_probe": probe,
            "scenario_path": str(scenario_path),
            "process_log": str(log_path),
        }
    )
    print(
        json.dumps({key: value for key, value in metadata.items() if key != "frames"}),
        flush=True,
    )
    return metadata


def make_comparison(
    scenario_kind: str, model: str, results: list[dict], output: Path
) -> dict | None:
    by_variant = {result["variant"]: result for result in results}
    if set(by_variant) != set(VARIANTS):
        return None
    schedules = [
        [(frame["tick"], frame["playback_repeat"]) for frame in result["frames"]]
        for result in results
    ]
    if any(schedule != schedules[0] for schedule in schedules[1:]):
        raise RuntimeError(
            f"variants do not share a capture/playback timeline for {scenario_kind}/{model}"
        )
    for key in ("reference_tick", "final_tick", "playback_quantum", "output_fps", "frame_count"):
        if len({result[key] for result in results}) != 1:
            raise RuntimeError(f"variants disagree on {key} for {scenario_kind}/{model}")

    directory = output / scenario_kind / model
    inputs = []
    filters = []
    for index, variant in enumerate(VARIANTS):
        inputs.extend(["-i", by_variant[variant]["video"]])
        filters.append(f"[{index}:v]scale=640:360,setsar=1[v{index}]")
    filters.append(
        "[v0][v1][v2]xstack=inputs=3:layout=0_0|640_0|1280_0[stack]"
    )
    filters.append("[stack]pad=1920:420:0:60:black[padded]")
    slow_motion = results[0]["slow_motion_factor"]
    filters.append(
        "[padded]"
        + drawtext(
            f"{scenario_kind} | {model} | {slow_motion:g}x slow motion",
            24,
            16,
            26,
        )
        + "[out]"
    )
    video_path = directory / "comparison.mp4"
    arguments = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        *inputs,
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[out]",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-shortest",
        str(video_path),
    ]
    with (directory / "comparison-ffmpeg.log").open("w") as log:
        completed = subprocess.run(
            arguments, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"comparison encoding failed for {scenario_kind}/{model}; "
            f"see {directory / 'comparison-ffmpeg.log'}"
        )
    probe = probe_video(video_path)
    if (
        int(probe.get("nb_frames", 0)) != results[0]["frame_count"]
        or int(probe.get("width", 0)) != 1920
        or int(probe.get("height", 0)) != 420
        or Fraction(probe.get("avg_frame_rate", "0/1"))
        != Fraction(results[0]["output_fps"])
    ):
        raise RuntimeError(
            f"unexpected comparison metadata for {video_path}: {probe}"
        )
    result = {
        "scenario": scenario_kind,
        "model": model,
        "video": str(video_path),
        "variants": list(VARIANTS),
        "frame_count": results[0]["frame_count"],
        "playback_quantum": results[0]["playback_quantum"],
        "output_fps": results[0]["output_fps"],
        "video_probe": probe,
    }
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/racetral")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/deformation/impact_videos"
    )
    parser.add_argument("--scenario", choices=("both", *SCENARIOS), default="both")
    parser.add_argument("--model", choices=sorted(POLE_MODELS))
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--capture-every", type=int, default=1)
    parser.add_argument("--slow-motion", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.width <= 0 or arguments.height <= 0:
        parser.error("image dimensions must be positive")
    if arguments.capture_every <= 0 or TICK_RATE % arguments.capture_every:
        parser.error("--capture-every must be a positive divisor of 60")
    if arguments.slow_motion <= 0:
        parser.error("--slow-motion must be positive")
    binary = arguments.binary.resolve()
    if not binary.is_file():
        parser.error(f"binary does not exist: {binary}; build it first")
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            parser.error(f"{tool} is required to encode and validate videos")

    scenarios = list(SCENARIOS) if arguments.scenario == "both" else [arguments.scenario]
    models = [arguments.model] if arguments.model else list(POLE_MODELS)
    variants = [arguments.variant] if arguments.variant else list(VARIANTS)
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    videos = []
    comparisons = []

    def write_manifest() -> None:
        (output / "manifest.json").write_text(
            json.dumps({"videos": videos, "comparisons": comparisons}, indent=2) + "\n"
        )

    for scenario_kind in scenarios:
        for model in models:
            timings = {
                variant: impact_timing(scenario_kind, model) for variant in variants
            }
            references = {int(item["reference_tick"]) for item in timings.values()}
            if len(references) != 1:
                raise RuntimeError(
                    f"variants require different impact ticks for {scenario_kind}/{model}"
                )
            common_reference = references.pop()
            post_impact_ticks = (
                POLE_POST_IMPACT_TICKS
                if scenario_kind == "pole"
                else WALL_POST_IMPACT_TICKS
            )
            common_final = common_reference + post_impact_ticks
            required_ticks = {0, common_reference, common_final}
            # Every variant gets this exact source schedule and playback repeat
            # map, so xstack compares the same simulation tick at every frame.
            shared_ticks = capture_ticks(
                common_reference,
                common_final,
                arguments.capture_every,
                required_ticks,
            )
            scenario_results = []
            for variant in variants:
                timing = dict(timings[variant])
                timing["reference_tick"] = common_reference
                timing["final_tick"] = common_final
                result = run_one(
                    binary,
                    scenario_kind,
                    model,
                    variant,
                    output,
                    arguments.width,
                    arguments.height,
                    arguments.capture_every,
                    arguments.slow_motion,
                    timing=timing,
                    ticks_override=shared_ticks,
                )
                videos.append(result)
                scenario_results.append(result)
                write_manifest()
            comparison = make_comparison(
                scenario_kind, model, scenario_results, output
            )
            if comparison:
                comparisons.append(comparison)
                write_manifest()
    print(
        f"wrote {len(videos)} individual videos and "
        f"{len(comparisons)} comparisons to {output}"
    )


if __name__ == "__main__":
    main()
