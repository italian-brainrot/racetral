#!/usr/bin/env python3
"""Capture and encode soft-wheel variant comparisons.

All motion and images come from Racetral's fixed-step headless scenario API.
FFmpeg only assembles the captured PNG sequence; it does not synthesize or
interpolate physics motion. Individual clips and aligned hstack comparisons
are written for each requested scenario.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

if __package__:
    from .soft_wheel_scenarios import VARIANTS, capture_scenario
else:
    from soft_wheel_scenarios import VARIANTS, capture_scenario

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("drop_ramp", "bumpy")


def run_capture(
    binary: Path,
    kind: str,
    variant: str,
    output: Path,
    *,
    stride: int,
    render: bool,
    width: int,
    height: int,
) -> dict:
    scenario, metadata = capture_scenario(kind, variant, stride=stride)
    directory = output / kind / variant
    directory.mkdir(parents=True, exist_ok=True)
    scenario_path = directory / "scenario.json"
    scenario_path.write_text(json.dumps(scenario, indent=2) + "\n")
    command = [str(binary)]
    if render:
        command.append("--headless")
    else:
        command.append("--no-render")
    command.extend(
        [
            "--scenario",
            str(scenario_path),
            "--output-dir",
            str(directory),
            "--width",
            str(width),
            "--height",
            str(height),
        ]
    )
    process = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    (directory / "process.log").write_text(
        "$ " + " ".join(command) + "\n\nSTDOUT\n" + process.stdout + "\nSTDERR\n" + process.stderr
    )
    if process.returncode != 0:
        raise RuntimeError(f"capture failed for {kind}/{variant}; see {directory / 'process.log'}")
    final_snapshot = directory / "snapshots" / f"tick-{metadata['final_tick']:04d}.json"
    if not final_snapshot.is_file():
        raise RuntimeError(f"missing final snapshot for {kind}/{variant}: {final_snapshot}")
    state = json.loads(final_snapshot.read_text())
    validate_state(state, kind, variant)
    metadata["final_state"] = summarize_state(state)
    metadata["render"] = render
    metadata["directory"] = str(directory)
    if render:
        missing = [frame["path"] for frame in metadata["frames"] if not (directory / frame["path"]).is_file()]
        if missing:
            raise RuntimeError(f"missing captured frames for {kind}/{variant}: {missing[:3]}")
        metadata["video"] = encode_video(directory, metadata)
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def validate_state(state: dict, kind: str, variant: str) -> None:
    def check_finite(value, path="state"):
        if isinstance(value, float) and not (-float("inf") < value < float("inf")):
            raise RuntimeError(f"non-finite {path} in {kind}/{variant}")
        if isinstance(value, dict):
            for key, child in value.items():
                check_finite(child, f"{path}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                check_finite(child, f"{path}[{index}]")

    check_finite(state)
    bodies = [body for body in state.get("bodies", []) if body.get("id") == "wheel-core"]
    if len(bodies) != 1:
        raise RuntimeError(f"expected one wheel core in {kind}/{variant}")
    body = bodies[0]
    if body["position"][1] < -0.5 or body["position"][1] > 20.0:
        raise RuntimeError(
            f"wheel left the scenario bounds in {kind}/{variant}: {body['position']}"
        )
    tires = [
        tire
        for tire in state.get("soft_bodies", [])
        if tire.get("id") == "wheel-tire"
    ]
    if len(tires) != 1:
        raise RuntimeError(f"expected one wheel tire in {kind}/{variant}")
    for tire in tires:
        if not tire.get("particle_finite", False) or not tire.get(
            "render_mesh", {}
        ).get("finite", False):
            raise RuntimeError(f"non-finite tire state in {kind}/{variant}")


def summarize_state(state: dict) -> dict:
    body = next(body for body in state["bodies"] if body["id"] == "wheel-core")
    tire = next(body for body in state["soft_bodies"] if body["id"] == "wheel-tire")
    return {
        "position": body["position"],
        "linear_velocity": body["linear_velocity"],
        "angular_velocity": body["angular_velocity"],
        "max_displacement": tire["max_displacement"],
        "particle_count": tire["particle_count"],
        "contacts": state["soft_body_contacts"],
    }


def playback_frames(directory: Path, metadata: dict, output_fps: int) -> list[Path]:
    """Repeat source frames to a constant-rate, slow-motion timeline."""
    frames = metadata["frames"]
    stride = metadata["stride"]
    playback = directory / "playback"
    if playback.exists():
        shutil.rmtree(playback)
    playback.mkdir()
    result = []
    for index, frame in enumerate(frames):
        if index + 1 < len(frames):
            delta = frames[index + 1]["tick"] - frame["tick"]
            repeat = max(1, round(delta / stride))
        else:
            repeat = output_fps  # hold the final pose for one second
        source = directory / frame["path"]
        for _ in range(repeat):
            destination = playback / f"frame-{len(result):05d}.png"
            try:
                os.link(source, destination)
            except OSError:
                shutil.copyfile(source, destination)
            result.append(destination)
    return result


def probe_video(path: Path) -> dict:
    process = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate,duration",
            "-of",
            "json",
            str(path),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    streams = json.loads(process.stdout).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"expected one video stream in {path}: {streams}")
    return streams[0]


def encode_video(directory: Path, metadata: dict, output_fps: int = 15) -> dict:
    frames = playback_frames(directory, metadata, output_fps)
    if not frames:
        raise RuntimeError(f"no frames to encode in {directory}")
    video = directory / "video.mp4"
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(output_fps),
        "-i",
        str(directory / "playback" / "frame-%05d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(video),
    ]
    process = subprocess.run(command, text=True, capture_output=True, check=False)
    if process.returncode != 0:
        (directory / "ffmpeg.log").write_text(process.stdout + process.stderr)
        raise RuntimeError(f"FFmpeg failed for {video}; see {directory / 'ffmpeg.log'}")
    metadata["playback_frame_count"] = len(frames)
    metadata["output_fps"] = output_fps
    metadata["video_probe"] = probe_video(video)
    return {
        "path": str(video),
        "frames": len(frames),
        "fps": output_fps,
        "probe": metadata["video_probe"],
    }


def compare_videos(output: Path, kind: str, variants: list[str]) -> dict | None:
    if len(variants) < 2:
        return None
    inputs = []
    for variant in variants:
        metadata_path = output / kind / variant / "metadata.json"
        if not metadata_path.is_file():
            return None
        metadata = json.loads(metadata_path.read_text())
        if "video" not in metadata:
            return None
        inputs.append(Path(metadata["video"]["path"]))
    destination = output / kind / "comparison.mp4"
    filters = []
    labels = []
    for index, variant in enumerate(variants):
        filters.append(
            f"[{index}:v]drawtext=text='{variant}':x=12:y=12:fontsize=22:"
            f"fontcolor=white:box=1:boxcolor=black@0.55[v{index}]"
        )
        labels.append(f"[v{index}]")
    filters.append("".join(labels) + f"hstack=inputs={len(variants)}")
    command = ["ffmpeg", "-y", "-loglevel", "error"]
    for input_path in inputs:
        command.extend(["-i", str(input_path)])
    command.extend(["-filter_complex", ";".join(filters), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(destination)])
    process = subprocess.run(command, text=True, capture_output=True, check=False)
    if process.returncode != 0:
        (output / kind / "comparison-ffmpeg.log").write_text(process.stdout + process.stderr)
        raise RuntimeError(f"comparison encode failed for {kind}; see {output / kind / 'comparison-ffmpeg.log'}")
    return {"path": str(destination), "variants": variants, "probe": probe_video(destination)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/racetral")
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--scenarios", choices=SCENARIOS, nargs="+", default=list(SCENARIOS))
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/soft_wheels/videos")
    parser.add_argument("--physics-only", action="store_true", help="validate scenes without rendering/encoding")
    parser.add_argument("--skip-existing", action="store_true", help="reuse completed run metadata/videos")
    arguments = parser.parse_args()
    if arguments.stride <= 0 or arguments.fps <= 0:
        parser.error("--stride and --fps must be positive")
    binary = arguments.binary.resolve()
    if not binary.is_file():
        parser.error(f"binary does not exist: {binary}; build it first")
    render = not arguments.physics_only
    manifest = {"runs": [], "comparisons": []}
    for kind in arguments.scenarios:
        for variant in arguments.variants:
            metadata_path = arguments.output / kind / variant / "metadata.json"
            if arguments.skip_existing and metadata_path.is_file():
                metadata = json.loads(metadata_path.read_text())
                if not render or "video" in metadata:
                    print(f"reusing {kind}/{variant}", flush=True)
                    manifest["runs"].append(metadata)
                    (arguments.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
                    continue
            print(f"capturing {kind}/{variant}", flush=True)
            metadata = run_capture(
                binary,
                kind,
                variant,
                arguments.output,
                stride=arguments.stride,
                render=render,
                width=arguments.width,
                height=arguments.height,
            )
            manifest["runs"].append(metadata)
            arguments.output.mkdir(parents=True, exist_ok=True)
            (arguments.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        comparison = compare_videos(arguments.output, kind, arguments.variants)
        if comparison:
            manifest["comparisons"].append({"scenario": kind, **comparison})
            (arguments.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(f"wrote {kind} comparison: {comparison['path']}", flush=True)
    print(f"wrote {len(manifest['runs'])} runs to {arguments.output}")


if __name__ == "__main__":
    main()
