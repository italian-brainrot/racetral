#!/usr/bin/env python3
"""Summarize one or more deformation benchmark JSON arrays.

The input files are the arrays written by benchmark_deformation.py. The report
keeps rendered and --no-render rows separate and uses a conservative 60 Hz
screen: both median and p95 frame time must be below the frame budget. This is
a screening heuristic, not a guarantee of windowed gameplay FPS.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_runs(paths: list[Path]) -> list[dict]:
    runs: list[dict] = []
    for path in paths:
        data = json.loads(path.read_text())
        if not isinstance(data, list):
            raise ValueError(f"{path} does not contain a benchmark result array")
        for run in data:
            if not run.get("finite", False):
                raise ValueError(f"{path} contains a non-finite/incomplete run")
            run = dict(run)
            run["source_file"] = str(path)
            runs.append(run)
    return runs


def screen(runs: list[dict], budget_ms: float) -> list[dict]:
    groups: dict[tuple[str, str, bool], list[dict]] = defaultdict(list)
    for run in runs:
        groups[(run["model"], run["variant"], bool(run["render"]))].append(run)
    result = []
    for (model, variant, render), group in sorted(groups.items()):
        group.sort(key=lambda run: run["count"])
        eligible = [
            run
            for run in group
            if run["median_frame_ms"] <= budget_ms and run["p95_frame_ms"] <= budget_ms
        ]
        result.append(
            {
                "model": model,
                "variant": variant,
                "render": render,
                "max_count_under_budget": max(
                    (run["count"] for run in eligible), default=0
                ),
                "eligible_counts": [run["count"] for run in eligible],
                "budget_ms": budget_ms,
            }
        )
    return result


def markdown(runs: list[dict], screening: list[dict], budget_ms: float) -> str:
    lines = [
        "# Deformation performance report",
        "",
        f"60 Hz screening budget: **{budget_ms:.3f} ms** (median and p95).",
        "Rendered and physics-only rows are intentionally separate. These are",
        "headless offscreen/update-loop measurements, not windowed gameplay FPS.",
        "",
        "## Screening summary",
        "",
        "| Model | Variant | Mode | Max count under budget | Eligible counts |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for row in screening:
        mode = "rendered" if row["render"] else "no-render"
        counts = ", ".join(str(count) for count in row["eligible_counts"]) or "none"
        lines.append(
            f"| {row['model']} | {row['variant']} | {mode} | "
            f"{row['max_count_under_budget']} | {counts} |"
        )
    lines.extend(
        [
            "",
            "## Raw measurements",
            "",
            "| Model | Variant | Mode | Count | Particles | Collision verts | Median ms | p95 ms | Max ms | FPS |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for run in sorted(
        runs,
        key=lambda run: (run["model"], run["variant"], run["render"], run["count"]),
    ):
        mode = "rendered" if run["render"] else "no-render"
        lines.append(
            f"| {run['model']} | {run['variant']} | {mode} | {run['count']} | "
            f"{run['particles']} | {run.get('collision_vertices', 0)} | "
            f"{run['median_frame_ms']:.3f} | {run['p95_frame_ms']:.3f} | "
            f"{run['max_frame_ms']:.3f} | {run.get('median_fps') or 0:.1f} |"
        )
    lines.extend(["", "All rows passed the finite-state check.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    parser.add_argument("--budget-ms", type=float, default=1000.0 / 60.0)
    arguments = parser.parse_args()
    if arguments.budget_ms <= 0:
        parser.error("--budget-ms must be positive")
    runs = load_runs(arguments.inputs)
    screening = screen(runs, arguments.budget_ms)
    report = {"budget_ms": arguments.budget_ms, "screening": screening, "runs": runs}
    if arguments.output_json:
        arguments.output_json.parent.mkdir(parents=True, exist_ok=True)
        arguments.output_json.write_text(json.dumps(report, indent=2) + "\n")
    if arguments.output_md:
        arguments.output_md.parent.mkdir(parents=True, exist_ok=True)
        arguments.output_md.write_text(markdown(runs, screening, arguments.budget_ms))
    if not arguments.output_json and not arguments.output_md:
        print(markdown(runs, screening, arguments.budget_ms), end="")


if __name__ == "__main__":
    main()
