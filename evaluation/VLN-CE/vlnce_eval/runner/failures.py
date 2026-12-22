# SPDX-License-Identifier: Apache-2.0
"""Inspect failed benchmark episodes offline, keeping the launcher's scoring unchanged."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from vlnce_eval.runner.aggregate import load_run

FIELDS = (
    "episode_id",
    "scene",
    "category",
    "stop_reason",
    "oracle_success",
    "initially_unreachable",
    "ne_unreachable",
    "start_m",
    "closest_m",
    "closest_step",
    "end_m",
    "first_inside_step",
    "decisions_inside",
    "stationary_forwards",
    "steps",
    "ndtw",
    "instruction",
)


def finite(value):
    return round(value, 4) if value is not None and math.isfinite(value) else None


def references(protocol):
    """Use the run's actual goal and reference path. The last GT location can differ from the goal."""
    settings = protocol["habitat"]
    dataset = settings["dataset"]
    values = dict(split=dataset["split"], role="guide")
    with gzip.open(dataset["data_path"].format(**values), "rt") as stream:
        goals = {
            str(ep["episode_id"]): ep["goals"][0]["position"]
            for ep in json.load(stream)["episodes"]
        }
    with gzip.open(settings["ndtw"]["gt_path"].format(**values), "rt") as stream:
        paths = json.load(stream)
    return goals, paths


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def describe(directory, metrics, radius):
    """Distinguish entering the goal region between decisions from seeing it at a decision."""
    steps = read_lines(directory / "steps.jsonl")
    decisions = read_lines(directory / "decisions.jsonl")
    distances = [s["distance_to_goal"] for s in steps]
    closest = min(range(len(steps)), key=distances.__getitem__)
    visited = bool(metrics["oracle_success"])
    reason = metrics["stop_reason"]
    category = reason + ("_after_visit" if visited else "_outside")
    if metrics["initially_unreachable"] or metrics["ne_unreachable"]:
        category = "unreachable"
    stationary = sum(
        b["action"] == "move_forward" and math.hypot(b["x"] - a["x"], b["y"] - a["y"]) < 0.01
        for a, b in zip(steps, steps[1:])
    )
    return dict(
        episode_id=str(metrics["episode_id"]),
        scene=metrics["scene"],
        category=category,
        stop_reason=reason,
        oracle_success=int(visited),
        initially_unreachable=metrics["initially_unreachable"],
        ne_unreachable=metrics["ne_unreachable"],
        start_m=finite(distances[0]),
        end_m=finite(distances[-1]),
        closest_m=finite(distances[closest]),
        closest_step=closest if math.isfinite(distances[closest]) else None,
        first_inside_step=next((i for i, d in enumerate(distances) if d < radius), None),
        decisions_inside=sum(distances[d["step_id"]] < radius for d in decisions),
        stationary_forwards=stationary,
        steps=len(steps) - 1,
        ndtw=finite(metrics["ndtw"]),
        instruction=metrics["instruction"],
        trajectory=[
            [finite(s[k]) for k in ("x", "y", "yaw", "distance_to_goal")] + [s["action"]]
            for s in steps
        ],
        decisions=[
            [d["step_id"], d["frame_indices"], [[finite(p[0]), finite(p[1])] for p in d["chunk"]]]
            for d in decisions
        ],
    )


def write_report(run_dir: Path):
    rows, errors, protocol = load_run(run_dir)
    if not protocol or protocol.get("mode") != "benchmark":
        raise ValueError("A benchmark run with protocol.json is required")
    goals, paths = references(protocol)
    cases = []

    def planar(point):
        return [round(point[0], 4), round(-point[2], 4)]

    for row in rows:
        if row["success"]:
            continue
        key = str(row["episode_id"])
        record = describe(run_dir / "episodes" / key, row, protocol["success_distance_m"])
        record["goal"] = planar(goals[key])
        record["reference"] = [planar(p) for p in paths[key]["locations"]]
        cases.append(record)
    cases.sort(
        key=lambda c: (
            c["category"] == "unreachable",
            -c["oracle_success"],
            -(c["end_m"] or 0),
            c["episode_id"],
        )
    )
    counts = dict(Counter(c["category"] for c in cases))
    summary_file = run_dir / "summary.json"
    summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
    complete = bool(
        summary.get("complete") and not errors and summary["episodes"]["finished"] == len(rows)
    )
    payload = dict(
        task=protocol["task"],
        split=protocol["split"],
        policy=protocol["policy"],
        complete=complete,
        finished=len(rows),
        errors=errors,
        counts=counts,
        fields=FIELDS,
        reported=summary.get("reported") if complete else None,
        cases=cases,
    )
    output = run_dir / "failures"
    output.mkdir(exist_ok=True)
    with (output / "cases.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cases)
    # A self-contained file can be copied to a laptop. Never interpolate raw instruction HTML.
    template = Path(__file__).with_name("failures.html").read_text()
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (output / "index.html").write_text(template.replace("__REPORT__", data))
    print(f"{len(cases)} failures / {len(rows)} finished, {errors} errors, complete={complete}")
    for name, count in counts.items():
        print(f"  {name}  {count}")
    print(output / "index.html")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    write_report(parser.parse_args().run_dir)
