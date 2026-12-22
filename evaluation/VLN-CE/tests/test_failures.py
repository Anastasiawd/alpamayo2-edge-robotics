# SPDX-License-Identifier: Apache-2.0
"""Offline cases for the benchmark report, without simulation or a policy."""

import csv
import gzip
import json
from pathlib import Path

from vlnce_eval.runner.failures import write_report


def write_run(run: Path):
    protocol = dict(
        task="rxr",
        split="val_unseen",
        policy="model",
        mode="benchmark",
        success_distance_m=3,
        habitat={
            "dataset": dict(split="val_unseen", data_path=str(run / "{split}_{role}.json.gz")),
            "ndtw": dict(gt_path=str(run / "{split}_{role}_gt.json.gz")),
        },
    )
    (run / "protocol.json").write_text(json.dumps(protocol))
    episodes, gt = [], {}
    for episode_id, reason, distances, success in (
        ("10", "stop", [4, 3, 2.9, 3, 3.2, 3.2], False),
        ("11", "no_progress", [float("inf")] * 3, False),
        ("12", "max_steps", [5, 4, 3], False),
        ("13", "stop", [5, 2, 2], True),
        ("14", "no_progress", [4, 2.8, 2.5, 2.5, 2.5], False),
    ):
        path = run / "episodes" / episode_id
        path.mkdir(parents=True)
        episodes.append(dict(episode_id=episode_id, goals=[dict(position=[1, 2, -3])]))
        gt[episode_id] = dict(locations=[[0, 0, 0], [2, 0, -1], [2, 0, -3]])
        metrics = dict(
            episode_id=episode_id,
            scene="example",
            success=success,
            stop_reason=reason,
            ndtw=0.5,
            oracle_success=min(distances) < 3,
            initially_unreachable=episode_id == "11",
            ne_unreachable=episode_id == "11",
            instruction="Walk left </script> and stop at the door.",
        )
        (path / "metrics.json").write_text(json.dumps(metrics))
        steps = [
            dict(
                step_id=i,
                x=0.6 * min(i, 3),
                y=0.3 * min(i, 3),
                yaw=0.45,
                action="move_forward" if i else None,
                distance_to_goal=d,
            )
            for i, d in enumerate(distances)
        ]
        decisions = [
            dict(step_id=i, frame_indices=[0, i], chunk=[[0.25, 0, 0], [0.5, 0, 0]])
            for i in range(0, len(steps), 4)
        ]
        for name, rows in [("steps", steps), ("decisions", decisions)]:
            (path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)))
        (path / ".done").touch()
    for suffix, values in [("", dict(episodes=episodes)), ("_gt", gt)]:
        with gzip.open(run / f"val_unseen_guide{suffix}.json.gz", "wt") as stream:
            json.dump(values, stream)
    (run / "episodes/15").mkdir()
    (run / "episodes/15/error.json").write_text("{}")


def test_distinguish_missed_stop_from_no_decision_inside_and_errors(tmp_path):
    write_run(tmp_path)
    rows = {r["episode_id"]: r for r in write_report(tmp_path)}
    assert set(rows) == {"10", "11", "12", "14"}
    assert rows["10"]["category"] == "stop_after_visit"
    assert rows["10"]["first_inside_step"] == 2
    assert rows["10"]["decisions_inside"] == 0
    assert rows["10"]["reference"][-1] == [2, 3] and rows["10"]["goal"] == [1, 3]
    assert rows["11"]["category"] == "unreachable" and rows["11"]["closest_m"] is None
    assert rows["12"]["category"] == "max_steps_outside"
    assert rows["14"]["decisions_inside"] == 1
    assert rows["14"]["stationary_forwards"] == 1
    assert rows["14"]["category"] == "no_progress_after_visit"
    output = tmp_path / "failures"
    html = (output / "index.html").read_text()
    assert "Walk left </script>" not in html and "Infinity" not in html
    assert '"errors":1' in html and '"complete":false' in html
    with (output / "cases.csv").open(encoding="utf-8-sig") as stream:
        assert {r["episode_id"] for r in csv.DictReader(stream)} == set(rows)
