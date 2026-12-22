# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the InternData adapter, run in the robotics SFT environment."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from a2e_robotics_rendering.conventions import planar_to_world
from a2e_robotics_rendering.labels import history_frame_indices, waypoints_from_poses
from alpamayo2edge_robotics_sft.sampling import epoch_order
from PIL import Image

from data.vlnce import interndata as nav


def camera_poses(x, y, yaw, pitch=0.0):
    # The columns of a camera-to-world transform are right, down and forward.
    poses = np.tile(np.eye(4), (len(x), 1, 1))
    for pose, px, py, angle in zip(poses, x, y, yaw, strict=True):
        c, s = np.cos(angle), np.sin(angle)
        right = [s, -c, 0]
        front = [c * np.cos(pitch), s * np.cos(pitch), -np.sin(pitch)]
        pose[:3, :3] = np.column_stack((right, np.cross(front, right), front))
        pose[:3, 3] = [px, py, 1.25]
    return poses


@pytest.mark.parametrize("pitch", [0, np.pi / 6])
def test_waypoints_match_official_labels(pitch):
    x, y = [2, 1.75, 1.75, 1.5], [1, 1, 1, 0.9]
    yaw = np.deg2rad([175, 175, -170, -170])
    actual = nav.waypoints(camera_poses(x, y, yaw, pitch))
    pos, rot = planar_to_world(x, y, yaw, 0.0)
    stop = np.arange(len(x)) == len(x) - 1
    expected = [waypoints_from_poses(pos, rot, stop, i) for i in range(len(x))]
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert actual.dtype == np.float32
    assert actual[1, 0, 2] == pytest.approx(np.pi / 12)
    assert not actual[-1].any()


def write_scene(path, step=0.25, bad_frame=False):
    # Only episode 2 belongs to train. Its global index places it in the second chunk.
    meta = path / "meta"
    meta.mkdir(parents=True)
    info = {"splits": {"train": "2:3"}, "chunks_size": 2}
    (meta / "info.json").write_text(json.dumps(info))
    episodes = [{"episode_index": i, "length": 11, "tasks": [path.name]} for i in (1, 2, 3)]
    (meta / "episodes.jsonl").write_text("\n".join(map(json.dumps, episodes)))
    data = path / "data/chunk-001"
    data.mkdir(parents=True)
    poses = camera_poses(np.arange(11) * step, np.zeros(11), np.zeros(11))
    table = pa.table(
        {
            "episode_index": [2] * 11,
            "frame_index": np.arange(11) + int(bad_frame),
            f"pose.{nav.VIEW}": poses.tolist(),
        }
    )
    pq.write_table(table, data / "episode_000002.parquet")
    rgb = path / "videos/chunk-001" / f"observation.images.rgb.{nav.VIEW}"
    rgb.mkdir(parents=True)
    for i in range(11):
        Image.new("L", (4, 4), i * 10).save(rgb / f"episode_000002_{i}.jpg")
    return rgb


def test_history_and_stops_stay_within_each_episode(tmp_path):
    root = tmp_path / "raw"
    for i, source in enumerate(nav.SOURCES):
        write_scene(root / source / source, step=0.1 * (i + 1))
    out = tmp_path / "index"
    nav.prepare(root, out, workers=1)
    dataset = nav.InternDataEpisodes(out)
    assert len(dataset) == (11 + 5) * len(nav.SOURCES)
    for i, source in enumerate(nav.SOURCES):
        start = dataset[11 * i]
        assert start["goal"] == source
        assert start["frame_indices"] == [0]
        assert start["waypoints"][0, 0] == pytest.approx(0.1 * (i + 1))
        end = dataset[11 * i + 10]
        assert end["frame_indices"] == history_frame_indices(10)
        assert [frame[0, 0, 0] for frame in end["frames"]] == [j * 10 for j in end["frame_indices"]]
        assert not end["waypoints"].any()
        extra = dataset[11 * len(nav.SOURCES) + i * 5]
        assert extra["goal"] == source and not extra["waypoints"].any()


@pytest.mark.parametrize("batch, expected", [(16, 48), (20, 60)])
def test_epoch_sampling_preserves_all_rows_and_is_repeatable(tmp_path, batch, expected):
    root = tmp_path / "raw"
    for source in nav.SOURCES:
        write_scene(root / source / source)
    out = tmp_path / "index"
    nav.prepare(root, out, workers=1)
    original = nav.InternDataEpisodes(out)
    dataset = nav.InternDataEpisodes(out, pad_to_batch=batch)
    resumed = nav.InternDataEpisodes(out, pad_to_batch=batch)
    assert len(dataset) == expected
    np.testing.assert_array_equal(dataset.samples[: len(original)], original.samples)
    np.testing.assert_array_equal(dataset.samples, resumed.samples)
    order = epoch_order(len(dataset), batch, seed=43, epoch=0)
    np.testing.assert_array_equal(np.sort(order), np.arange(expected))


def plan(tmp_path, **overrides):
    counts = {"r2r": {"frames": 12, "episodes": 1}}
    (tmp_path / "counts.json").write_text(json.dumps(counts))
    env = dict(
        PATH=os.environ["PATH"],
        HOME=str(tmp_path),
        TRAIN_PYTHON=sys.executable,
        INDEX=str(tmp_path),
        RUN_DIR=str(tmp_path / "run"),
        GPUS="2",
        MICRO_BATCH="2",
        GLOBAL_BATCH="8",
        WARMUP="1",
        STEPS="99",
    )
    return subprocess.run(
        ["bash", str(Path(__file__).with_name("train.sh")), "--plan"],
        env={**env, **overrides},
        capture_output=True,
        text=True,
    )


def test_epoch_plan_rounds_up_and_overrides_step_budget(tmp_path):
    result = plan(tmp_path, EPOCHS="2")
    assert result.returncode == 0, result.stderr
    assert "17 samples + 7 padding, 3 updates/epoch" in result.stderr
    assert "max_steps=6 warmup_steps=1 lr_schedule_steps=6" in result.stdout
    assert "max_steps=99 warmup_steps=1 lr_schedule_steps=12000" in plan(tmp_path).stdout
    assert plan(tmp_path, EPOCHS="0").returncode != 0
    assert plan(tmp_path, EPOCHS="1", GLOBAL_BATCH="9").returncode != 0
    assert not (tmp_path / "run").exists()


def test_resume_skips_incomplete_saves_and_checks_schedule(tmp_path):
    train = tmp_path / "run/train"
    train.mkdir(parents=True)
    saved = {
        "global_batch_size": 8,
        "trainer": dict(
            per_device_train_batch_size=2, max_steps=3, lr_schedule_steps=3, warmup_steps=1
        ),
        "data": {
            "train_dataset": dict(folder=str(tmp_path), pad_to_batch=8, last_row_extra_copies=5)
        },
    }
    (train / "config.yaml").write_text(json.dumps(saved))
    for step in [1, 2]:
        checkpoint = train / f"checkpoint-{step}"
        shards = checkpoint / f"global_step{step}"
        shards.mkdir(parents=True)
        (checkpoint / "trainer_state.json").write_text(json.dumps(dict(global_step=step)))
        (checkpoint / "latest").write_text(shards.name)
        for name in ["config.json", "model.safetensors", "scheduler.pt"]:
            (checkpoint / name).write_bytes(b"test")
        (shards / "mp_rank_00_model_states.pt").write_bytes(b"test")
        for rank in range(2):
            (checkpoint / f"rng_state_{rank}.pth").write_bytes(b"test")
            (shards / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").write_bytes(b"test")

    def resume():
        result = plan(tmp_path, EPOCHS="1", RESUME_FROM="auto")
        assert result.returncode == 0, result.stderr
        return result.stdout.strip().splitlines()[-1]

    assert resume().endswith("checkpoint-2")
    (checkpoint / "trainer_state.json").write_text("{")
    assert resume().endswith("checkpoint-1")
    (checkpoint / "trainer_state.json").write_text('{"global_step": 2}')
    (shards / "bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt").unlink()
    assert resume().endswith("checkpoint-1")
    assert plan(tmp_path, RESUME_FROM="auto", EPOCHS="2").returncode != 0
    (train / "checkpoint-1/scheduler.pt").unlink()
    assert plan(tmp_path, RESUME_FROM="auto", EPOCHS="1").returncode != 0


def test_misaligned_frames_and_missing_images_fail(tmp_path):
    write_scene(tmp_path / "shifted", bad_frame=True)
    with pytest.raises(ValueError, match="index mismatch"):
        nav.index_scene(tmp_path / "shifted")
    rgb = write_scene(tmp_path / "missing")
    (rgb / "episode_000002_4.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="episode_000002_4.jpg"):
        nav.index_scene(tmp_path / "missing")


def test_interrupted_extraction_selects_each_scene_once(tmp_path):
    root = tmp_path / "r2r"
    partial = root / "scene"
    extracted = root / ".interndata-extract/batch/files/scene"
    for scene in (partial, extracted):
        (scene / "meta").mkdir(parents=True)
        (scene / "meta/info.json").write_text("{}")
    assert nav.scenes(tmp_path, "r2r") == [extracted]


def test_index_keeps_source_unchanged_and_does_not_publish_partial_output(tmp_path):
    root = tmp_path / "raw"
    write_scene(root / "r2r" / "scene")
    with pytest.raises(ValueError, match="outside"):
        nav.prepare(root, root / "index", workers=1)
    with pytest.raises(FileNotFoundError, match="rxr"):
        nav.prepare(root, tmp_path / "index", workers=1)
    assert not (tmp_path / "index").exists()
    assert not (root / "index").exists()
