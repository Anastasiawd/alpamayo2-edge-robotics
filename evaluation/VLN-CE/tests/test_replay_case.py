# SPDX-License-Identifier: Apache-2.0
"""CPU-only replay checks using synthetic observations and a stand-in renderer."""

import json

import cv2
import numpy as np
import pytest
from scripts import replay_case


@pytest.fixture()
def recorded(tmp_path):
    episode = tmp_path / "episodes/21"
    (episode / "frames").mkdir(parents=True)
    (episode / ".done").touch()
    camera = dict(
        name="benchmark",
        width=720,
        height=720,
        hfov_deg=120.0,
        mount=dict(type="body", height_m=0.88, pitch_down_deg=0.0),
    )
    protocol = dict(
        camera=camera,
        mode="benchmark",
        task="rxr",
        success_distance_m=3.0,
        habitat={"dataset": {"scenes_dir": str(tmp_path / "scenes")}},
    )
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    metrics = dict(
        episode_id="21",
        scene_file="mp3d/test/test.glb",
        instruction="Turn right and walk to the hall. " * 40,
        success=0,
        stop_reason="no_progress",
    )
    (episode / "metrics.json").write_text(json.dumps(metrics))
    steps = [
        dict(
            step_id=i,
            action=None if i == 0 else "move_forward",
            distance_to_goal=distance,
            camera_position=[0, 0.88, -0.25 * i],
            camera_rotation=[0, 0, 0, 1],
        )
        for i, distance in enumerate([3.1, 2.9, float("inf")])
    ]
    (episode / "steps.jsonl").write_text("\n".join(map(json.dumps, steps)))
    return episode


@pytest.mark.parametrize("saved", [1, 3])
def test_replay_only_renders_missing_frames(recorded, tmp_path, monkeypatch, saved):
    from a2e_robotics_rendering import habitat

    calls = []

    class Renderer:
        def __init__(self, scene, camera, gpu):
            assert scene == tmp_path / "scenes/mp3d/test/test.glb"
            assert camera.width == 720 and camera.hfov_deg == 120 and gpu == 2
            assert saved < 3

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def render(self, position, rotation):
            assert rotation == [0, 0, 0, 1]
            calls.append(position)
            return np.full((720, 720, 3), (255, 0, 0), np.uint8)

    monkeypatch.setattr(habitat, "SceneRenderer", Renderer)
    for i in range(saved):
        image = np.full((720, 720, 3), (255, 0, 0), np.uint8)
        assert cv2.imwrite(str(recorded / f"frames/step_{i:04d}.png"), image)
    movie = replay_case.replay(tmp_path, "21", gpu=2)
    assert movie == tmp_path / "failures/21.mp4"
    assert calls == [[0, 0.88, -0.25 * i] for i in range(saved, 3)]
    capture = cv2.VideoCapture(str(movie))
    try:
        assert capture.get(cv2.CAP_PROP_FPS) == 4
        for i in range(3):
            ok, frame = capture.read()
            assert ok and frame.shape == (720, 1280, 3)
            assert frame[360, 360, 0 if i < saved else 2] > 230
            assert frame[:, 720:].max() > 200
        assert not capture.read()[0]
    finally:
        capture.release()


def test_rejects_partial_episode(recorded, tmp_path):
    (recorded / ".done").unlink()
    with pytest.raises(ValueError, match="No completed episode"):
        replay_case.replay(tmp_path, "21")
    assert not (tmp_path / "failures").exists()
