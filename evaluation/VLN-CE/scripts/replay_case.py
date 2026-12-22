# SPDX-License-Identifier: Apache-2.0
"""Replay one recorded benchmark episode without invoking the policy.

    python scripts/replay_case.py RUN_DIR EPISODE_ID [--gpu 0] [--fps 4]

Saved step PNGs need only OpenCV, Pillow and NumPy. Missing frames use Habitat
and the original scene with the camera poses from steps.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def open_renderer(protocol, scene_file, gpu):
    from a2e_robotics_rendering.camera import BodyMount, Camera
    from a2e_robotics_rendering.habitat import SceneRenderer

    sensor = protocol["camera"]
    mount = sensor["mount"]
    camera = Camera(
        sensor["name"],
        sensor["width"],
        sensor["height"],
        sensor["hfov_deg"],
        BodyMount(mount["height_m"], mount["pitch_down_deg"]),
    )
    scene = Path(protocol["habitat"]["dataset"]["scenes_dir"]) / scene_file
    return SceneRenderer(scene, camera, gpu=gpu)


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def sidebar(protocol, metrics, steps):
    """Draw the outcome and instruction beside the original, unobscured frame."""
    panel = Image.new("RGB", (560, protocol["camera"]["height"]), "#101921")
    draw = ImageDraw.Draw(panel)
    title = f"{protocol['task'].upper()}    /    EPISODE {metrics['episode_id']}"
    draw.text((24, 20), title, "#91aaba", font=font(18))
    outcome = "Success" if metrics["success"] else "Failure"
    reason = metrics["stop_reason"].replace("_", " ")
    if metrics.get("initially_unreachable"):
        reason += " (unreachable at start)"
    draw.text((24, 55), f"{outcome}  /  {reason}", "#ffffff", font=font(23))
    best = min(steps, key=lambda row: row["distance_to_goal"])
    if math.isfinite(best["distance_to_goal"]):
        closest = f"Closest   {best['distance_to_goal']:.2f} m at step {best['step_id']}"
        draw.text((24, 198), closest, "#91aaba", font=font(17))
    draw.line((24, 238, 536, 238), "#39515c")
    draw.text((24, 254), "INSTRUCTION", "#91aaba", font=font(16))
    words = metrics["instruction"].split()
    for size in (20, 18, 16, 14):
        face = font(size)
        lines = [""]
        for word in words:
            candidate = (lines[-1] + " " + word).strip()
            if draw.textlength(candidate, font=face) > 512 and lines[-1]:
                lines.append(word)
            else:
                lines[-1] = candidate
        limit = max(1, (panel.height - 300) // (size + 5))
        if len(lines) <= limit:
            break
    if len(lines) > limit:
        lines[limit - 1] = lines[limit - 1][:-3] + "..."
    for i, line in enumerate(lines[:limit]):
        draw.text((24, 288 + i * (size + 5)), line, "#e4edf1", font=face)
    return panel


def replay(run_dir: Path, episode_id: str, gpu: int = 0, fps: int = 4) -> Path:
    if not episode_id.isdecimal() or gpu < 0 or fps < 1:
        raise ValueError("Expected a numeric episode ID, nonnegative GPU index and positive FPS")
    directory = run_dir / "episodes" / episode_id
    if not (directory / ".done").is_file():
        raise ValueError(f"No completed episode at {directory}")
    protocol = json.loads((run_dir / "protocol.json").read_text())
    camera = protocol["camera"]
    if protocol["mode"] != "benchmark" or camera["name"] != "benchmark":
        raise ValueError("Replay supports the benchmark camera only")
    metrics = json.loads((directory / "metrics.json").read_text())
    steps = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines()]
    if not steps or any(i != row["step_id"] for i, row in enumerate(steps)):
        raise ValueError(f"Missing steps in {directory}")
    width, height = camera["width"], camera["height"]
    template = sidebar(protocol, metrics, steps)
    small, large = font(21), font(28)
    output = run_dir / "failures" / f"{episode_id}.mp4"
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        path = Path(work) / output.name
        with ExitStack() as resources:
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width + template.width, height)
            )
            resources.callback(writer.release)
            if not writer.isOpened():
                raise RuntimeError("OpenCV cannot encode mp4v. Use a build with FFmpeg support.")
            renderer = None
            for i, step in enumerate(steps):
                saved = directory / "frames" / f"step_{i:04d}.png"
                if saved.is_file():
                    frame = cv2.imread(str(saved), cv2.IMREAD_COLOR)
                else:
                    if renderer is None:
                        renderer = resources.enter_context(
                            open_renderer(protocol, metrics["scene_file"], gpu)
                        )
                    rgb = renderer.render(step["camera_position"], step["camera_rotation"])
                    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if frame is None or frame.shape != (height, width, 3):
                    raise ValueError(f"Invalid frame at step {i}")
                panel = template.copy()
                draw = ImageDraw.Draw(panel)
                action = (step["action"] or "start").replace("_", " ")
                label = f"Step {i} / {len(steps) - 1}     {action}"
                draw.text((24, 104), label, "#ffffff", font=small)
                draw.line((24, 140, 536, 140), "#39515c", 3)
                draw.line((24, 140, 24 + 512 * (i + 1) / len(steps), 140), "#6ad9c6", 3)
                distance = step["distance_to_goal"]
                goal = f"{distance:.2f} m to goal" if math.isfinite(distance) else "No path to goal"
                color = "#6ad9c6" if distance < protocol["success_distance_m"] else "#ffce92"
                draw.text((24, 155), goal, color, font=large)
                writer.write(np.hstack((frame, cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR))))
        path.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("episode_id")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--fps", type=int, default=4, help="Recorded steps per second")
    args = parser.parse_args()
    try:
        print(replay(args.run_dir, args.episode_id, args.gpu, args.fps))
    except (ImportError, KeyError, OSError, RuntimeError, ValueError, cv2.error) as error:
        parser.error(str(error))
