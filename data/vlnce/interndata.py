# SPDX-License-Identifier: Apache-2.0
"""Index the original InternData VLN-CE trajectories for NVIDIA's indoor SFT collator."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from a2e_robotics_rendering.labels import WAYPOINTS, history_frame_indices
from PIL import Image

SOURCES = ("r2r", "rxr", "scalevln")
VIEW = "125cm_0deg"


def waypoints(poses):
    """Return all (forward, left, yaw) targets in each row's level body frame."""
    poses = np.asarray(poses, dtype=np.float64)
    if (
        poses.ndim != 3
        or poses.shape[1:] != (4, 4)
        or not len(poses)
        or not np.isfinite(poses).all()
    ):
        raise ValueError("Expected nonempty finite 4x4 poses")
    # InternData stores camera-to-world in a z-up world, optical axis +z.
    # Project onto the floor before taking yaw (RxR can have a 30-degree pitch).
    if np.any(np.linalg.norm(poses[:, :2, 2], axis=1) < 1e-4):
        raise ValueError("Camera has no horizontal heading")
    yaw = np.arctan2(poses[:, 1, 2], poses[:, 0, 2])
    future = np.arange(len(poses))[:, None] + np.arange(1, WAYPOINTS + 1)
    future = np.minimum(future, len(poses) - 1)
    xy = poses[:, :2, 3]
    dx, dy = (xy[future] - xy[:, None]).transpose(2, 0, 1)
    c, s = np.cos(yaw[:, None]), np.sin(yaw[:, None])
    turn = (yaw[future] - yaw[:, None] + np.pi) % (2 * np.pi) - np.pi
    return np.stack((c * dx + s * dy, c * dy - s * dx, turn), axis=-1).astype(np.float32)


def scenes(root, source):
    # Some interrupted extractions left partial scenes alongside complete copies
    # inside the download's own extraction directory. Select each scene once.
    folder = root / source
    paths = {}
    for pattern in ("*/meta/info.json", ".interndata-extract/*/files/*/meta/info.json"):
        for meta in sorted(folder.glob(pattern)):
            path = meta.parents[1]
            if path.name in paths and paths[path.name].parent != folder:
                raise ValueError(f"Ambiguous extractions for {path.name}")
            paths[path.name] = path
    if not paths:
        raise FileNotFoundError(f"No InternData scenes in {folder}")
    return [paths[name] for name in sorted(paths)]


def index_scene(path):
    import pyarrow.parquet as pq

    info = json.loads((path / "meta/info.json").read_text())
    train = info["splits"]["train"]
    start, end = map(int, train.split(":"))
    rows, labels, images = [], [], {}
    for line in (path / "meta/episodes.jsonl").read_text().splitlines():
        ep = json.loads(line)
        i, n = ep["episode_index"], ep["length"]
        if not start <= i < end:
            continue
        stem = f"episode_{i:06d}"
        chunk = f"chunk-{i // info['chunks_size']:03d}"
        parquet = path / "data" / chunk / f"{stem}.parquet"
        rgb = path / "videos" / chunk / f"observation.images.rgb.{VIEW}"
        if rgb not in images:
            images[rgb] = {f.name for f in rgb.iterdir() if f.is_file()}
        (goal,) = ep["tasks"]
        if not goal.strip() or n < 1 or i != start + len(rows):
            raise ValueError(f"Invalid episode metadata for {parquet}")
        table = pq.ParquetFile(parquet).read(
            columns=["frame_index", "episode_index", f"pose.{VIEW}"], use_threads=False
        )
        if not np.array_equal(table["frame_index"], np.arange(n)) or not np.all(
            np.asarray(table["episode_index"]) == i
        ):
            raise ValueError(f"Frame or episode index mismatch for {parquet}")
        for frame in range(n):
            filename = f"{stem}_{frame}.jpg"
            if filename not in images[rgb]:
                raise FileNotFoundError(rgb / filename)
        labels.append(waypoints(table[f"pose.{VIEW}"].to_pylist()))
        rows.append(dict(prefix=str(rgb / stem), goal=goal, rows=n))
    if len(rows) != end - start:
        raise ValueError(f"Incomplete train split in {path}")
    return rows, np.concatenate(labels)


def prepare(root, out, workers):
    root = root.expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new index directory instead of {out}")
    if out.resolve().is_relative_to(root):
        raise ValueError("Keep the index outside the original dataset")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        index = Path(tmp) / "index"
        index.mkdir()
        write_index(root, index, workers)
        index.rename(out)


def write_index(root, out, workers):
    counts = {}
    arrays = []
    with (
        ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool,
        (out / "episodes.jsonl").open("x") as index,
    ):
        for source in SOURCES:
            paths = scenes(root, source)
            episodes = frames = 0
            for rows, labels in pool.map(index_scene, paths):
                for row in rows:
                    row["source"] = source
                    index.write(json.dumps(row, ensure_ascii=False) + "\n")
                arrays.append(labels)
                episodes += len(rows)
                frames += len(labels)
            counts[source] = dict(scenes=len(paths), episodes=episodes, frames=frames)
            print(source, counts[source], flush=True)
    np.save(out / "waypoints.npy", np.concatenate(arrays))
    (out / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")


class InternDataEpisodes:
    """Map-style dataset with the same history and terminal sampling as PreparedEpisodes."""

    def __init__(self, folder, last_row_extra_copies=5, pad_to_batch=None):
        from alpamayo2edge_robotics_sft.dataset import sample_rows

        folder = Path(folder)
        counts = json.loads((folder / "counts.json").read_text())
        with (folder / "episodes.jsonl").open() as index:
            self.episodes = [json.loads(line) for line in index]
        lengths = np.array([ep["rows"] for ep in self.episodes], dtype=np.int64)
        self.starts = lengths.cumsum() - lengths
        self.waypoints = np.load(folder / "waypoints.npy", mmap_mode="r")
        if (
            self.waypoints.shape != (int(lengths.sum()), WAYPOINTS, 3)
            or sum(counts[s]["episodes"] for s in SOURCES) != len(lengths)
            or sum(counts[s]["frames"] for s in SOURCES) != lengths.sum()
        ):
            raise ValueError("Inconsistent InternData index")
        self.samples = sample_rows(lengths, last_row_extra_copies)
        if pad_to_batch is not None:
            # The recipe shuffles, then drops a partial global batch. Round up
            # before shuffling so every original row participates in each epoch.
            padding = -len(self.samples) % pad_to_batch
            if padding:
                extra = np.random.default_rng(43).choice(
                    len(self.samples), size=padding, replace=padding > len(self.samples)
                )
                self.samples = np.concatenate((self.samples, self.samples[extra]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        episode, row = map(int, self.samples[index])
        ep = self.episodes[episode]
        indices = history_frame_indices(row)
        frames = []
        for i in indices:
            with Image.open(f"{ep['prefix']}_{i}.jpg") as image:
                frames.append(np.array(image.convert("RGB")))
        return dict(
            goal=ep["goal"],
            frames=frames,
            frame_indices=indices,
            waypoints=self.waypoints[self.starts[episode] + row].copy(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "dataset/vln_ce")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare(args.root, args.out, args.workers)
