# SPDX-License-Identifier: Apache-2.0
"""Show progress for a VLN-CE run without loading a model or the simulator."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import statistics
import time
from datetime import datetime
from pathlib import Path


def running(run: Path) -> bool:
    try:
        with (run / "run.lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def progress(run: Path) -> str:
    settings = dict(
        line.split("=", 1) for line in (run / "run.env").read_text().splitlines() if "=" in line
    )
    total, shards = int(settings["expected"]), int(settings["shards"])
    episodes = run / "episodes"
    finished = sorted(episodes.glob("*/.done"), key=lambda p: p.stat().st_mtime_ns)
    errors = sum(not p.with_name(".done").exists() for p in episodes.glob("*/error.json"))
    count = len(finished)
    remaining = total - count
    active = running(run)
    exits = [p.read_text().strip() for p in run.glob("shard-*.rc")]
    failed = sum(code not in ("", "0") for code in exits)
    if failed:
        state = f"shard errors={failed}" if active else "interrupted"
    elif active:
        state = "running" if remaining else "aggregating"
    else:
        state = "stopped" if remaining or errors else "finished"
    fields = [
        f"[{datetime.now():%H:%M:%S}] {settings['task'].upper()} {state}",
        f"{count}/{total} ({count / total:.1%})",
        f"pending={remaining}",
        f"errors={errors}",
    ]
    if remaining > 0:
        # Per-episode wall times exclude downtime between attempts. Use only the recent
        # window so throughput adapts to slower scenes, with a warm estimate on resume.
        times = []
        for marker in finished[-100:]:
            wall = json.loads(marker.with_name("metrics.json").read_text()).get("wall_s")
            if wall and math.isfinite(wall) and wall > 0:
                times.append(wall)
        if len(times) >= min(5, total):
            workers = max(1, shards - exits.count("0")) if active and not failed else shards
            rate = workers * 60 / statistics.mean(times)
            minutes = math.ceil(remaining / rate)
            label = "ETA" if active and not failed else "on resume"
            fields += [f"~{rate:.1f} ep/min", f"{label} ~{minutes} min"]
        else:
            fields.append("estimating speed")
        if active and finished:
            last = max(finished[-1].stat().st_mtime, (run / "run.env").stat().st_mtime)
            fields.append(f"last update {max(0, int(time.time() - last))}s ago")
    return " | ".join(fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--follow", action="store_true", help="report every 15 seconds until the launcher exits"
    )
    args = parser.parse_args()
    parent = os.getppid()
    while True:
        try:
            print(progress(args.run), flush=True)
        except (OSError, ValueError, KeyError) as exc:
            if not args.follow:
                parser.error(str(exc))
            print(f"[progress] {exc}", flush=True)
        if not args.follow:
            return
        for _ in range(15):
            time.sleep(1)
            if os.getppid() != parent or not running(args.run):
                return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
