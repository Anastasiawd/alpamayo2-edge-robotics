# SPDX-License-Identifier: Apache-2.0
"""Exercise the progress reporter on local fixtures without running a policy."""

import fcntl
import os

from scripts.progress import progress


def test_interrupted_and_resumed_progress(tmp_path):
    (tmp_path / "run.env").write_text("task=r2r\nexpected=105\nshards=2\n")
    assert "estimating speed" in progress(tmp_path)
    for i in range(5):
        episode = tmp_path / "episodes" / str(i)
        episode.mkdir(parents=True)
        (episode / "metrics.json").write_text('{"wall_s": 6}')
        marker = episode / ".done"
        marker.touch()
        os.utime(marker, (100 + i, 100 + i))
    error = tmp_path / "episodes/5"
    error.mkdir()
    (error / "error.json").touch()
    status = tmp_path / "shard-0.rc"
    status.write_text("4")
    text = progress(tmp_path)
    assert "R2R interrupted" in text and "pending=100" in text and "errors=1" in text
    assert "on resume ~5 min" in text
    status.unlink()
    with (tmp_path / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        text = progress(tmp_path)
        assert "running" in text and "20.0 ep/min" in text and "ETA ~5 min" in text
        status.write_text("0")
        assert "ETA ~10 min" in progress(tmp_path)
