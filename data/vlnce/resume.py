# SPDX-License-Identifier: Apache-2.0
"""Find a resumable checkpoint from the indoor SFT recipe without loading weights."""

import json
import sys
from pathlib import Path

import yaml


def complete(checkpoint, step, gpus):
    """Check for interrupted Trainer and DeepSpeed writes, including on nonzero ranks."""
    try:
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        tag = (checkpoint / "latest").read_text().strip()
        if (
            not isinstance(state, dict)
            or state.get("global_step") != step
            or tag != f"global_step{step}"
        ):
            return False
        files = [
            "config.json",
            "model.safetensors",
            "scheduler.pt",
            f"{tag}/mp_rank_00_model_states.pt",
        ]
        for rank in range(gpus):
            files.append(f"rng_state_{rank}.pth" if gpus > 1 else "rng_state.pth")
            files.append(f"{tag}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt")
        return len(list((checkpoint / tag).glob("*_optim_states.pt"))) == gpus and all(
            (checkpoint / name).stat().st_size for name in files
        )
    except (OSError, ValueError):
        return False


def find_checkpoint(path, gpus, micro, batch, steps, schedule, warmup, index, copies):
    path = Path(path).resolve()
    explicit = path.name.startswith("checkpoint-")
    folder = path.parent if explicit else path
    config = folder / "config.yaml"
    if not config.is_file():
        sys.exit(f"No saved training config at {config}")
    saved = yaml.safe_load(config.read_text())
    trainer, dataset = saved["trainer"], saved["data"]["train_dataset"]
    if (
        saved["global_batch_size"] != batch
        or trainer["per_device_train_batch_size"] != micro
        or trainer["max_steps"] != steps
        or trainer["lr_schedule_steps"] != schedule
        or trainer["warmup_steps"] != warmup
        or dataset["folder"] != index
        or dataset.get("pad_to_batch") != (batch if copies else None)
        or (copies and dataset["last_row_extra_copies"] != copies)
    ):
        sys.exit(f"Dataset, batches or schedule differ from {config}. Use the original settings.")
    candidates = [path] if explicit else folder.glob("checkpoint-*")
    by_step = {}
    for candidate in candidates:
        number = candidate.name.removeprefix("checkpoint-")
        if number.isdigit():
            by_step[int(number)] = candidate
    for step in sorted(by_step, reverse=True):
        if complete(by_step[step], step, gpus):
            if step >= steps:
                sys.exit(f"Already at step {step}. Export {by_step[step]} instead of resuming.")
            return by_step[step]
    sys.exit(f"No complete {gpus}-rank checkpoint at {path}")


if __name__ == "__main__":
    path, gpus, micro, batch, steps, schedule, warmup, index, copies = sys.argv[1:]
    print(
        find_checkpoint(
            path, *map(int, (gpus, micro, batch, steps, schedule, warmup)), index, int(copies)
        )
    )
