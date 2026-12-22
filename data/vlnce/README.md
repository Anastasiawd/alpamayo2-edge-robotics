# Fine-tuning on InternData VLN-CE

This adapter feeds the original R2R, RxR and ScaleVLN recordings to the
[NVIDIA indoor waypoint SFT recipe](https://github.com/NVlabs/alpamayo-recipes/tree/1f940006d8d875cc3ab50f113ad1afe111b6e51a/recipes/alpamayo2edge_robotics_sft).
The recipe trains the vision encoder, projector, language backbone and action expert
with waypoint flow matching. The adapter replaces only the training dataset. It reads
JPEGs in place and keeps the episode index and targets outside the source tree.

## Environment

Run from the root of this repository. Use a separate Python 3.12 environment for the
recipe. The tested environment used CUDA 12.8 and H200 GPUs. Adjust the toolkit and
output paths for your machine. Skip cloning and installation when reusing that environment.

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export RECIPE="$HOME/alpamayo-recipes/recipes/alpamayo2edge_robotics_sft"
export BASE_CHECKPOINT="$HOME/checkpoints/Alpamayo2-Edge-Robotics"
export INDEX="$PWD/outputs/vlnce/index"

git clone https://github.com/NVlabs/alpamayo-recipes.git "$HOME/alpamayo-recipes"
git -C "$HOME/alpamayo-recipes" checkout 1f940006d8d875cc3ab50f113ad1afe111b6e51a
(cd "$RECIPE" && uv sync --locked --extra flash --python 3.12)
"$RECIPE/.venv/bin/hf" download nvidia/Alpamayo2-Edge-Robotics \
    --revision 633166207f038c0f2f986b98bb2237e081f07c0d --local-dir "$BASE_CHECKPOINT"
```

## Prepare the index once

```bash
"$RECIPE/.venv/bin/python" -m pytest -q data/vlnce
"$RECIPE/.venv/bin/python" data/vlnce/interndata.py \
    --root "$HOME/dataset/vln_ce" --out "$INDEX" --workers 12
cat "$INDEX/counts.json"
```

The input directories are `r2r`, `rxr` and `scalevln`. Each scene has LeRobot v2.1
metadata, one Parquet file per episode and numbered JPEGs. For a scene also present
under `.interndata-extract/*/files`, the indexer uses that extraction once. It honors
the per-scene train interval, checks frame and episode indices and requires a nonempty
instruction and every expected image filename. The index stores absolute paths. Keep
the original files in place during training. Rebuild in a fresh directory after moving
or changing them.

Each sample uses the recorded instruction, the current `125cm_0deg` RGB frame and up to
seven earlier views selected by the released policy. The ground-plane projection of
the forward camera axis gives heading even for the pitched RxR transforms. The next
eight recorded poses become (forward metres, left metres, yaw radians) relative to
the current body. The last pose pads the horizon. The final row has eight zero
waypoints. NVIDIA's sampler adds five copies of each final row and shuffles all
sources together. Longer routes contribute more samples.

## Train and export

Use a fresh run directory on a filesystem with room for model and optimizer checkpoints.
The global batch must be divisible by the GPU count times the per-GPU microbatch.
For one full pass with the four-GPU baseline, use the environment above and run

```bash
export GPUS=4 MICRO_BATCH=8 GLOBAL_BATCH=128
export EPOCHS=1 WARMUP=400 SAVE_STEPS=500
export RUN_DIR="$HOME/checkpoints/alpamayo-vlnce/baseline-epoch1"

# Check the counts and learning-rate schedule without launching training.
bash data/vlnce/train.sh --plan
bash data/vlnce/train.sh
```

`EPOCHS` takes a positive integer and overrides `STEPS`. The launcher reads
`counts.json` and sets both `max_steps` and `trainer.lr_schedule_steps` to
`EPOCHS × ceil((frames + 5 × episodes) / GLOBAL_BATCH)`. Warmup runs once at the
start, followed by one cosine decay to 1% of the peak rate over the remaining updates.
With `EPOCHS` unset, the launcher retains the fixed-step defaults of 2,000 updates
on a 12,000-step schedule.

The recipe drops partial global batches. In epoch mode the adapter repeats a
deterministic selection of samples before shuffling to keep every training row.
For 7,330,074 frames and 107,550 episodes this gives 7,867,824 samples including
the extra terminal rows. At batch 128, 80 more draws fill the last batch for
61,468 updates. This changes the shuffle order, so start epoch mode in a new run
directory even if you already have a fixed-step checkpoint.

Follow progress with `tail -f "$RUN_DIR/train.log"`. The example saves every 500
updates and retains the last two checkpoints. If the allocation expires, restore
the same environment, index, run directory, GPU count and training settings in
the next allocation. To select the latest complete checkpoint, run

```bash
RESUME_FROM=auto bash data/vlnce/train.sh --plan
RESUME_FROM=auto bash data/vlnce/train.sh
```

You can also set `RESUME_FROM` to a specific `$RUN_DIR/train/checkpoint-<step>`.
Keep `EPOCHS=1` when continuing one epoch. The trainer restores the optimizer,
scheduler and update count and skips the batches already covered at that checkpoint.
Updates since the last complete save are repeated.

On success, the launcher exports `train/final` to `$RUN_DIR/export` and checks that
the inference package can load it. Use that export for
[closed-loop evaluation](../../evaluation/VLN-CE/README.md) on held-out scenes.
Training loss alone does not measure navigation success.
