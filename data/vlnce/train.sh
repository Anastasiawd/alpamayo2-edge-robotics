#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside a GPU allocation. See README.md for environment and index setup.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && $1 != --plan ]]; then
    echo "Usage: bash data/vlnce/train.sh [--plan]" >&2
    exit 2
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
recipe=${RECIPE:-"$HOME/alpamayo-recipes/recipes/alpamayo2edge_robotics_sft"}
python=${TRAIN_PYTHON:-"$recipe/.venv/bin/python"}
index=${INDEX:-"$here/../../outputs/vlnce/index"}
index=$(realpath "$index")
[[ -f $index/counts.json ]] || { echo "Missing index at $index" >&2; exit 1; }
gpus=${GPUS:-1}
micro=${MICRO_BATCH:-4}
batch=${GLOBAL_BATCH:-1000}
steps=${STEPS:-2000}
warmup=${WARMUP:-400}
save=${SAVE_STEPS:-100}
for value in "$gpus" "$micro" "$batch"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive batch and GPU counts" >&2; exit 2; }
done
if (( batch % (gpus * micro) )); then
    echo "GLOBAL_BATCH must be divisible by GPUS * MICRO_BATCH" >&2
    exit 2
fi
args=()
schedule=12000
copies=0
if [[ -n ${EPOCHS:-} ]]; then
    # Keep the count and the dataset's terminal weighting in sync.
    [[ $EPOCHS =~ ^[1-9][0-9]*$ ]] || { echo "EPOCHS must be a positive integer" >&2; exit 2; }
    copies=5
    steps=$("$python" - "$index/counts.json" "$EPOCHS" "$batch" "$copies" <<'PY'
import json
import sys
from pathlib import Path

epochs, batch, copies = map(int, sys.argv[2:])
counts = json.loads(Path(sys.argv[1]).read_text())
samples = sum(c["frames"] + copies * c["episodes"] for c in counts.values())
if samples < 1:
    sys.exit("Empty dataset")
padding = -samples % batch
updates = (samples + padding) // batch
print(f"{epochs} epoch(s), {samples} samples + {padding} padding, {updates} updates/epoch",
      file=sys.stderr)
print(epochs * updates)
PY
    )
    schedule=$steps
    args+=("data.train_dataset.last_row_extra_copies=$copies"
           "+data.train_dataset.pad_to_batch=$batch")
fi
echo "GPUs=$gpus micro=$micro accumulation=$((batch / (gpus * micro))) global=$batch"
echo "max_steps=$steps warmup_steps=$warmup lr_schedule_steps=$schedule save_steps=$save"
if [[ -n ${RESUME_FROM:-} ]]; then
    if [[ $RESUME_FROM == auto ]]; then
        : "${RUN_DIR:?Set RUN_DIR to the run to resume}"
        resume_dir="$RUN_DIR/train"
    else
        resume_dir=$(realpath "$RESUME_FROM")
    fi
    if [[ $RESUME_FROM == auto || -n ${EPOCHS:-} ]]; then
        resume_dir=$("$python" "$here/resume.py" "$resume_dir" "$gpus" "$micro" "$batch" \
            "$steps" "$schedule" "$warmup" "$index" "$copies")
    fi
    echo "Resuming from $resume_dir"
    args+=("trainer.resume_from_checkpoint=$resume_dir")
fi
if [[ ${1:-} == --plan ]]; then exit 0; fi
: "${BASE_CHECKPOINT:?Point BASE_CHECKPOINT at the release directory}"
: "${RUN_DIR:?Set RUN_DIR to a new output directory or one to resume}"
base=$(realpath "$BASE_CHECKPOINT")
mkdir -p "$RUN_DIR"
run=$(realpath "$RUN_DIR")
exec 9>"$run/.lock"
flock -n 9 || { echo "Run already active at $run" >&2; exit 1; }
export PATH="$(dirname "$python"):${CUDA_HOME:+$CUDA_HOME/bin:}$PATH"
export PYTHONPATH="$here:$recipe/..:$recipe/../../src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
cd "$recipe"
if [[ -z ${RESUME_FROM:-} && -e $run/train ]]; then
    echo "Set RESUME_FROM to a complete checkpoint or use a fresh RUN_DIR." >&2
    exit 1
fi
{
    date -Is
    git rev-parse HEAD
    echo "Slurm job ${SLURM_JOB_ID:-none}, devices ${CUDA_VISIBLE_DEVICES:-all}"
    "$python" -m torch.distributed.run --standalone --nproc_per_node "$gpus" \
        -m alpamayo2edge_robotics_sft.train --config-name sft_indoor \
        "model.pretrained_model_name_or_path=$base" "data.prepared_dir=$index" \
        data.train_dataset._target_=interndata.InternDataEpisodes \
        "paths.output_dir=$run/train" "max_steps=$steps" "global_batch_size=$batch" \
        "trainer.per_device_train_batch_size=$micro" "trainer.warmup_steps=$warmup" \
        "trainer.lr_schedule_steps=$schedule" \
        "trainer.save_steps=$save" trainer.logging_steps=1 trainer.dataloader_num_workers=3 \
        "${args[@]}"
    "$python" -m alpamayo2edge_robotics_sft.export \
        --checkpoint "$run/train/final" --base "$base" --out "$run/export"
    echo "Export complete at $run/export"
    date -Is
} 2>&1 | tee -a "$run/train.log"
