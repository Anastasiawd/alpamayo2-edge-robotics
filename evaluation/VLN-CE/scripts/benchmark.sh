#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# A resumable benchmark campaign in a dedicated VLNCE_OUTPUT_ROOT.
set -euo pipefail
shopt -s nullglob
scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
usage() {
    echo "Usage: $0 plan|oracle|quick|full [r2r|rxr]" >&2
    echo "       $0 report [r2r|rxr] [full|quick]" >&2
    echo "       $0 replay r2r|rxr EPISODE_ID [full|quick]" >&2
    exit 2
}
command=${1:-plan}
tasks=(r2r rxr)
case ${2:-} in
    r2r|rxr) tasks=("$2") ;;
    '') ;;
    *) usage ;;
esac
case $command in
    oracle) (( $# == 1 )) || usage
        export VLNCE_OUTPUT_ROOT="${VLNCE_OUTPUT_ROOT:?}/oracle"
        exec "$scripts/launch_eval.sh" --task r2r --policy oracle --episodes '10 129 442 1022' ;;
    plan|full|quick) (( $# <= 2 )) || usage
        size=$command
        if [[ $command == plan ]]; then size=full; fi ;;
    report) (( $# <= 3 )) || usage; size=${3:-full} ;;
    replay) (( $# == 3 || $# == 4 )) && [[ $3 =~ ^[0-9]+$ ]] || usage; size=${4:-full} ;;
    *) usage ;;
esac
[[ $size == full || $size == quick ]] || usage
root=$(realpath -m "${VLNCE_OUTPUT_ROOT:?}/$size")
for task in "${tasks[@]}"; do
    export VLNCE_OUTPUT_ROOT="$root/$task"
    options=(--task "$task" --mode benchmark --policy model --shards "${SHARDS:-2}")
    if [[ $size == full ]]; then
        options+=(--num-episodes all)
    else
        options+=(--num-episodes 20 --save-frames)
    fi
    if [[ $command == plan ]]; then
        "$scripts/launch_eval.sh" "${options[@]}" --dry-run |
            awk '/^\[vlnce\] job.sh:/ { body=1 } !body && /^(task|expected|mode|shards|checkpoint|seed_base)=/ { print }'
        continue
    fi
    records=("$VLNCE_OUTPUT_ROOT"/*/run.env)
    if (( ${#records[@]} > 1 )); then
        echo "Multiple runs under $VLNCE_OUTPUT_ROOT. Select one with launch_eval.sh --resume." >&2
        exit 1
    fi
    if (( ${#records[@]} )); then
        run=${records[0]%/run.env}
        if [[ $command == replay ]]; then
            exec "$HABITAT_PYTHON" "$scripts/replay_case.py" "$run" "$3"
        fi
        if [[ $command != report ]]; then
            if [[ -f $run/summary.json ]] && "$HABITAT_PYTHON" -c \
                'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["complete"])' "$run/summary.json"; then
                echo "Already completed $run"
            else
                "$scripts/launch_eval.sh" "${options[@]}" --resume "$run"
            fi
        fi
    else
        if [[ $command == replay || $command == report ]]; then
            echo "No run at $VLNCE_OUTPUT_ROOT" >&2
            exit 1
        fi
        "$scripts/launch_eval.sh" "${options[@]}"
        records=("$VLNCE_OUTPUT_ROOT"/*/run.env)
        (( ${#records[@]} == 1 )) || exit 1
        run=${records[0]%/run.env}
    fi
    "$HABITAT_PYTHON" -m vlnce_eval.runner.failures "$run"
    if [[ ! -e "$VLNCE_OUTPUT_ROOT/failures" ]]; then
        ln -s "$run/failures" "$VLNCE_OUTPUT_ROOT/failures"
    fi
done
