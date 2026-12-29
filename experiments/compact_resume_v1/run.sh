#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
runner=("$QIHC_ENV/bin/python" -m experiments.compact_resume_v1.study)
case "${1:-}" in
    prepare|status|score|summarize)
        exec "${runner[@]}" "$@" ;;
    gpu)
        [[ "$#" == 3 && "$2" =~ ^(llama|b|c)$ && "$3" =~ ^[1-9][0-9]{0,3}$ ]] || {
            echo 'usage: run.sh gpu {llama|b|c} MINUTES' >&2
            exit 2
        }
        nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
        exec timeout -k 15 "${3}m" "${runner[@]}" gpu "$2" "$(( $(date +%s) + $3 * 60 ))" ;;
    *) echo 'usage: run.sh {prepare|status|gpu|score|summarize} ...' >&2; exit 2 ;;
esac
