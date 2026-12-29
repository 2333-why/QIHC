#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
py="$QIHC_ENV/bin/python"
p=experiments.paired_graphs_v1
case "${1:-}" in
    test) exec "$py" -m unittest "$p.test_study" ;;
    prepare) exec "$py" -m "$p.panel" ;;
    status|score|replay) exec "$py" -m "$p.study" "$@" ;;
    gpu)
        [[ "$#" == 2 && "$2" =~ ^[1-9][0-9]{0,2}$ ]] || exit 2
        nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
        end=$(( $(date +%s) + $2 * 60 ))
        exec timeout -k 15 "${2}m" "$py" -m "$p.study" gpu "$end" ;;
    *) echo 'usage: run.sh {test|prepare|status|gpu|replay|score}' >&2; exit 2 ;;
esac
