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
p=experiments.named_selection_v1
case "${1:-}" in
    test) exec "$py" -m unittest "$p.test_study" ;;
    prepare|status|replay|score) exec "$py" -m "$p.study" "$@" ;;
    *) echo 'usage: run.sh {test|prepare|status|replay|score}' >&2; exit 2 ;;
esac
