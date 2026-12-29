#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  test) exec "$QIHC_ENV/bin/python" -m unittest experiments.feedback_timing_v1.test_study ;;
  prepare|replay|score|status) exec "$QIHC_ENV/bin/python" -m experiments.feedback_timing_v1.study "$@" ;;
  *) echo 'usage: run.sh {test|prepare|replay|score|status}' >&2; exit 2 ;;
esac
