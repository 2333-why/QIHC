#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$QIHC_BASE/results/E005-1.83-84_fair/numba-main"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
if [ "$1" = "prepare" ];then exec "$QIHC_ENV/bin/python" -m experiments.fair_cut_test_v1.data;fi
exec "$QIHC_ENV/bin/python" -m experiments.fair_cut_test_v1.run "$@"
