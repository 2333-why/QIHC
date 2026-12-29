#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$QIHC_BASE/results/E005-1.79-80_cut/numba-run-v2"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py="$QIHC_ENV/bin/python"
mod=experiments.cut_readout_v1
case "$1" in
 prepare) exec "$py" -m "$mod.data" ;;
 run|status|report) exec "$py" -m "$mod.run" "$@" ;;
 *) exit 2 ;;
esac
