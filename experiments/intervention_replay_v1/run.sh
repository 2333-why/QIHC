#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$1" in
  control|feedback|audit) exec "$QIHC_ENV/bin/python" -u -m "experiments.intervention_replay_v1.$1" ;;
  *) exit 2 ;;
esac
