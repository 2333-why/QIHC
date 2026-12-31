#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-/inspire/hdd/global_user/czxs25210022/why/envs/qihc-cu128}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
py="$QIHC_ENV/bin/python"
s=experiments.scale_topology_v1
case "${1:-}" in
  build) exec "$py" -m "$s.build";;
  test) exec "$py" -m unittest experiments.scale_matched_v1.test_matched "$s.test_topology";;
  report) exec "$py" -m "$s.report";;
  prepare|run|status|seal) exec "$py" -m "$s.study" "$@";;
  *) echo 'run.sh build|test|prepare --cores I J [--preflight-core N]|run --shard N|status|seal|report' >&2; exit 2;;
esac
