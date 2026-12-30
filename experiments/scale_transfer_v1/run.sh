#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-/inspire/hdd/global_user/czxs25210022/why/envs/qihc-cu128}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
py="$QIHC_ENV/bin/python"
s=experiments.scale_transfer_v1
case "${1:-}" in
  build) exec "$py" -m experiments.scale_cut_v1.build;;
  test) exec "$py" -m unittest experiments.scale_cut_v1.test_scale "$s.test_transfer";;
  prepare|run|status|seal) exec "$py" -m "$s.study" "$@";;
  report) shift; exec "$py" -m "$s.report" "$@";;
  *) echo 'run.sh build|test, prepare lift|gset --cores N M, run lift|gset --shard J, status|seal|report lift|gset' >&2; exit 2;;
esac
