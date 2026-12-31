#!/usr/bin/env bash
set -euo pipefail
umask 077
export QIHC_ENV="${QIHC_ENV:-/inspire/hdd/global_user/czxs25210022/why/envs/qihc-cu128}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
py="$QIHC_ENV/bin/python"
s=experiments.scale_crossover_v1
cd "$(dirname "$0")/../.."
case "${1:-}" in
 build) "$py" -m experiments.scale_topology_v1.build; exec "$py" -m "$s.build";;
 test) exec "$py" -m unittest "$s.test_study";;
 prepare|run|status|seal) exec "$py" -m "$s.study" "$@";;
 report) exec "$py" -m "$s.report";;
 *) echo 'run.sh build|test|prepare --cores I J|run --shard N|status|seal|report' >&2;exit 2;;
esac
