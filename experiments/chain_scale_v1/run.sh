#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export QIHC_CHAIN="${QIHC_CHAIN:-$QIHC_BASE/results/E005-1.143_chain}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py="$QIHC_ENV/bin/python"
p=experiments.chain_scale_v1
case "${1:-}" in
    build) "$py" -m experiments.scale_matched_v1.build; exec "$py" -m experiments.cut_profile_v1.build;;
    test) exec "$py" -m unittest experiments.cut_profile_v1.test_profile "$p.test_study";;
    prepare|run|status|seal) exec "$py" -m "$p.study" "$@";;
    report) exec "$py" -m "$p.report";;
    *) echo 'run.sh build/test/prepare/run/status/seal/report' >&2; exit 2;;
esac
