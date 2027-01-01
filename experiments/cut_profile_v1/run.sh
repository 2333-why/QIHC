#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export QIHC_CHAIN="${QIHC_CHAIN:-$QIHC_BASE/results/E005-1.143_chain}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py="$QIHC_ENV/bin/python"
p=experiments.cut_profile_v1
case "${1:-}" in
    build) "$py" -m experiments.scale_matched_v1.build; exec "$py" -m "$p.build";;
    test) exec "$py" -m unittest "$p.test_profile";;
    pilot) exec "$py" -m "$p.pilot";;
    *) echo 'run.sh build/test/pilot' >&2; exit 2;;
esac
