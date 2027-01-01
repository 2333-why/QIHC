#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export QIHC_CHAIN="${QIHC_CHAIN:-$QIHC_BASE/results/E005-1.143_chain}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py="$QIHC_ENV/bin/python"
p=experiments.chain_witness_v1
case "${1:-}" in
    build) exec "$py" -m "$p.signed";;
    test) exec "$py" -m unittest "$p.test_certificate" "$p.test_study" "$p.test_signed" "$p.test_audit";;
    prepare|run|status|seal|certificates) exec "$py" -m "$p.study" "$@";;
    report) exec "$py" -m "$p.report";;
    audit) shift; exec "$py" -m "$p.audit" "$@";;
    *) echo 'run.sh build/test/prepare/run/status/seal/certificates/report/audit' >&2; exit 2;;
esac
