#!/usr/bin/env bash
set -euo pipefail
umask 077
export QIHC_ENV="${QIHC_ENV:-/inspire/hdd/global_user/czxs25210022/why/envs/qihc-cu128}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
py="$QIHC_ENV/bin/python"
s=experiments.scale_certificate_v1
cd "$(dirname "$0")/../.."
case "${1:-}" in
 test) exec "$py" -m unittest "$s.test_certificate" "$s.test_example";;
 build|verify|example) entry="$1"; shift; exec "$py" -m "$s.$entry" "$@";;
 *) echo "run.sh test | build EVIDENCE NEW_DIRECTORY | verify EVIDENCE [--certificates DIRECTORY] | example EVIDENCE" >&2; exit 2;;
esac
