#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
py="$QIHC_ENV/bin/python"
mod=experiments.decision_audit_v1
case "$1" in
prepare) exec "$py" -m "$mod.run" prepare ;;
run)
  case "$2" in 42|43|44|45) ;; *) exit 2;; esac
  end=${QIHC_DEADLINE:-$(date -u -d "2026-12-23 07:45:00 UTC" +%s)}
  left=$((end-$(date -u +%s)))
  if (( left <= 0 )); then echo "Deadline elapsed"; exit 124; fi
  exec timeout -k 15s "$left" "$py" -m "$mod.run" run "$2" ;;
check) exec "$py" -m unittest "$mod.test_run" ;;
*) exit 2;;
esac
