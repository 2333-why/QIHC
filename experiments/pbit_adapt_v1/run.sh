#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
py="$QIHC_ENV/bin/python"
mod=experiments.pbit_adapt_v1
case "$1" in
 check) exec "$py" -m unittest "$mod.test_study" ;;
 prepare) exec "$py" -m "$mod.study" prepare ;;
 run|score)
  case "$2" in 50|51|52|53|54) ;; *) exit 2;; esac
  end=${QIHC_DEADLINE:-$(date -u -d '2026-12-26 15:30:00 UTC' +%s)}
  left=$((end-$(date -u +%s)))
  if ((left<=0));then echo 'Deadline elapsed';exit 124;fi
  if [[ "$1" == run && "$2" -ge 53 ]];then
   nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
   export QIHC_WORKERS=12
  fi
  exec timeout -k 20s "$left" "$py" -m "$mod.study" "$1" "$2" ;;
 *) exit 2 ;;
esac
