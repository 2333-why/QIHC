#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
py="$QIHC_ENV/bin/python"
mod=experiments.structural_policy_v1
mode="$1"
shift
case "$mode" in
 prepare) exec "$py" -m "$mod.cohort" ;;
 preflight) exec "$py" -m "$mod.infer" preflight "$@" ;;
 gpu)
   nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
   end=$("$py" -c 'from experiments.blind_transfer_v1.common import STOP;print(STOP)')
   remain=$((end-$(date +%s)))
   ((remain>30)) || exit 124
   exec timeout -k 15 "$remain" "$py" -m "$mod.infer" gpu "$@" ;;
 status|replay|report) exec "$py" -m "$mod.evaluate" "$mode" "$@" ;;
 *) exit 2 ;;
esac
