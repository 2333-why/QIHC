#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
py="$QIHC_ENV/bin/python"
mod=experiments.confirm_v1
case "$1" in
 assets) exec "$py" -m "$mod.assets" ;;
 prepare) exec "$py" -m "$mod.prepare" ;;
 small) exec "$py" -c 'from experiments.confirm_v1.common import small;small()' ;;
 check) exec "$py" -m unittest "$mod.test_confirm" ;;
 gpu|score)
  case "$2" in 46|47|48|49) ;; *) exit 2;; esac
  k="${3:-1}"
  [[ "$k" =~ ^[124]$ ]] || exit 2
  if [[ "$1" == gpu ]];then
   nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
   pids=()
   for ((i=0;i<k;i++));do
    CUDA_VISIBLE_DEVICES="$i" "$py" -m "$mod.infer" "$2" "$i" "$k" &
    pids+=("$!")
   done
   fail=0
   for p in "${pids[@]}";do wait "$p" || fail=1;done
   ((fail==0)) || exit 1
  fi
  exec "$py" -m "$mod.score" "$2" "$k" ;;
 *) exit 2;;
esac
