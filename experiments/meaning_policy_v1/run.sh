#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
p=experiments.meaning_policy_v1
py="$QIHC_ENV/bin/python"
case "${1:-}" in
    test) exec "$py" -m unittest "$p.test_design" ;;
    prepare) exec "$py" -m "$p.design" ;;
    status) exec "$py" -m "$p.decode" status ;;
    gpu)
        [[ "$#" == 2 && "$2" =~ ^[1-9][0-9]{0,2}$ ]] || exit 2
        nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
        end=$(( $(date +%s) + $2 * 60 ))
        for lane in 76 72 71 ; do
            left=$((end - $(date +%s)))
            ((left>30)) || exit 3
            timeout -k 15 "${left}s" "$py" -m "$p.decode" "$lane" "$end"
        done ;;
    pack) exec "$py" -m "$p.decode" pack ;;
    *) echo 'run.sh {test|prepare|gpu minutes|status|pack}' >&2; exit 2 ;;
esac
