#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
py="$QIHC_ENV/bin/python"
case "$1" in
prepare) exec "$py" -m experiments.structure_ablation_v1.study prepare ;;
gpu) exec timeout --signal=TERM --kill-after=60s 23h "$py" -m experiments.structure_ablation_v1.study gpu ;;
score) exec "$py" -m experiments.structure_ablation_v1.score "${2:-990}" ;;
smoke) exec "$py" -m experiments.structure_ablation_v1.test_snapshot ;;
check) exec "$py" -m unittest experiments.structure_ablation_v1.test_study ;;
*) exit 2 ;;
esac
