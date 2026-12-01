#!/usr/bin/env bash
# End-to-end, real model, same trace, three data paths:
#   cpu        CPU codec, CPU decode of SSD hits, fp16 attention
#   cuda       GPU codec + GPU dequantize/scatter loader, fp16 attention (store.codec_device=cuda)
#   cuda-int8  closed int8 loop: SSD int8 -> GPU int8 cache (repack, no decode) -> int8 attention ->
#              finished int8 blocks back to the store (store.gpu_kv=int8)
#   bash linux/gpu_loop_e2e.sh [reps]
set -uo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source ~/.venvs/kvwear/bin/activate
export PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.1} PYTHONPATH=$PWD
REPS=${1:-2}
OUT=results/cuda/loop
mkdir -p "$OUT"
python -c "from kvwear import cuda; assert cuda.available(), cuda.unavailable_reason(); print('cuda ext ok')" || exit 1
run() {  # config policy mode rep extra...
  local cfg=$1 pol=$2 mode=$3 rep=$4; shift 4
  local id; id="$(basename "$cfg" .yaml)-$pol-$mode-r$rep"
  local dev=cuda kv=fp16
  [[ $mode == cpu ]] && dev=cpu
  [[ $mode == cuda-int8 ]] && kv=int8
  echo "[$(date +%H:%M:%S)] $id"
  python -W ignore -m kvwear.runner --config "$cfg" --policy "$pol" --run-id "$id" --quiet \
    --set "results_dir=$OUT" --set "store.codec_device=$dev" --set "store.gpu_kv=$kv" "$@" \
    > /dev/null 2>"$OUT/$id.err" || { echo "   FAILED (see $OUT/$id.err)"; return; }
  rm -f "$OUT/$id.err"
}
for rep in $(seq 1 "$REPS"); do
  for pol in spill_int8 reuse_int8; do
    for mode in $(printf 'cpu\ncuda\ncuda-int8\n' | shuf); do
      run configs/default.yaml "$pol" "$mode" "$rep" --set store.ram_mb=256
    done
  done
  for mode in $(printf 'cpu\ncuda\ncuda-int8\n' | shuf); do
    run configs/qwen_long.yaml reuse_int8 "$mode" "$rep"
  done
done
python -m kvwear.cuda.compare_loop --runs "$OUT/runs" --out "$OUT"
