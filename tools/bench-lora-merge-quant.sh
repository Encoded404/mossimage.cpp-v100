#!/bin/sh
# Measures the INT8 merge's re-quantization range on the real MOSS INT8 ConvRot block and a real/synthetic adapter,
# through the engine's own device merge, and prints one row per (range, module):
#   scheme=pristine, range in {127,126,125,120}, module in {q,k,v,o,ffn_up_gate,ffn_down}
#   ms     wall time per merge (CUDA events, 10 iterations after a warm-up)
#   GB/s   read + write of the q plane
#   err    ||stored - (W + strength*Delta)|| / ||W + strength*Delta|| on the host (the merge's own loss)
#   alpha  <stored - W, Delta> / ||Delta||^2 (realized strength; 1 is the requested one)
#   changed fraction of int8 values that moved
# The range is MI_LORA_MERGE_RANGE (default 125); 127 is the file grid, 125 the measured dither.
#
# usage: tools/bench-lora-merge-quant.sh [-b BIN] [-r "127 126 125 120"] [-d DOCKER] [-o OUT]
set -eu
bin=${MOSSINFER_TESTS:-build/linux-cuda12-sm70/mossinfer_tests}
ranges="127 126 125 120"
docker=${MOSSINFER_DOCKER:-}
out=
while [ $# -gt 0 ]; do
  case $1 in
    -b) bin=$2; shift 2 ;;
    -r) ranges=$2; shift 2 ;;
    -d) docker=$2; shift 2 ;;
    -o) out=$2; shift 2 ;;
    *) echo "bench-lora-merge-quant: unknown $1" >&2; exit 2 ;;
  esac
done
run() {
  if [ -n "$docker" ]; then
    docker exec -e MI_LORA_BENCH=1 -e MI_LORA_MERGE_RANGE="$1" -e MI_LORA_REMERGE=pristine "$docker" \
      "$bin" --gtest_filter=LoraBlock.MergeSchemeBench 2>&1
  else
    MI_LORA_BENCH=1 MI_LORA_MERGE_RANGE="$1" MI_LORA_REMERGE=pristine \
      "$bin" --gtest_filter=LoraBlock.MergeSchemeBench 2>&1
  fi
}
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT INT TERM
: > "$tmp"
for r in $ranges; do run "$r" | grep '^\[lora-bench\]' >> "$tmp" || true; done
if [ -n "$out" ]; then cp "$tmp" "$out"; fi
printf '%-8s %-22s %9s %8s %8s %7s %8s\n' range module ms GB/s err alpha changed
sed -n 's/.*range=\([^ ]*\) module=\([^ ]*\) ms=\([^ ]*\) gbps=\([^ ]*\) err=\([^ ]*\) alpha=\([^ ]*\) changed=\([^ ]*\).*/\1 \2 \3 \4 \5 \6 \7/p' "$tmp" |
while read -r r m ms gb e a c; do printf '%-8s %-22s %9s %8s %8s %7s %8s\n' "$r" "$m" "$ms" "$gb" "$e" "$a" "$c"; done
