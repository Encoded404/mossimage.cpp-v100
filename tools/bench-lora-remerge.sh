#!/bin/sh
# Measures the four re-merge schemes on the real MOSS INT8 ConvRot block through the engine's device path:
#   pristine     restore the base and requantize the whole row (the accurate path; takes MI_LORA_MERGE_RANGE)
#   total        restore the base and add the integer total delta on its scale (one rotation, no scale write);
#                127 only: the microbench calls the kernel directly, but the product path falls back to pristine at 125
#   delta        add new-minus-old integer steps to the rows as they are (no pristine read, no upload)
#   delta-dither delta with the fixed dither (linear strength response)
# One row per (scheme, module): ms, GB/s (of the q plane the scheme touches), err vs the exact W + strength*Delta,
# alpha (realized strength), changed. `delta` is timed as a 1.0 -> 0.5 change from the rows the 1.0 merge left.
#
# usage: tools/bench-lora-remerge.sh [-b BIN] [-s "pristine total delta delta-dither"] [-r RANGE] [-o OUT]
set -eu
bin=${MOSSINFER_TESTS:-build/linux-cuda12-sm70/mossinfer_tests}
schemes="pristine total delta delta-dither"
range=${MI_LORA_MERGE_RANGE:-125}
docker=${MOSSINFER_DOCKER:-}
out=
while [ $# -gt 0 ]; do
  case $1 in
    -b) bin=$2; shift 2 ;;
    -s) schemes=$2; shift 2 ;;
    -r) range=$2; shift 2 ;;
    -d) docker=$2; shift 2 ;;
    -o) out=$2; shift 2 ;;
    *) echo "bench-lora-remerge: unknown $1" >&2; exit 2 ;;
  esac
done
run() {
  if [ -n "$docker" ]; then
    docker exec -e MI_LORA_BENCH=1 -e MI_LORA_REMERGE="$1" -e MI_LORA_MERGE_RANGE="$range" "$docker" \
      "$bin" --gtest_filter=LoraBlock.MergeSchemeBench 2>&1
  else
    MI_LORA_BENCH=1 MI_LORA_REMERGE="$1" MI_LORA_MERGE_RANGE="$range" \
      "$bin" --gtest_filter=LoraBlock.MergeSchemeBench 2>&1
  fi
}
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT INT TERM
: > "$tmp"
for s in $schemes; do run "$s" | grep '^\[lora-bench\]' >> "$tmp" || true; done
if [ -n "$out" ]; then cp "$tmp" "$out"; fi
printf '%-13s %-22s %9s %8s %8s %7s %8s\n' scheme module ms GB/s err alpha changed
sed -n 's/.*scheme=\([^ ]*\) range=[^ ]* module=\([^ ]*\) ms=\([^ ]*\) gbps=\([^ ]*\) err=\([^ ]*\) alpha=\([^ ]*\) changed=\([^ ]*\).*/\1 \2 \3 \4 \5 \6 \7/p' "$tmp" |
while read -r s m ms gb e a c; do printf '%-13s %-22s %9s %8s %8s %7s %8s\n' "$s" "$m" "$ms" "$gb" "$e" "$a" "$c"; done
