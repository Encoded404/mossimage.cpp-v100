#!/bin/sh
# Benchmarks the block-scale INT8 GEMM (int8_block) against the per-row INT8 GEMM at the 8484-row 1024^2 DiT step,
# and prints the engine's own table plus its projected step cost. One process, one device, no knobs: the block
# kernel has no runtime knobs, its tile is chosen from m by the engine (128x128 at m >= 1024, 64x128 below).
#
# What the columns mean (docs/block-performance.md has the measured numbers and the recommendation):
#   [sm70 block resources]  the compiled kernel's threads, registers, spill bytes and shared KiB per tile/policy.
#   [sm70 block bench]      per site (qkv 9216x3072, o 3072x3072, up_gate 16384x3072 SiTU, down 3072x8192) and m
#                           (1, 64, 128, 1024, 8484): row ms, block ms and their ratio. block = 32/64/128 values per
#                           scale; kind 0 = f16 block step, kind 1 = rel8 row max + U8 fraction; fold post = the exact
#                           per-block fold, pre = the fp16 pre-scale-B transform (the m >= 1024 policy).
#   [sm70 block step]       the four-site sum at m = 8484, its ratio to the row GEMM, and the projected step (the
#                           harness's 1880 ms V100 step with the GEMMs at 84% of it: 1880*(0.16+0.84*ratio)).
#
# usage: tools/bench-block-gemm.sh [options]
#   -b, --bin PATH      the mossinfer_tests binary (default: $MOSSINFER_TESTS, else build/*/mossinfer_tests)
#   -d, --docker NAME   run inside that container (docker exec NAME); with this, -b is the in-container path,
#                       e.g. -d moss-v100-build -b /src/build/blockwire/mossinfer_tests
#   -a, --accuracy      run GpuSm70Block.PreScaleWithinRationalTolerance first and stop if it fails
#   -l, --log PATH      keep the raw harness output (default: /tmp/mossinfer-block-gemm.<pid>.log)
#   -h, --help          this text
#
# A device is required for the bench (the test skips elsewhere); the accuracy test is a 4-site tolerance check.
set -eu

bin=${MOSSINFER_TESTS:-}
log=
docker=
accuracy=0
while [ $# -gt 0 ]; do
  case $1 in
    -b|--bin) bin=$2; shift 2 ;;
    -l|--log) log=$2; shift 2 ;;
    -d|--docker) docker=$2; shift 2 ;;
    -a|--accuracy) accuracy=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "bench-block-gemm: unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$bin" ] && [ -z "$docker" ]; then
  bin=$(ls build/*/mossinfer_tests 2>/dev/null | head -1 || true)
fi
if [ -z "$bin" ]; then
  echo "bench-block-gemm: no mossinfer_tests (use -b PATH; with -d it is the in-container path)" >&2
  exit 2
fi
if [ -z "$docker" ] && [ ! -x "$bin" ]; then
  echo "bench-block-gemm: not executable: $bin" >&2
  exit 2
fi
if [ -z "$log" ]; then
  log=/tmp/mossinfer-block-gemm.$$.log
fi

run() {
  if [ -n "$docker" ]; then
    docker exec "$docker" "$1" --gtest_filter="$2"
  else
    "$1" --gtest_filter="$2"
  fi
}

if [ "$accuracy" = 1 ]; then
  echo "== pre-scale accuracy (4 sites, f16 and rel8)" >&2
  run "$bin" "GpuSm70Block.PreScaleWithinRationalTolerance" || {
    echo "bench-block-gemm: the pre-scale accuracy test failed; not benching" >&2
    exit 1
  }
fi

echo "== block GEMM vs row GEMM, m = 8484 (log: $log)" >&2
run "$bin" "GpuSm70Block.ThroughputAgainstRowPath" | tee "$log"
