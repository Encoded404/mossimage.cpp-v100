#!/bin/sh
# Benchmarks the Volta (sm_70) knobs of docs/sm70.md and prints one comparison table per benchmark.
#
# Each setting runs in its own process, because the knobs are read once per process: an A/B is two runs, never a getenv
# per launch. The numbers come from the engine's own harness, at the shapes the DiT and the text encoder run:
#
#   gemm  the INT8 ConvRot GEMMs at the 8484-row 1024x1024 step (qkv 9216x3072, o 3072x3072, up_gate 16384x3072,
#         down 3072x8192): ms per site plus the harness's projected step. Knobs: MI_SM70_INT8_BAND (CTA order;
#         `shipped` is the default rule, `plain` the order it used to be), MI_SM70_INT8_L2_PREFETCH (mainloop hint),
#         MI_SM70_INT8_TILE (tile shape), MI_SM70_INT8_WARPS (16 = the 16-warp mainloop),
#         MI_QUANT_EPILOGUE_ROUNDING (exact = the reference's rounding in the fused epilogues; fused is the
#         default, and the harness prints an epilogue row for each mode at every site).
#   attn  the text encoder's causal head_dim-256 attention at long prompts. Knobs: MI_SM70_ATTN_TE_ROWS (64 = the four-warp
#         tile; 96, six warps, is the default), MI_SM70_ATTN_L2_PREFETCH (0 = no L2 hint for the next K/V tile).
#   dit   the DiT's non-causal head_dim-128 attention at the 1024^2 and 2048^2 sequence lengths, which is the other half
#         of what MI_SM70_ATTN_L2_PREFETCH reaches (that kernel runs 12 warps). Knobs: MI_SM70_ATTN_DIT_ROWS (64 = the
#         four-warp tile that fits two blocks per SM, at three times the K/V re-read; 192, twelve warps, is the default);
#         MI_SM70_ATTN_DIT_PIPE (0 = the single-tile kernel; the two-tile pipeline at 128 rows is the default, and any
#         MI_SM70_ATTN_DIT_ROWS value also selects the single-tile kernel),
#         MI_SM70_ATTN_DIT_SPLITD (1 = the output split across a warp pair: 128 rows, 16 warps),
#         MI_SM70_ATTN_TE_ROWS does not apply.
#
# Before a setting is timed its correctness suite runs with the same environment, and a failure stops the run: a staged
# attention variant whose store was never called measured 2.09x faster than the shipped kernel by doing no work, and the
# suite that would have caught it had been run with that knob unset. `-x` skips the check.
#
# Read the ms and the harness's TFLOPS, not its "% of peak" column: that one is a per-architecture constant. The
# projected step replaces the measured bf16 step (MI_QUANT_BF16_STEP_MS, default 1380 ms) with these GEMM times, so it
# moves with the knobs but is a model, not a measurement.
#
# usage: tools/bench-sm70.sh [options]
#   -b, --bin PATH      the mossinfer_tests binary (default: $MOSSINFER_TESTS, else build/*/mossinfer_tests)
#   -w, --window MS     measurement window per case (default 1000; passed as MI_QUANT_PERF_WINDOW_MS)
#   -n, --repeat N      run the whole set N times, interleaved, and keep the best per cell (default 1; the
#                       rounds take turns forwards and backwards, with a cooldown between them, see -c)
#   -c, --cooldown SEC  seconds to idle between rounds (default 6; the old 2 s gap left the card hot and
#                       power-drooped for the next round, which biases whichever setting runs after it)
#   -o, --only LIST     comma-separated settings to run, e.g. shipped,band=8,warps=16+band=8
#   -t, --tests LIST    gemm, attn, dit or both (default both = all three)
#   -d, --docker NAME   run inside that container (docker exec -e ... NAME), for a GPU passed through to it
#   -x, --no-check       skip the correctness suite that each setting runs before being timed
#   -q, --quiet         print the tables only
#   -h, --help          this text
#
# On a V100, start with `tools/bench-sm70.sh -w 300`, then confirm the winner with `-n 3 -o <setting>`.
# MI_QUANT_BF16_STEP_MS=<ms> sets the bf16 step the step ms column projects from (harness default 1380).
set -eu

die() {
  printf 'bench-sm70: %s\n' "$*" >&2
  exit 1
}

usage() {
  # Print the header block from its "usage:" line up to set -eu, so the option list cannot drift out of this range.
  awk '/^# usage:/ { on = 1 } on && /^set -eu/ { exit } on' "$0" | sed 's/^# \{0,1\}//'
}

bin=${MOSSINFER_TESTS:-}
docker=${MOSSINFER_DOCKER:-}
window=1000
repeat=1
# Seconds between rounds. A round ends on whichever setting ran last, so without a pause that setting's heat is what the
# next round's first measurement starts from; two seconds lets the card come back to the clock it idles at.
cooldown=6
only=
tests=both
quiet=0
# Each setting's own correctness suite runs before it is timed, and a failure stops the run. -x turns that off for a run
# that only re-measures a kernel whose suite was already green at this commit.
skip_check=0
# The measured bf16 step the harness projects these GEMM times into (its own default when unset). Set it to the bf16
# step on this machine to make the step ms column mean something here.
bf16_step=${MI_QUANT_BF16_STEP_MS:-}

while [ $# -gt 0 ]; do
  case $1 in
    -b | --bin) [ $# -ge 2 ] || die "$1 needs a path"; bin=$2; shift 2 ;;
    -w | --window) [ $# -ge 2 ] || die "$1 needs milliseconds"; window=$2; shift 2 ;;
    -n | --repeat) [ $# -ge 2 ] || die "$1 needs a count"; repeat=$2; shift 2 ;;
    -c | --cooldown) [ $# -ge 2 ] || die "$1 needs seconds"; cooldown=$2; shift 2 ;;
    -o | --only) [ $# -ge 2 ] || die "$1 needs a list"; only=$2; shift 2 ;;
    -t | --tests) [ $# -ge 2 ] || die "$1 needs gemm, attn or both"; tests=$2; shift 2 ;;
    -d | --docker) [ $# -ge 2 ] || die "$1 needs a container name"; docker=$2; shift 2 ;;
    -q | --quiet) quiet=1; shift ;;
    -x | --no-check) skip_check=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *) die "unknown option $1 (try --help)" ;;
  esac
done

case $tests in
  gemm | attn | dit | both) ;;
  *) die "--tests takes gemm, attn, dit or both, not '$tests'" ;;
esac
for n in "$window" "$repeat" "$cooldown"; do
  case $n in '' | *[!0-9]*) die "a number was expected, got '$n'" ;; esac
done
[ "$repeat" -ge 1 ] || die "--repeat must be at least 1"
[ "$cooldown" -ge 0 ] || die "--cooldown must be at least 0"

# ---- the binary ----
if [ -z "$bin" ]; then
  for c in build/linux-cuda12-sm70/mossinfer_tests build/*/mossinfer_tests; do
    if [ -x "$c" ]; then
      bin=$c
      break
    fi
  done
fi
[ -n "$bin" ] || die "no mossinfer_tests under build/: pass --bin"
if [ -z "$docker" ] && [ ! -x "$bin" ]; then
  die "$bin is not executable (pass --bin, or --docker for a container build)"
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

# run <log> <gtest filter> [VAR=VAL ...]: one process with those knobs in its environment, output to <log>.
# The correctness suite a setting's own kernels answer to. A number for a configuration whose suite has never run is not a
# measurement: a staged attention variant whose store was never called measured 2.09x faster than the shipped kernel by
# doing no work, and every test passed because the knob was unset when they ran.
check_filter() {
  case $1 in
    gemm) printf 'GpuQuantKernels.*-GpuQuantKernels.Throughput:GpuQuantKernels.RejectsBadOperands' ;;
    *) printf 'GpuAttention.*-GpuAttention.Hd128Tile*:GpuAttention.Hd256Tile*:GpuAttention.ForcedTileMustMatchHeadDim' ;;
  esac
}

# check <setting> <phase> <log> [VAR=VAL ...]: aborts the run unless that setting's correctness suite passes. run()
# assigns `log`, so the caller's timing path is restored by `put` before it returns.
check() {
  phase=$1
  setting=$2
  timing=$3
  shift 3
  check_log=$timing.check
  run "$check_log" "$(check_filter "$phase")" "$@"
  grep -q "\[  PASSED  \]" "$check_log" ||
    die "$setting fails the correctness suite; not timing it (see $check_log)"
  log=$timing  # run() assigns `log`, so the caller gets its path back
}

run() {
  log=$1
  filter=$2
  shift 2
  set -- "$@" MI_RUN_PERF=1 MI_QUANT_PERF_WINDOW_MS="$window"
  if [ -n "$bf16_step" ]; then set -- "$@" "MI_QUANT_BF16_STEP_MS=$bf16_step"; fi
  status=0
  if [ -n "$docker" ]; then
    args=
    for v in "$@"; do args="$args -e $v"; done
    # The values are plain tokens, so the argument list can be word-split.
    # shellcheck disable=SC2086
    docker exec $args "$docker" "$bin" --gtest_filter="$filter" --gtest_color=no >"$log" 2>&1 || status=$?
  else
    env "$@" "$bin" --gtest_filter="$filter" --gtest_color=no >"$log" 2>&1 || status=$?
  fi
  if [ "$status" -ne 0 ]; then
    tail -n 20 "$log" >&2
    die "the benchmark exited $status, its last lines above (it needs a runnable build on a device it covers)"
  fi
}

# selected <setting>: is it in --only (everything is, without --only)?
selected() {
  if [ -z "$only" ]; then return 0; fi
  case ",$only," in
    *",$1,"*) return 0 ;;
  esac
  return 1
}

# A name --only does not know is a mistake worth stopping for: the phases filter separately, so `-o band=8` alone would
# run nothing in the attention phase and only say "no setting ran" there.
check_only() {
  if [ -z "$only" ]; then return 0; fi
  gemm_names=$(gemm_settings | cut -d'|' -f1 | tr '\n' ' ')
  attn_names=$(attn_settings | cut -d'|' -f1 | tr '\n' ' ')
  dit_names=$(dit_settings | cut -d'|' -f1 | tr '\n' ' ')
  rest=$only
  while [ -n "$rest" ]; do
    case $rest in
      *,*) name=${rest%%,*}; rest=${rest#*,} ;;
      *) name=$rest; rest= ;;
    esac
    [ -n "$name" ] || continue
    known=1
    for list in "$gemm_names" "$attn_names" "$dit_names"; do
      printf '%s\n' "$list" | tr ' ' '\n' | awk -v n="$name" '$0 == n { found = 1 } END { exit !found }' && known=0
    done
    [ "$known" -eq 0 ] ||
      die "--only: no setting named '$name'. GEMM: $gemm_names attention: $attn_names DiT: $dit_names"
  done
}

# The settings this run will measure, one "name|envs" per line, in list order.
select_settings() {
  while IFS='|' read -r name envs; do
    [ -n "$name" ] || continue
    selected "$name" || continue
    printf '%s|%s\n' "$name" "$envs"
  done <"$1"
}

# The order of one round. A round starts from whatever power and clock state the last one left, so the direction
# alternates: without it the setting measured first every round is the one that gets the cooler card.
round_order() {
  if [ "$(( $2 % 2 ))" -eq 0 ]; then
    awk '{ l[NR] = $0 } END { for (i = NR; i > 0; --i) print l[i] }' "$1"
  else
    cat "$1"
  fi
}

announce_phase() {
  if [ "$quiet" -ne 1 ]; then
    names=$(cut -d'|' -f1 "$2" | tr '\n' ' ')
    settings=$(wc -l <"$2")
    if [ "$settings" -eq 1 ]; then settings="1 setting"; else settings="$settings settings"; fi
    if [ "$repeat" -eq 1 ]; then
      printf '%s  %s: %s\n' "$1" "$settings" "$names" >&2
    else
      printf '%s  %s, %d runs each, order alternating: %s\n' "$1" "$settings" "$repeat" "$names" >&2
    fi
  fi
}

# A phase whose every setting --only filtered out is not a failure: say so and carry on, since a filter that names GEMM
# settings is a legitimate way to ask for one phase. Without --only, no rows means the harness printed nothing.
skip_phase() {
  if [ -z "$only" ]; then die "the $1 phase produced no rows: $2"; fi
  printf '%s  no setting matched --only %s, skipping\n' "$1" "$only" >&2
}

# The settings. Format: <name>|<VAR=VAL ...>, name printable and usable in --only.
gemm_settings() {
  cat <<'EOF'
shipped|
plain|MI_SM70_INT8_BAND=1
band=auto|MI_SM70_INT8_BAND=auto
prefetch=1|MI_SM70_INT8_L2_PREFETCH=1
prefetch=1+plain|MI_SM70_INT8_BAND=1 MI_SM70_INT8_L2_PREFETCH=1
band=2|MI_SM70_INT8_BAND=2
band=4|MI_SM70_INT8_BAND=4
band=8|MI_SM70_INT8_BAND=8
band=16|MI_SM70_INT8_BAND=16
tile=large|MI_SM70_INT8_TILE=large
tile=small|MI_SM70_INT8_TILE=small
rounding=exact|MI_QUANT_EPILOGUE_ROUNDING=exact
tile=small+band=4|MI_SM70_INT8_TILE=small MI_SM70_INT8_BAND=4
tile=small+band=8|MI_SM70_INT8_TILE=small MI_SM70_INT8_BAND=8
warps=16|MI_SM70_INT8_WARPS=16
warps=16+band=8|MI_SM70_INT8_WARPS=16 MI_SM70_INT8_BAND=8
EOF
}

attn_settings() {
  cat <<'EOF'
shipped|
rows=64|MI_SM70_ATTN_TE_ROWS=64
prefetch=0|MI_SM70_ATTN_L2_PREFETCH=0
rows=64+prefetch=0|MI_SM70_ATTN_TE_ROWS=64 MI_SM70_ATTN_L2_PREFETCH=0
EOF
}

dit_settings() {
  cat <<'EOF'
shipped|
prefetch=0|MI_SM70_ATTN_L2_PREFETCH=0
rows=64|MI_SM70_ATTN_DIT_ROWS=64
rows=64x3|MI_SM70_ATTN_DIT_ROWS=64x3
rows=96|MI_SM70_ATTN_DIT_ROWS=96
rows=128|MI_SM70_ATTN_DIT_ROWS=128
pipe=1|MI_SM70_ATTN_DIT_PIPE=1
pipe=0|MI_SM70_ATTN_DIT_PIPE=0
pipe=160|MI_SM70_ATTN_DIT_PIPE=160
splitd=1|MI_SM70_ATTN_DIT_SPLITD=1
rows=96x16|MI_SM70_ATTN_DIT_ROWS=96x16
rows=64+prefetch=0|MI_SM70_ATTN_DIT_ROWS=64 MI_SM70_ATTN_L2_PREFETCH=0
EOF
}

# One log -> "<setting>\t<column>\t<ms>" rows: the DiT sites and the harness's projected step.
gemm_rows() {
  awk -v name="$1" '
    /^\[quant perf\] (qkv|o|up_gate|down) M / { site = $3 }
    /^\[quant perf\] +int8 auto / {
      for (i = 1; i <= NF; i++) if ($i == "ms") { printf "%s\t%s\t%s\n", name, site, $(i - 1); break }
      for (i = 1; i <= NF; i++) if ($i == "MHz") { printf "%s\tclock\t%s\n", name, $(i - 1); break }
    }
    /^\[quant perf\] per block:/ {
      for (i = 1; i <= NF; i++) if ($i == "projected" && $(i + 1) == "step") printf "%s\tstep\t%s\n", name, $(i + 2)
    }' "$2"
}

# One log -> the DiT's attention shapes in ms.
dit_rows() {
  awk -v name="$1" '
    /^  dit +L_/ {
      for (i = 1; i <= NF; i++) if ($i == "ms") { printf "%s\t%s\t%s\n", name, $2, $(i - 1); break }
    }' "$2"
}

# One log -> the text encoder's attention shapes in ms.
attn_rows() {
  awk -v name="$1" '
    /^  te +L_/ {
      for (i = 1; i <= NF; i++) if ($i == "ms") { printf "%s\t%s\t%s\n", name, $2, $(i - 1); break }
    }' "$2"
}

# <raw rows> <title> [step]: the comparison table, best run per cell, ratio against the first setting.
report() {
  awk -F'\t' -v title="$2" -v with_step="${3:-}" -v hint="$4" '
    {
      k = $1 SUBSEP $2
      if (!(k in ms) || $3 + 0 < ms[k]) ms[k] = $3 + 0
      if (!($1 in seen)) { seen[$1] = 1; ord[++n] = $1 }
      if ($2 == "clock") {
        if (!($1 in lo) || $3 + 0 < lo[$1]) lo[$1] = $3 + 0
        if (!($1 in hi) || $3 + 0 > hi[$1]) hi[$1] = $3 + 0
      } else if ($2 != "step" && !($2 in is_col)) { is_col[$2] = 1; col[++nc] = $2 }
    }
    END {
      printf "%s\n", title
      w = 9
      for (i = 1; i <= nc; i++) if (length(col[i]) + 1 > w) w = length(col[i]) + 1
      printf "%-22s", "setting"
      for (i = 1; i <= nc; i++) printf "%" w "s", col[i]
      printf "%" (w + 1) "s %12s", "total", "vs shipped"
      if (with_step != "") printf "%10s", "step ms"
      printf "\n"
      base = 0
      distinct = 0
      for (r = 1; r <= n; r++) {
        t = 0
        for (i = 1; i <= nc; i++) t += ms[ord[r], col[i]]
        if (r == 1) base = t
        key = sprintf("%.3f", t)
        if (!(key in total_seen)) { total_seen[key] = 1; distinct++ }
        printf "%-22s", ord[r]
        for (i = 1; i <= nc; i++) printf "%" w ".3f", ms[ord[r], col[i]]
        printf "%" (w + 1) ".3f", t
        if (base > 0 && t > 0) printf "%11.3fx", base / t
        else printf "%12s", "-"
        if (with_step != "") {
          if ((ord[r], "step") in ms) printf "%10.0f", ms[ord[r], "step"]
          else printf "%10s", "-"
        }
        printf "\n"
      }
      # The SM clock the setting ran at. The milliseconds move with it, and a PCIe V100 sits close enough to its power
      # cap that a banded order, which trades HBM traffic for tensor-core work, can be the one that gets throttled: a
      # 20% jump between two runs of one setting is usually this and not the kernel.
      if (n > 0 && length(lo) > 0) {
        printf "\nclock, MHz:"
        for (r = 1; r <= n; r++) printf "  %s %.0f-%.0f", ord[r], lo[ord[r]], hi[ord[r]]
        printf "\n"
      }
      # Every setting the same is what a build without the sm_70 family, or a device that is not 7.x, looks like: the
      # knobs are read but select nothing. Say so instead of leaving the reader to wonder.
      if (n > 1 && distinct == 1) printf "\nnote: all %d settings gave the same numbers: %s\n", n, hint
    }' "$1"
}

check_only

# ---- gemm ----
if [ "$tests" = gemm ] || [ "$tests" = both ]; then
  : >"$tmp/gemm.raw"
  gemm_settings >"$tmp/gemm.settings"
  select_settings "$tmp/gemm.settings" >"$tmp/gemm.sel"
  if [ ! -s "$tmp/gemm.sel" ]; then
    skip_phase gemm "is it a MOSSINFER_SM70 build, and did MI_RUN_PERF=1 reach it?"
  else
    announce_phase gemm "$tmp/gemm.sel"
    r=1
    n_run=0
    while [ "$r" -le "$repeat" ]; do
      round_order "$tmp/gemm.sel" "$r" >"$tmp/gemm.order"
      while IFS='|' read -r name envs; do
        [ -n "$name" ] || continue
        n_run=$((n_run + 1))
        log=$tmp/gemm.$n_run.log
        start=$(date +%s)
        if [ "$skip_check" -eq 0 ]; then
          # shellcheck disable=SC2086
          check gemm "$name" "$log" $envs
        fi
        # shellcheck disable=SC2086
        run "$log" GpuQuantKernels.Throughput $envs
        before=$(wc -c <"$tmp/gemm.raw")
        gemm_rows "$name" "$log" >>"$tmp/gemm.raw"
        [ "$(wc -c <"$tmp/gemm.raw")" -gt "$before" ] ||
          die "$bin printed no [quant perf] rows for $name: is it a MOSSINFER_SM70 build (MI_RUN_PERF=1 set here)?"
        [ "$quiet" -eq 1 ] || printf 'gemm  %s  %d/%d  %ss\n' "$name" "$r" "$repeat" "$(( $(date +%s) - start ))" >&2
      done <"$tmp/gemm.order"
      if [ "$r" -lt "$repeat" ]; then
        [ "$quiet" -eq 1 ] || printf 'gemm  cooldown %ds\n' "$cooldown" >&2
        sleep "$cooldown"
      fi
      r=$((r + 1))
    done
    printf '\n'
    report "$tmp/gemm.raw" "INT8 ConvRot GEMM, M 8484 (ms per site, lower is better)" step \
      "this build or device has no sm_70 INT8 kernels, so configure -DMOSSINFER_SM70=ON and run on 7.x."
    printf '%s\n' "step ms projects these GEMM times into a ${bf16_step:-1380} ms bf16 step (MI_QUANT_BF16_STEP_MS): a" \
                  "model, so compare it across rows, not with a measured step."
    printf '\n%s\n' "The same run also prints the bf16 columns and the rotate sites; for those, run the harness directly:"
    printf '  %s\n' "MI_RUN_PERF=1 MI_QUANT_PERF_WINDOW_MS=$window $bin --gtest_filter=GpuQuantKernels.Throughput"
  fi
fi

# ---- attn ----
if [ "$tests" = attn ] || [ "$tests" = both ]; then
  : >"$tmp/attn.raw"
  attn_settings >"$tmp/attn.settings"
  select_settings "$tmp/attn.settings" >"$tmp/attn.sel"
  if [ ! -s "$tmp/attn.sel" ]; then
    skip_phase attn "does it carry tests/unit/test_attention.cu?"
  else
    announce_phase attn "$tmp/attn.sel"
    r=1
    n_run=0
    while [ "$r" -le "$repeat" ]; do
      round_order "$tmp/attn.sel" "$r" >"$tmp/attn.order"
      while IFS='|' read -r name envs; do
        [ -n "$name" ] || continue
        n_run=$((n_run + 1))
        log=$tmp/attn.$n_run.log
        start=$(date +%s)
        if [ "$skip_check" -eq 0 ]; then
          # shellcheck disable=SC2086
          check attn "$name" "$log" $envs
        fi
        # shellcheck disable=SC2086
        run "$log" GpuAttentionPerf.TeShapes $envs
        before=$(wc -c <"$tmp/attn.raw")
        attn_rows "$name" "$log" >>"$tmp/attn.raw"
        [ "$(wc -c <"$tmp/attn.raw")" -gt "$before" ] ||
          die "$bin printed no te L_ rows for $name: does it carry tests/unit/test_attention.cu?"
        [ "$quiet" -eq 1 ] || printf 'attn  %s  %d/%d  %ss\n' "$name" "$r" "$repeat" "$(( $(date +%s) - start ))" >&2
      done <"$tmp/attn.order"
      if [ "$r" -lt "$repeat" ]; then
        [ "$quiet" -eq 1 ] || printf 'attn  cooldown %ds\n' "$cooldown" >&2
        sleep "$cooldown"
      fi
      r=$((r + 1))
    done
    printf '\n'
    report "$tmp/attn.raw" "Text encoder attention, causal head_dim 256 (ms per prompt shape, lower is better)" "" \
      "the attention knobs select nothing here: -DMOSSINFER_SM70=ON and a 7.0/7.2 device are both needed."
  fi
fi

# ---- dit ----
if [ "$tests" = dit ] || [ "$tests" = both ]; then
  : >"$tmp/dit.raw"
  dit_settings >"$tmp/dit.settings"
  select_settings "$tmp/dit.settings" >"$tmp/dit.sel"
  if [ ! -s "$tmp/dit.sel" ]; then
    skip_phase dit "does it carry tests/unit/test_attention.cu?"
  else
    announce_phase dit "$tmp/dit.sel"
    r=1
    n_run=0
    while [ "$r" -le "$repeat" ]; do
      round_order "$tmp/dit.sel" "$r" >"$tmp/dit.order"
      while IFS='|' read -r name envs; do
        [ -n "$name" ] || continue
        n_run=$((n_run + 1))
        log=$tmp/dit.$n_run.log
        start=$(date +%s)
        if [ "$skip_check" -eq 0 ]; then
          # shellcheck disable=SC2086
          check dit "$name" "$log" $envs
        fi
        # shellcheck disable=SC2086
        run "$log" GpuAttentionPerf.DitShapes $envs
        before=$(wc -c <"$tmp/dit.raw")
        dit_rows "$name" "$log" >>"$tmp/dit.raw"
        [ "$(wc -c <"$tmp/dit.raw")" -gt "$before" ] ||
          die "$bin printed no dit L_ rows for $name: does it carry tests/unit/test_attention.cu?"
        [ "$quiet" -eq 1 ] || printf 'dit  %s  %d/%d  %ss\n' "$name" "$r" "$repeat" "$(( $(date +%s) - start ))" >&2
      done <"$tmp/dit.order"
      if [ "$r" -lt "$repeat" ]; then
        [ "$quiet" -eq 1 ] || printf 'dit  cooldown %ds\n' "$cooldown" >&2
        sleep "$cooldown"
      fi
      r=$((r + 1))
    done
    printf '\n'
    report "$tmp/dit.raw" "DiT attention, non-causal head_dim 128, 24 heads (ms per sequence set, lower is better)" "" \
      "the attention knobs select nothing here: -DMOSSINFER_SM70=ON and a 7.0/7.2 device are both needed."
  fi
fi
