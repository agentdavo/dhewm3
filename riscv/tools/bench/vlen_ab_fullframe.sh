#!/usr/bin/env bash
#
# Full-frame VLEN A/B — the measurement the microbench can't make.
#
# tcg_vlen_bench.sh measures ns/frag on the interaction kernel in isolation.
# Full frames show how lane occupancy, triangle replay, and work outside the
# shader affect the scaling across widths.
#
# So: same map, same resolution, same SMP/pinning, ONLY VLEN varies. Runs are
# strictly serial (they share a scratch disk and would contend for host cores).
#
# The runner reconfigures gl4es for each VLEN as well as rebuilding the engine.
#
# Usage:
#   riscv/tools/bench/vlen_ab_fullframe.sh
#   MACHINE_SPEC=3 FB=768x432 TIMEOUT=180 riscv/tools/bench/vlen_ab_fullframe.sh
#
set -uo pipefail

PROJ="$(cd "$(dirname "$0")/../../.." && pwd)"
VLENS="${VLENS:-128 256 512 1024}"
FB="${FB:-512x288}"
FB_W="${FB%x*}"
FB_H="${FB#*x}"
TIMEOUT="${TIMEOUT:-2700}"
SMP="${SMP:-4}"
PIN_HARTS="${PIN_HARTS:-1}"
OUTDIR="${OUTDIR:-$PROJ/riscv/build/bench}"
MACHINE_SPEC="${MACHINE_SPEC:-0}"
case "$MACHINE_SPEC" in
    0|1|2|3) ;;
    *) echo 'error: MACHINE_SPEC must be 0 (Low), 1 (Medium), 2 (High), or 3 (Ultra)' >&2; exit 1 ;;
esac
QUALITY_TAG="spec${MACHINE_SPEC}"
if [ "${NOBUILD:-0}" = 1 ]; then
    QUALITY_TAG="prebuilt"
fi
RUN_TAG="${FB}-${QUALITY_TAG}"
mkdir -p "$OUTDIR"

# FB must stay legal for EVERY VLEN under test: width % lanes == 0 and
# height % (lanes/4) == 0, where lanes = VLEN/16. Fail loudly rather than
# silently rendering a different pixel count per arm (which would void the A/B).
for vlen in $VLENS; do
    lanes=$(( vlen / 16 ))
    if [ $(( FB_W % lanes )) -ne 0 ] || [ $(( FB_H % (lanes / 4) )) -ne 0 ]; then
        echo "error: FB=${FB} not aligned for VLEN=$vlen (lanes=$lanes)" >&2
        exit 1
    fi
done

echo "[vlen-ab] arms='$VLENS' fb=$FB quality=$QUALITY_TAG timeout=${TIMEOUT}s smp=$SMP pin=$PIN_HARTS"
echo "[vlen-ab] serial by design; total wall clock up to $(( TIMEOUT * $(echo $VLENS | wc -w) / 60 )) min"

logs=()
for vlen in $VLENS; do
    log="$OUTDIR/vlen-ab-${vlen}-${RUN_TAG}.log"
    logs+=("$log")
    echo "[vlen-ab] ===== VLEN=$vlen -> $log ====="
    # Full rebuild of the softgles2 objects is implied by the VLEN change (it
    # moves -march zvl<N>b), so let CMake see the changed cache var and redo it.
    env RVV_VLEN="$vlen" FB_WIDTH="$FB_W" FB_HEIGHT="$FB_H" MACHINE_SPEC="$MACHINE_SPEC" \
        RENDER_PROF=1 PIN_HARTS="$PIN_HARTS" SMP="$SMP" \
        TIMEOUT="$TIMEOUT" LOG="$log" \
        "$PROJ/riscv/tools/run/demorun.sh" >"$OUTDIR/vlen-ab-${vlen}-${RUN_TAG}-driver.log" 2>&1
    echo "[vlen-ab] VLEN=$vlen exit=$? rprof_samples=$(grep -ac '\[rprof\]' "$log" 2>/dev/null || echo 0)"
done

echo "[vlen-ab] parsing ..."
python3 "$PROJ/riscv/tools/analyze/rprof_stats.py" "${logs[@]}" \
    | tee "$OUTDIR/vlen-ab-summary-${RUN_TAG}.txt"
echo "[vlen-ab] done -> $OUTDIR/vlen-ab-summary-${FB}.txt"
