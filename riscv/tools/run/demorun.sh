#!/usr/bin/env bash
#
# demorun.sh — build the bare-metal dhewm3 engine, boot demo_mars_city1 on QEMU,
# and capture the full instrumented serial log for timing/profiling. The demo map
# is baked into the engine cmdline (riscv/dos/engine/engine_kmain.c: +map ...).
#
# For a *visual* frame capture use a GPU-enabled riscv/tools/run/run.sh invocation, which
# scans the frame out to a virtio-gpu device and grabs it host-side with QEMU's
# monitor `screendump` (PPM -> PNG). This script is the timing/serial-log runner.
#
# Usage:   riscv/tools/run/demorun.sh
# Env:     TIMEOUT=300  DISK=<doom.img>  LOG=<path>  NOBUILD=1
#          DEFER_PRECACHE=1  (defer render-model/sound/GUI precache to speed map load)
#          IO_STATS=1        (print low-frequency virtio/dosfs/extension timing summaries)
#          QUIET_ASSET_LOADS=1 (suppress high-volume per-asset load logs)
#          SIMD_BENCH=1      (run small idSIMDProcessor microbench after engine init)
#          AIA=aplic|aplic-imsic (forward QEMU virt AIA mode to riscv/tools/run/run.sh)
#          TCG_PROFILE=1     (RVV_VLEN=256, FB=512x288, RENDER_PROF=1, PIN_HARTS=1)
#          RVV_VLEN=256|512|1024  FB_WIDTH=  FB_HEIGHT=  RENDER_PROF=0|1
#          MACHINE_SPEC=0|1|2|3  build quality preset (0=Low, 3=Ultra)
#          PIN_HARTS=1  TCG_TB_SIZE=256  SMP=N
#
set -uo pipefail

PROJ="$(cd "$(dirname "$0")/../../.." && pwd)"
ISA="${ISA:-rv64gcbv}"
RVV_VLEN="${RVV_VLEN:-256}"
case "$ISA" in
    rv64gcbv) DEFAULT_BUILD="$PROJ/build-rv-gcbv${RVV_VLEN}"; DEFAULT_MARCH="rv64gcbv_zvl${RVV_VLEN}b" ;;
    rv64gcvb) DEFAULT_BUILD="$PROJ/build-rv-gcvb${RVV_VLEN}"; DEFAULT_MARCH="rv64gcv_zba_zbb_zbs_zvl${RVV_VLEN}b" ;;
    rv64gcv)  DEFAULT_BUILD="$PROJ/build-rv-gcv${RVV_VLEN}";  DEFAULT_MARCH="rv64gcv_zvl${RVV_VLEN}b" ;;
    rva23noh) DEFAULT_BUILD="$PROJ/build-rv-rva23noh${RVV_VLEN}"; DEFAULT_MARCH="rva23u64_zifencei_ssccptr_sscofpmf_sscounterenw_ssnpm_ssstateen_sstc_sstvala_sstvecd_ssu64xl_svade_svbare_svinval_svnapot_svpbmt_zvl${RVV_VLEN}b" ;;
    *)        DEFAULT_BUILD="$PROJ/build-rv"; DEFAULT_MARCH="rva23s64_zbc_zbkb_zbkc_zbkx_zfh_zvfh_zvfbfwma_zvbc_zvkng_zvksg_zvl${RVV_VLEN}b" ;;
esac
BUILD_DIR="${BUILD_DIR:-$DEFAULT_BUILD}"
ELF="${ELF:-$BUILD_DIR/dhewm3}"
DISK="${DISK:-$PROJ/doom.img}"
LOG="${LOG:-$PROJ/riscv/build/demo_mars_city1_serial.log}"
mkdir -p "$(dirname "$LOG")"
TIMEOUT="${TIMEOUT:-300}"
DEFER_PRECACHE="${DEFER_PRECACHE:-1}"
IO_STATS="${IO_STATS:-1}"
QUIET_ASSET_LOADS="${QUIET_ASSET_LOADS:-1}"
SIMD_BENCH="${SIMD_BENCH:-0}"

# TCG_PROFILE=1: faster QEMU iteration defaults (smaller FB + render prof).
FB_WIDTH="${FB_WIDTH:-}"
FB_HEIGHT="${FB_HEIGHT:-}"
# RENDER_PROF: default 0, but TCG_PROFILE defaults it to 1 unless the caller
# already set RENDER_PROF in the environment (including explicit 0).
if [ "${TCG_PROFILE:-0}" = "1" ]; then
    FB_WIDTH="${FB_WIDTH:-512}"
    FB_HEIGHT="${FB_HEIGHT:-288}"
    if [ -z "${RENDER_PROF+set}" ]; then RENDER_PROF=1; fi
    PIN_HARTS="${PIN_HARTS:-1}"
    echo "[demorun] TCG_PROFILE=1 -> ISA=$ISA RVV_VLEN=$RVV_VLEN FB=${FB_WIDTH}x${FB_HEIGHT} RENDER_PROF=${RENDER_PROF:-1} PIN_HARTS=${PIN_HARTS:-0}"
fi
RENDER_PROF="${RENDER_PROF:-0}"

# 0. Reconfigure the gl4es dependency for every build so VLEN/ISA changes
# invalidate its objects as well as the engine objects. CMake keeps this incremental.
if [ "${NOBUILD:-0}" != "1" ] && [ "${SKIP_GL4ES:-0}" != "1" ]; then
    RVV_VLEN="$RVV_VLEN" RV_MARCH="${RV_MARCH:-$DEFAULT_MARCH}" GL4ES_BUILD_DIR="$BUILD_DIR/gl4es" \
        bash "$PROJ/riscv/gl4es-bridge/build-gl4es.sh" riscv \
        || { echo "[demorun] gl4es rebuild FAILED"; exit 1; }
fi

# 1. build the engine (incremental CMake) unless NOBUILD=1
if [ "${NOBUILD:-0}" != "1" ]; then
    CMAKE_ARGS=(
        -DCMAKE_TOOLCHAIN_FILE="$PROJ/riscv/toolchain/baremetal-rva23s64.cmake"
        -DBAREMETAL=ON -DHARDLINK_GAME=ON -DBASE=ON -DD3XP=OFF -DDEDICATED=OFF
        -DSDL2=OFF -DSDL3=ON -DIMGUI=OFF -DONATIVE=OFF
        -DBAREMETAL_DEFER_PRECACHE="$DEFER_PRECACHE"
        -DBAREMETAL_QUIET_ASSET_LOADS="$QUIET_ASSET_LOADS"
        -DBAREMETAL_IO_STATS="$IO_STATS"
        -DBAREMETAL_SIMD_BENCH="$SIMD_BENCH"
        -DBAREMETAL_RENDER_PROF="$RENDER_PROF"
        -DBM_ISA="$ISA"
        -DBM_RVV_VLEN="$RVV_VLEN"
    )
    [ -n "$FB_WIDTH" ] && CMAKE_ARGS+=( "-DBAREMETAL_FB_WIDTH=$FB_WIDTH" )
    [ -n "$FB_HEIGHT" ] && CMAKE_ARGS+=( "-DBAREMETAL_FB_HEIGHT=$FB_HEIGHT" )
    [ -n "${MACHINE_SPEC:-}" ] && CMAKE_ARGS+=( "-DBAREMETAL_MACHINE_SPEC=$MACHINE_SPEC" )
    echo "[demorun] configuring: isa=$ISA vlen=$RVV_VLEN defer_precache=$DEFER_PRECACHE quiet_assets=$QUIET_ASSET_LOADS io_stats=$IO_STATS simd_bench=$SIMD_BENCH render_prof=$RENDER_PROF fb=${FB_WIDTH:-cache}x${FB_HEIGHT:-cache} machine_spec=${MACHINE_SPEC:-cache}"
    cmake -S "$PROJ/neo" -B "$BUILD_DIR" "${CMAKE_ARGS[@]}" >/dev/null || { echo "[demorun] configure FAILED"; exit 1; }
    echo "[demorun] building engine ($BUILD_DIR/dhewm3) ..."
    cmake --build "$BUILD_DIR" --target dhewm3 || { echo "[demorun] build FAILED"; exit 1; }
else
    echo "[demorun] NOBUILD=1: using controls baked into $ELF"
fi
[ -f "$ELF" ]  || { echo "[demorun] engine ELF missing: $ELF"; exit 1; }
[ -f "$DISK" ] || { echo "[demorun] asset disk missing: $DISK"; exit 1; }

# 2. clone the asset disk to a private scratch image. The engine's savefs journal
#    WRITES to the disk, so QEMU takes an exclusive write lock — a shared image
#    can't be used by two runs at once. A per-pipeline copy decouples our run from
#    any concurrent run and never mutates the shared doom.img.
SCRATCH="${SCRATCH:-$BUILD_DIR/demo_mars_city1_disk.img}"
if [ ! -f "$SCRATCH" ] || [ "$DISK" -nt "$SCRATCH" ]; then
    echo "[demorun] cloning asset disk -> $SCRATCH"
    cp --reflink=auto -f "$DISK" "$SCRATCH" || { echo "[demorun] disk clone FAILED"; exit 1; }
fi

# Match the physical target independently of host CPU count.
# SMP=N remains available for explicit scaling experiments.
SMP="${SMP:-4}"

# 3. boot + capture serial. Headless -nographic (no GPU device); for a visual
#    frame use capture_screendump.sh (VIDEO=gpu + monitor screendump).
RUN_ENV=( "DISK=$SCRATCH" "TIMEOUT=$TIMEOUT" "SMP=$SMP" "ISA=$ISA" "RVV_VLEN=$RVV_VLEN" )
[ -n "${PIN_HARTS:-}" ] && RUN_ENV+=( "PIN_HARTS=$PIN_HARTS" )
[ -n "${TCG_TB_SIZE:-}" ] && RUN_ENV+=( "TCG_TB_SIZE=$TCG_TB_SIZE" )
# run.sh can expose a QEMU monitor, but demorun never forwarded it -- so the one
# tool that can diagnose a hung guest (`info registers -a` gives every hart's PC)
# was unreachable from exactly the long runs that hang. Set MONITOR_SOCKET=<path>.
[ -n "${MONITOR_SOCKET:-}" ] && RUN_ENV+=( "MONITOR_SOCKET=$MONITOR_SOCKET" )
if [ -n "${AIA:-}" ]; then
    RUN_ENV+=( "AIA=$AIA" )
fi
echo "[demorun] booting demo_mars_city1 (timeout=${TIMEOUT}s, disk=$SCRATCH) -> $LOG"
env "${RUN_ENV[@]}" "$PROJ/riscv/tools/run/run.sh" "$ELF" 2>&1 | tee "$LOG"

# 4. summarise reach
echo "[demorun] ---- run summary ----"
grep -aE '^\[(dos|frame|map|gl|demoflow|rprof)\]|dvgpu:|powering off|panic|trap|FATAL|hang' "$LOG" | tail -60
