#!/usr/bin/env bash
#
# build.sh — configure + build the bare-metal dhewm3 engine on Linux/WSL or Windows (MSYS2 UCRT64).
#
# Needs a riscv64-unknown-elf GCC whose newlib/libgcc/libstdc++ were built with
# -mcmodel=medany. MSYS2's packaged toolchain (pacman) is medlow and CANNOT link
# this engine (image lives at 0x80200000, past medlow's ±2 GiB reach; every
# prebuilt archive — libc/libm/libgcc/libsupc++/libstdc++ — is medlow, so a
# "just rebuild newlib" shortcut does not work: C++ exceptions + RTTI pull the
# medlow libsupc++/libstdc++/libgcc too). A medany GCC 16.1.0 + newlib
# 4.6.0.20260123 can be built under build/toolchain/install using
# riscv/toolchain/build-toolchain.sh (Linux/WSL) or build-toolchain-win.sh
# (MSYS2). Both build the compiler and all runtime libraries with medany.
#
#   riscv/tools/build/build.sh                 # default: ISA=rv64gcbv RVV_VLEN=256 -> build-rv-gcbv256/dhewm3
#   RENDER_PROF=1 riscv/tools/build/build.sh   # opt in to per-stage timing/shader dumps
#   ISA=rv64gcv RVV_VLEN=128 riscv/tools/build/build.sh   # plain rv64gcv -> build-rv-gcv128/
#   ISA=rv64gcvb RVV_VLEN=128 riscv/tools/build/build.sh  # rv64gcv + B (Zba/Zbb/Zbs) -> build-rv-gcvb128/
#   ISA=rv64gcbv RVV_VLEN=256 riscv/tools/build/build.sh  # canonical rv64gcbv -> build-rv-gcbv256/
#   ISA=rv64gcbv RVV_VLEN=128 riscv/tools/build/build.sh  # canonical rv64gcbv VLEN=128 -> build-rv-gcbv128/
#   ISA=rv64gcbv RVV_VLEN=512 riscv/tools/build/build.sh  # canonical rv64gcbv VLEN=512 -> build-rv-gcbv512/
#   ISA=rv64gcbv RVV_VLEN=1024 riscv/tools/build/build.sh # canonical rv64gcbv VLEN=1024 -> build-rv-gcbv1024/
#   ISA=rva23noh RVV_VLEN=128 riscv/tools/build/build.sh  # RVA23S64 minus H, no extras -> build-rv-rva23noh128/
#   ISA=rva23s64 RVV_VLEN=1024 riscv/tools/build/build.sh # RVA23S64 + optional extras -> build-rv/
#   NSPROF=1 [NSPROF_INTERVAL=60] riscv/tools/build/build.sh  # [nsprof] ns zone timers
#                     (compare runs: riscv/tools/analyze/nsprof_stats.py *.log)
#   BENCH=1 NSPROF=1 TILE_AB=1 BUILD=... riscv/tools/build/build.sh  # in-process tile A/B
#   RV_TUNE=generic-ooo BUILD=... riscv/tools/build/build.sh  # compare GCC tuning models
#   RV_ALIGN=unaligned  # require target support for scalar and vector misaligned accesses
#   RV_MAX_LMUL=m4      # cap GCC's auto-vectorized register grouping
#
#   ENGINE_LD=<path>  retarget the RAM window (default riscv/dos/engine/engine.ld,
#                     1920 MiB, sized for QEMU virt -m 4G). engine-raven.ld is
#                     the 1020 MiB variant for a 1 GiB part. Use a SEPARATE
#                     BUILD dir: the script is a cache variable, so reusing a
#                     tree silently keeps whichever link it was configured with.
#   BUILD=C:/projects/dhewm3/build-rv TOOLCHAIN_BIN=C:/projects/dhewm3/build/toolchain/install/bin riscv/tools/build/build.sh
#
# Same CMake option set as the Linux build-rv tree (demorun.sh defaults).
set -euo pipefail
PROJ="$(cd "$(dirname "$0")/../../.." && pwd)"
native_path() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else printf '%s\n' "$1"; fi; }
TOOLCHAIN_BIN="${TOOLCHAIN_BIN:-$PROJ/build/toolchain/install/bin}"
if [ ! -x "$TOOLCHAIN_BIN/riscv64-unknown-elf-gcc" ] && [ ! -x "$TOOLCHAIN_BIN/riscv64-unknown-elf-gcc.exe" ]; then
    RV_CC="$(command -v riscv64-unknown-elf-gcc || true)"
    [ -n "$RV_CC" ] || { echo "error: install a medany RISC-V compiler in $TOOLCHAIN_BIN or set TOOLCHAIN_BIN" >&2; exit 1; }
    TOOLCHAIN_BIN="$(dirname "$RV_CC")"
fi
# BM_VECTOR=0 selects the scalar rv64imafdc (== rv64gc) target: no V, no Zb*/
# Zk*/Zfh, softgles2 on its non-RVV reference paths. Separate default build
# dir so it never shares a CMake cache with the shipping vector tree.
BM_VECTOR="${BM_VECTOR:-1}"
if [ "$BM_VECTOR" = "0" ]; then
    BM_TOOLCHAIN="$PROJ/riscv/toolchain/baremetal-rv64imafdc.cmake"
    BM_DEFAULT_BUILD="$PROJ/build-rv-scalar"
    export RV_MARCH="${RV_MARCH:-rv64imafdc}"
else
    BM_TOOLCHAIN="$PROJ/riscv/toolchain/baremetal-rva23s64.cmake"
    BM_DEFAULT_BUILD="$PROJ/build-rv"
    ISA="${ISA:-rv64gcbv}"
    RVV_VLEN="${RVV_VLEN:-256}"
    # ISA=rv64gcbv (default): canonical rv64gcbv_zvl<VLEN>b (RV64GC + B + V).
    # ISA=rv64gcv: plain RVV 1.0 base (no B/RVA23 extras). ISA=rv64gcvb: rv64gcv + Zba/Zbb/Zbs.
    # Each ISA/VLEN gets its own build dir and gl4es -march so caches never mix.
    case "$ISA" in
        rv64gcv)
            BM_DEFAULT_BUILD="$PROJ/build-rv-gcv${RVV_VLEN}"
            export RV_MARCH="${RV_MARCH:-rv64gcv_zvl${RVV_VLEN}b}"
            ;;
        rv64gcvb)
            BM_DEFAULT_BUILD="$PROJ/build-rv-gcvb${RVV_VLEN}"
            export RV_MARCH="${RV_MARCH:-rv64gcv_zba_zbb_zbs_zvl${RVV_VLEN}b}"
            ;;
        rv64gcbv)
            BM_DEFAULT_BUILD="$PROJ/build-rv-gcbv${RVV_VLEN}"
            export RV_MARCH="${RV_MARCH:-rv64gcbv_zvl${RVV_VLEN}b}"
            ;;
        rva23noh)
            # Mandatory RVA23S64 minus H/Sha/Sh*, nothing optional (rva23u64 + the
            # S-mode set spelled out). Boot with ISA=rva23noh run-win.sh.
            BM_DEFAULT_BUILD="$PROJ/build-rv-rva23noh${RVV_VLEN}"
            export RV_MARCH="${RV_MARCH:-rva23u64_zifencei_ssccptr_sscofpmf_sscounterenw_ssnpm_ssstateen_sstc_sstvala_sstvecd_ssu64xl_svade_svbare_svinval_svnapot_svpbmt_zvl${RVV_VLEN}b}"
            ;;
        rva23s64)
            BM_DEFAULT_BUILD="$PROJ/build-rv"
            export RV_MARCH="${RV_MARCH:-rva23s64_zbc_zbkb_zbkc_zbkx_zfh_zvfh_zvfbfwma_zvbc_zvkng_zvksg_zvl${RVV_VLEN}b}"
            ;;
    esac
fi
BUILD="${BUILD:-$(native_path "$BM_DEFAULT_BUILD")}"
rv_flags=()
if [[ -n "${RV_TUNE:-}" ]]; then
    rv_flags+=("-mtune=$RV_TUNE")
    # Keep access requirements explicit when changing a cost model.
    RV_ALIGN="${RV_ALIGN:-strict}"
fi
case "${RV_ALIGN:-}" in
    '') ;;
    strict)
        rv_flags+=(-mstrict-align)
        if [[ "$BM_VECTOR" == 1 ]]; then rv_flags+=(-mvector-strict-align); fi
        ;;
    unaligned)
        rv_flags+=(-mno-strict-align)
        if [[ "$BM_VECTOR" == 1 ]]; then rv_flags+=(-mno-vector-strict-align); fi
        ;;
    *) echo 'RV_ALIGN must be strict or unaligned' >&2; exit 2 ;;
esac
if [[ -n "${RV_MAX_LMUL:-}" ]]; then rv_flags+=("-mrvv-max-lmul=$RV_MAX_LMUL"); fi
export PATH="$TOOLCHAIN_BIN:$PATH"
"$TOOLCHAIN_BIN/riscv64-unknown-elf-gcc" -Q --help=target | grep 'mcmodel=.*medany' >/dev/null \
    || { echo "error: $TOOLCHAIN_BIN gcc does not default to medany" >&2; exit 1; }

cmake -S "$(native_path "$PROJ/neo")" -B "$BUILD" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$(native_path "$BM_TOOLCHAIN")" \
  -DRISCV_TOOLCHAIN_PREFIX="$(native_path "$TOOLCHAIN_BIN")/riscv64-unknown-elf-" \
  -DBAREMETAL=ON -DHARDLINK_GAME=ON -DBASE=ON -DD3XP=OFF -DDEDICATED=OFF \
  -DSDL2=OFF -DSDL3=ON -DIMGUI=OFF -DONATIVE=OFF \
  -DBAREMETAL_DEFER_PRECACHE="${DEFER_PRECACHE:-1}" \
  -DBAREMETAL_QUIET_ASSET_LOADS="${QUIET_ASSET_LOADS:-1}" \
  -DBAREMETAL_IO_STATS="${IO_STATS:-1}" \
  -DBAREMETAL_SIMD_BENCH="${SIMD_BENCH:-0}" \
  -DBAREMETAL_RENDER_PROF="${RENDER_PROF:-0}" \
  -DBAREMETAL_NSPROF="${NSPROF:-0}" -DBAREMETAL_NSPROF_INTERVAL="${NSPROF_INTERVAL:-60}" \
  -DBAREMETAL_TILE_AB="${TILE_AB:-0}" \
  -DBAREMETAL_RASTER_PARETO="$([ "${PARETO:-0}" = 1 ] && echo ON || echo OFF)" \
  -DBAREMETAL_BENCH="${BENCH:-0}" \
  -DBAREMETAL_SIMDTEST="${SIMDTEST:-0}" \
  -DBAREMETAL_MACHINE_SPEC="${MACHINE_SPEC:-0}" \
  -DBM_RVV_VLEN="${RVV_VLEN:-256}" -DBM_VECTOR="$BM_VECTOR" -DBM_ISA="${ISA:-rv64gcbv}" \
  -DBAREMETAL_RV_CODEGEN_FLAGS="${rv_flags[*]}" \
  -DBM_SDL3_LIB="${SDL3_LIB:-$(native_path "$PROJ/riscv/third_party/sdl3/libSDL3-riscv.a")}" \
  ${FB_WIDTH:+-DBAREMETAL_FB_WIDTH=$FB_WIDTH} ${FB_HEIGHT:+-DBAREMETAL_FB_HEIGHT=$FB_HEIGHT} \
  ${SSAA:+-DBAREMETAL_SSAA=$SSAA} \
  ${ENGINE_LD:+-DBAREMETAL_ENGINE_LD=$ENGINE_LD}
cmake --build "$BUILD" --target dhewm3 -j"${JOBS:-12}"
riscv64-unknown-elf-size "$BUILD/dhewm3"
echo "built: $BUILD/dhewm3   (boot with: DISK=<scratch.img> riscv/tools/run/run-win.sh $BUILD/dhewm3)"
