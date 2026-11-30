#!/usr/bin/env bash
#
# run-win.sh — Windows / MSYS2 (UCRT64) launcher for the bare-metal dhewm3 payload.
#
# The Linux launcher (run.sh) relies on taskset, /proc, unix monitor sockets and a
# qemu-11.0.1/build tree that doesn't exist on Windows. This one boots the same
# QEMU `virt` + OpenSBI + rva23s64 configuration with the MSYS2 UCRT64 (pacman)
# qemu-system-riscv64.exe — verified to accept the full rva23s64 CPU string and
# hand OpenSBI off to S-mode at 0x80200000 (QEMU 11.1.1 / OpenSBI v1.8.1).
#
#   riscv/tools/run/run-win.sh [payload.elf]
#
# Env:
#   QEMU=<path to qemu-system-riscv64.exe>  default: the MSYS2 UCRT64 package
#                                           (/ucrt64/bin), or a locally built qemu
#                                           at riscv/third_party/qemu/build-win if present
#   DISK=<raw image>   asset disk (the engine WRITES to it: use a scratch copy of doom.img)
#   LOG=<file>         serial console log (default: riscv/build/run-win.log)
#   SMP=4 MEM=4G TIMEOUT=1800 ISA=rv64gcbv RVV_VLEN=256
#   DTB_DUMP=<file>    export this configuration's device tree and exit before boot
#   VIDEO=gpu          add a virtio-gpu scanout (screendump via the monitor)
#   MONITOR_PORT=4455  HMP monitor on tcp:127.0.0.1:<port> (send "screendump C:/x.ppm")
#   GDB_PORT=4469      optional localhost debugger for profiling command mailbox
#   HOST_AFFINITY=performance:N|performance|all|0xMASK  choose host CPUs (default: performance:4)
#   HOST_PRIORITY=below-normal|normal|above-normal  Windows scheduling priority
#   PYTHON=python      native Windows Python for CPU topology and launch
#
# Run from an MSYS2 UCRT64 shell (the qemu exe needs the ucrt64 DLLs on PATH).
set -euo pipefail

PROJ="$(cd "$(dirname "$0")/../../.." && pwd)"
SMP="${SMP:-4}"; MEM="${MEM:-4G}"; TIMEOUT="${TIMEOUT:-1800}"; ISA="${ISA:-rv64gcbv}"; RVV_VLEN="${RVV_VLEN:-256}"
if [ -n "${1:-}" ]; then
    ELF="$1"
else
    case "$ISA" in
        rv64gcbv) ELF="$PROJ/build-rv-gcbv${RVV_VLEN}/dhewm3" ;;
        rv64gcvb) ELF="$PROJ/build-rv-gcvb${RVV_VLEN}/dhewm3" ;;
        rv64gcv)  ELF="$PROJ/build-rv-gcv${RVV_VLEN}/dhewm3" ;;
        rva23noh) ELF="$PROJ/build-rv-rva23noh${RVV_VLEN}/dhewm3" ;;
        *)        ELF="$PROJ/build-rv/dhewm3" ;;
    esac
fi
[ -f "$ELF" ] || { echo "error: payload '$ELF' not found" >&2; exit 1; }

BUILT="$PROJ/riscv/third_party/qemu/build-win/qemu-system-riscv64.exe"
PACMAN_QEMU="/ucrt64/bin/qemu-system-riscv64.exe"
if [ -z "${QEMU:-}" ]; then
    # Anchor to the MSYS2 pacman package by default; only use a local build if present.
    if [ -x "$PACMAN_QEMU" ]; then QEMU="$PACMAN_QEMU"; else QEMU="$BUILT"; fi
fi
BIOS_L=()
# The pacman qemu bundles its firmware (-bios default finds OpenSBI); a locally
# built, uninstalled qemu needs -L pointing at its pc-bios tree. Set QEMU_L to the
# pc-bios dir of any from-source build (e.g. the RVV-TCG-patched qemu-build tree).
if [ -n "${QEMU_L:-}" ]; then BIOS_L=(-L "$QEMU_L")
elif [ "$QEMU" = "$BUILT" ]; then BIOS_L=(-L "$(cygpath -m "$PROJ/riscv/third_party/qemu/pc-bios")"); fi

LOG="${LOG:-$PROJ/riscv/build/run-win.log}"
mkdir -p "$(dirname "$LOG")"
DISK="${DISK:-}"; VIDEO="${VIDEO:-}"; MONITOR_PORT="${MONITOR_PORT:-}"
# DISPLAY_BACKEND=gtk|sdl opens a REAL on-screen window (the engine flushes the
# softgles2 framebuffer to a virtio-gpu scanout, auto-enabled below). Leave empty
# for the headless default (-display none; capture via MONITOR_PORT screendump).
DISPLAY_BACKEND="${DISPLAY_BACKEND:-}"
# ISA=rv64gcbv (default): RV64GC + B (Zba/Zbb/Zbs) + RVV 1.0 at RVV_VLEN, matching build-rv-gcbv<VLEN>/.
# ISA=rv64gcv: plain RVV 1.0 hart with bitmanip/crypto/half-float switched off.
QEMU_CPU_RV64GCV="rv64,v=true,vlen=${RVV_VLEN},elen=64,vext_spec=v1.0,zba=false,zbb=false,zbc=false,zbs=false,zfa=false,zicond=false,zfh=false,zfhmin=false,zvfh=false,zvfhmin=false,zkr=false,zbkb=false,zbkc=false,zbkx=false,zknd=false,zkne=false,zknh=false,zksed=false,zksh=false,zkt=false,zcb=false,zcmop=false,zimop=false,zawrs=false,zacas=false"
QEMU_CPU_RV64GCVB="rv64,v=true,vlen=${RVV_VLEN},elen=64,vext_spec=v1.0,zba=true,zbb=true,zbc=false,zbs=true,zfa=false,zicond=false,zfh=false,zfhmin=false,zvfh=false,zvfhmin=false,zkr=false,zbkb=false,zbkc=false,zbkx=false,zknd=false,zkne=false,zknh=false,zksed=false,zksh=false,zkt=false,zcb=false,zcmop=false,zimop=false,zawrs=false,zacas=false"
case "$ISA" in
    rv64gcv)  CPU="${CPU:-$QEMU_CPU_RV64GCV}" ;;
    rv64gcvb|rv64gcbv) CPU="${CPU:-$QEMU_CPU_RV64GCVB}" ;;
    # rva23noh: QEMU rva23s64 with H (and so Sha) off, no optional extras;
    # matches an ISA=rva23noh build (build-rv-rva23noh<VLEN>/).
    rva23noh) CPU="${CPU:-rva23s64,h=false,vlen=${RVV_VLEN}}" ;;
esac
CPU="${CPU:-rva23s64,vlen=${RVV_VLEN},v=true,vext_spec=v1.0,elen=64,zbc=true,zbkb=true,zbkc=true,zbkx=true,zfh=true,zvfh=true,zvfbfmin=true,zvfbfwma=true,zvbc=true,zvkng=true,zvksg=true}"

# native exe: hand it Windows-style paths and stop MSYS2 rewriting the args
w() { cygpath -m "$1"; }
export MSYS2_ARG_CONV_EXCL='*'

# A visible window needs a scanout to draw into; imply the virtio-gpu device.
if [ -n "$DISPLAY_BACKEND" ]; then
    DISP=( -display "$DISPLAY_BACKEND" )
    [ "$VIDEO" = gpu ] || VIDEO=gpu
else
    DISP=( -display none )
fi

MACHINE="virt,acpi=off"
if [ -n "${DTB_DUMP:-}" ]; then
    mkdir -p "$(dirname "$DTB_DUMP")"
    MACHINE+=",dumpdtb=$(w "$DTB_DUMP")"
fi

ARGS=(
    "${BIOS_L[@]}"
    "${DISP[@]}" -serial "file:$(w "$LOG")"
    -machine "$MACHINE"
    -accel "tcg,thread=multi,tb-size=${TCG_TB_SIZE:-256}"
    -cpu "$CPU" -smp "$SMP" -m "$MEM"
    -bios default -kernel "$(w "$ELF")"
    -global virtio-mmio.force-legacy=false
    -netdev user,id=net0 -device virtio-net-device,netdev=net0
    -device virtio-rng-pci
    -device virtio-keyboard-device -device virtio-tablet-device
)
if [ -n "$MONITOR_PORT" ]; then
    ARGS+=( -monitor "tcp:127.0.0.1:$MONITOR_PORT,server,nowait" )
else
    ARGS+=( -monitor none )
fi
[ -n "${GDB_PORT:-}" ] && ARGS+=( -gdb "tcp:127.0.0.1:$GDB_PORT" )
[ -n "$DISK" ]       && ARGS+=( -drive "file=$(w "$DISK"),format=raw,id=hd0,if=none" -device virtio-blk-device,drive=hd0 )
[ "$VIDEO" = gpu ]   && ARGS+=( -device virtio-gpu-device )

echo "+ $QEMU  -cpu $CPU  -smp $SMP  -m $MEM  ${DISK:+-disk $DISK}  ${DISPLAY_BACKEND:+-display $DISPLAY_BACKEND}  -> $LOG"
exec "${PYTHON:-python}" "$(w "$PROJ/riscv/tools/run/win_affinity.py")" \
    --affinity "${HOST_AFFINITY:-performance:4}" --priority "${HOST_PRIORITY:-normal}" \
    --timeout "$TIMEOUT" -- \
    "$(w "$QEMU")" "${ARGS[@]}"
