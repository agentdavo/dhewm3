#!/usr/bin/env bash
# Build a patched qemu-system-riscv64 for dOS on Windows (MSYS2 UCRT64) or Linux.
#
#   riscv/tools/qemu/build-qemu-win.sh            # fetch, patch, configure, build
#   JOBS=8 riscv/tools/qemu/build-qemu-win.sh
#
# Source:  QEMU 11.1.1 from download.qemu.org (sha256 pinned below), extracted to
#          riscv/third_party/qemu (gitignored). Every riscv/tools/qemu/*.patch is
#          applied in name order, once (a .applied stamp records which).
# Output:  riscv/third_party/qemu/build-win/qemu-system-riscv64[.exe] -- the path
#          riscv/tools/run/run-win.sh prefers when QEMU= is unset and the MSYS2
#          package is absent; pass QEMU=<that exe> to force it. Firmware comes
#          from riscv/third_party/qemu/pc-bios (run-win.sh adds -L for it).
#
# Patches carried:
#   0001  RV_VLEN_MAX 1024 -> 2048, so -cpu ...,vlen=2048 works under TCG.
#   0002  build only: skip the qemu-bundle symlink tree when Windows denies
#         symlinks (Developer Mode off) instead of failing meson setup.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RV="$(cd "$HERE/../.." && pwd)"
VER=11.1.1
SHA=079ffbff8a7111bbc89022107cbabf3bbfd614d5fc9d7cc675991196aca12482
DL="$RV/third_party/qemu-dl"
SRC="$RV/third_party/qemu"
BUILD="$SRC/build-win"
if [ -d /ucrt64/bin ]; then export PATH="/ucrt64/bin:/usr/bin:$PATH"; fi

mkdir -p "$DL"
TARBALL="$DL/qemu-$VER.tar.xz"
if [ ! -f "$TARBALL" ]; then
    curl -fL --retry 3 "https://download.qemu.org/qemu-$VER.tar.xz" -o "$TARBALL.part"
    mv "$TARBALL.part" "$TARBALL"
fi
echo "$SHA  $TARBALL" | sha256sum -c -

if [ ! -f "$SRC/VERSION" ]; then
    mkdir -p "$SRC"
    # roms/ and tests/lcitool carry symlinks Windows tar cannot create; neither
    # is needed to build the emulator, so ignore those failures only.
    tar -xf "$TARBALL" -C "$SRC" --strip-components=1 || [ -f "$SRC/configure" ]
fi
[ "$(cat "$SRC/VERSION")" = "$VER" ] || { echo "error: $SRC is not QEMU $VER" >&2; exit 1; }

for p in "$HERE"/*.patch; do
    [ -e "$p" ] || continue
    stamp="$SRC/.applied-$(basename "$p")"
    if [ ! -f "$stamp" ]; then
        echo "[qemu] applying $(basename "$p")"
        (cd "$SRC" && patch -p1 --forward < "$p")
        touch "$stamp"
    fi
done

# (--disable-libcbor: meson's CMake-method lookup for it dies with "Could not
#  determine home directory" under a profile path like C:\Users\Name(X)Name.)
if [ ! -f "$BUILD/build.ninja" ]; then
    rm -rf "$BUILD"; mkdir -p "$BUILD"
    (cd "$BUILD" && ../configure --target-list=riscv64-softmmu \
        --disable-docs --disable-werror --disable-tools --disable-guest-agent \
        --disable-libcbor \
        --enable-sdl --enable-gtk)
fi
TARGET=qemu-system-riscv64
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) TARGET="$TARGET.exe" ;; esac
ninja -C "$BUILD" -j"${JOBS:-$(nproc)}" "$TARGET"
EXE="$BUILD/qemu-system-riscv64"; [ -f "$EXE.exe" ] && EXE="$EXE.exe"
"$EXE" --version | head -1
echo "[qemu] built $EXE"
