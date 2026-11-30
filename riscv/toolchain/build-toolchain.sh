#!/usr/bin/env bash
# Linux/WSL-hosted bare-metal GCC plus newlib and C++ runtimes, all medany.
# Host prerequisites: build-essential binutils-riscv64-unknown-elf texinfo
#                    libgmp-dev libmpfr-dev libmpc-dev zlib1g-dev curl xz-utils
set -euo pipefail
PROJ="$(cd "$(dirname "$0")/../.." && pwd)"
ROOT="$PROJ/build/toolchain"
PREFIX="$ROOT/install"
# Optional mounted Linux workspace; keep it beneath the repository.
WORK="${TOOLCHAIN_WORK_ROOT:-$ROOT}"
case "$(realpath -m "$WORK")" in "$PROJ"/*) ;; *) echo "Toolchain work must stay inside $PROJ" >&2; exit 1;; esac
mkdir -p "$ROOT/downloads" "$WORK/src" "$WORK/obj-linux" "$WORK/tmp" "$PREFIX/bin" "$PREFIX/riscv64-unknown-elf/bin"
export TMPDIR="$WORK/tmp"
exec > >(tee -a "$ROOT/build-linux.log") 2>&1
for tool in gcc g++ make makeinfo curl tar riscv64-unknown-elf-as; do command -v "$tool" >/dev/null; done
fetch() {
    if [ ! -f "$ROOT/downloads/$2" ]; then
        curl -fL --retry 3 "$1/$2" -o "$ROOT/downloads/$2.part"
        mv "$ROOT/downloads/$2.part" "$ROOT/downloads/$2"
    fi
}
fetch https://ftp.gnu.org/gnu/gcc/gcc-16.1.0 gcc-16.1.0.tar.xz
fetch https://sourceware.org/pub/newlib newlib-4.6.0.20260123.tar.gz
sha256sum "$ROOT/downloads/"*.tar.* > "$ROOT/downloads/SHA256SUMS.local"
# Configure requires testsuite Makefile templates even when tests are not run.
# Stamp only complete extraction so an interrupted unpack is safe to resume.
if [ ! -f "$WORK/src/gcc-16.1.0/.extracted-full" ]; then
    tar -xf "$ROOT/downloads/gcc-16.1.0.tar.xz" -C "$WORK/src"
    touch "$WORK/src/gcc-16.1.0/.extracted-full"
fi
if [ ! -f "$WORK/src/newlib-4.6.0.20260123/.extracted-full" ]; then
    tar -xf "$ROOT/downloads/newlib-4.6.0.20260123.tar.gz" -C "$WORK/src"
    touch "$WORK/src/newlib-4.6.0.20260123/.extracted-full"
fi
for part in newlib libgloss; do
    if [ ! -d "$WORK/src/gcc-16.1.0/$part" ]; then cp -a "$WORK/src/newlib-4.6.0.20260123/$part" "$WORK/src/gcc-16.1.0/"; fi
done
for tool in addr2line ar as c++filt elfedit gprof ld ld.bfd nm objcopy objdump ranlib readelf size strings strip; do
    binutil="$(readlink -f "$(command -v "riscv64-unknown-elf-$tool")")"
    for destination in "$PREFIX/bin/riscv64-unknown-elf-$tool" "$PREFIX/riscv64-unknown-elf/bin/$tool"; do
        # Resolve an existing local symlink before relinking on later runs.
        [ "$binutil" = "$destination" ] || ln -sf "$binutil" "$destination"
    done
done
export PATH="$PREFIX/bin:$PATH"
cd "$WORK/obj-linux"
if [ ! -f Makefile ]; then
    ../src/gcc-16.1.0/configure --prefix="$PREFIX" \
        --target=riscv64-unknown-elf --with-arch=rv64gc --with-abi=lp64d --with-cmodel=medany \
        --with-newlib --disable-multilib --disable-bootstrap --enable-languages=c,c++ \
        --disable-nls --disable-shared --disable-threads --disable-libssp --disable-libquadmath \
        --disable-libgomp --disable-libatomic --disable-libstdcxx-pch
fi
echo "[toolchain] Building GCC and medany runtimes in $WORK"
make -j"${JOBS:-12}"
make install
"$PREFIX/bin/riscv64-unknown-elf-gcc" -Q --help=target | grep mcmodel
echo "[toolchain] Linux build complete: $PREFIX"
