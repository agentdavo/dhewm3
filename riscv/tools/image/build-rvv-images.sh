#!/usr/bin/env bash
# Build and package canonical fixed-VLEN dOS images, one width at a time.
# Usage: bash riscv/tools/image/build-rvv-images.sh [128|256|512|1024 ...]
# ASSETS selects the raw DOSFS disk. IMAGE_DIR selects the image output root.
set -euo pipefail
cd "$(dirname "$0")/../../.."
root="$PWD"
assets="${ASSETS:-$root/riscv/build/image/doom.img}"
images="${IMAGE_DIR:-$root/riscv/build/boot-image-build/images}"
python="${PYTHON:-python}"
if (( $# == 0 )); then set -- 128 256 512 1024; fi
for width in "$@"; do
    case "$width" in
        128|256|512|1024) ;;
        *) echo "Unsupported image VLEN: $width" >&2; exit 2 ;;
    esac
done
test -f "$assets"

for width in "$@"; do
    profile="rv64gcbv-vlen$width"
    build="$root/build-rv-gcbv$width"
    out="$images/$profile/doomos-$profile.img"
    mkdir -p "$(dirname "$out")"
    # A rebuilt image uses the supplied asset disk's save journal. Refuse to
    # replace a booted image whose contents have diverged from its manifest.
    "$python" -c '
import hashlib
import json
from pathlib import Path
import sys

image = Path(sys.argv[1])
if image.exists():
    manifest = image.with_suffix(".json")
    with image.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8"))["image_sha256"] != digest:
        sys.exit(f"Existing image differs from its manifest. Supply a separate IMAGE_DIR: {image}")
' "$out"
    if command -v cygpath >/dev/null 2>&1; then build="$(cygpath -am "$build")"; fi
    log="$images/$profile/build.log"
    BUILD="$build" ISA=rv64gcbv RVV_VLEN="$width" RV_MARCH="rv64gcbv_zvl${width}b" \
        BM_VECTOR=1 NSPROF=0 PARETO=0 RENDER_PROF=0 SIMD_BENCH=0 SIMDTEST=0 \
        BENCH=0 TILE_AB=0 FB_WIDTH=768 FB_HEIGHT=432 \
        bash riscv/tools/build/build.sh > "$log" 2>&1 || { tail -n 50 "$log"; exit 1; }
    if grep -in 'warning:' "$log"; then exit 1; fi
    "$python" riscv/tools/image/mksdcard.py --elf "$build/dhewm3" --assets "$assets" \
        --out "$out" --isa rv64gcbv --vlen "$width"
done
