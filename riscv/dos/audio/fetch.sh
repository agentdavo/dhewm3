#!/usr/bin/env bash
# Vendor miniaudio (single header) — gitignored, fetched on demand like gl4es.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENDOR="$HERE/../../third_party/miniaudio"
mkdir -p "$VENDOR"
cd "$VENDOR"
curl -fsSL https://raw.githubusercontent.com/mackron/miniaudio/refs/heads/master/miniaudio.h -o miniaudio.h
echo "fetched miniaudio.h ($(wc -l < miniaudio.h) lines)"
