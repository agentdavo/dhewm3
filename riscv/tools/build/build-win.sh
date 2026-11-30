#!/usr/bin/env bash
# Compatibility name for the common MSYS2/Linux engine builder.
set -euo pipefail
exec bash "$(dirname "$0")/build.sh" "$@"
