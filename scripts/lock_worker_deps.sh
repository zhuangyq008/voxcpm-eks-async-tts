#!/usr/bin/env bash
# Resolve and hash-pin worker dependencies for linux/x86_64 + CPython 3.12.
set -euo pipefail
cd "$(dirname "$0")/../worker"
uv pip compile requirements.in \
  --python-version 3.12 \
  --python-platform x86_64-manylinux_2_28 \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match \
  --generate-hashes \
  --no-header \
  --emit-index-url \
  -o requirements.lock
echo "locked $(grep -c '==' requirements.lock) packages"
