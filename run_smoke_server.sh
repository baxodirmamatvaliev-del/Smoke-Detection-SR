#!/usr/bin/env bash
# Loyiha virtual muhiti yoki tanlangan Python bilan TCP serverni ishga tushiradi.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"

if ! command -v "$python_bin" >/dev/null 2>&1; then
  echo "Python unavailable. Create .venv or set PYTHON_BIN to your environment's Python." >&2
  exit 1
fi

export PYTHONDONTWRITEBYTECODE=1
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
cd "$project_dir"
exec "$python_bin" -u -m servers.smoke_server "$@"
