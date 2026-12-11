#!/usr/bin/env bash
# Mavjud mahalliy inference muhitida TCP tutun serverini ishga tushiradi.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="/usr/local/bin/python3"
runtime="/private/tmp/smoke-comparison-runtime"
support="$project_dir/output/model_c_finetune/runtime-support"
pillow="/Library/Frameworks/Python.framework/Versions/3.14/lib/python3.14/site-packages"

if [[ ! -d "$runtime/torch" || ! -d "$runtime/cv2" || ! -d "$runtime/ultralytics" || ! -d "$support" ]]; then
  echo "Existing inference runtime is unavailable. Check its local paths." >&2
  exit 1
fi

export PYTHONPYCACHEPREFIX="$project_dir/output/model_c_finetune/pycache"
export PYTHONPATH="$runtime:$pillow:$support:$project_dir"
export PYTHONDONTWRITEBYTECODE=1
export YOLO_OFFLINE=true
export YOLO_AUTOINSTALL=false
cd "$project_dir"
exec "$python_bin" -S -u -m servers.smoke_server --host 127.0.0.1 --port 51002 "$@"
