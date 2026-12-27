#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
"${VLE_PYTHON:-python3}" "$here/solve.py" "$workspace/input.mp4" "$workspace/answer.json"
