#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"
export TORCH_BLAS_PREFER_HIPBLASLT="${TORCH_BLAS_PREFER_HIPBLASLT:-1}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-garbage_collection_threshold:0.75,max_split_size_mb:128}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export DO_NOT_TRACK=1
export TQDM_DISABLE=1
export DIFFUSERS_VERBOSITY=error
export TRANSFORMERS_VERBOSITY=error
export QT_LOGGING_RULES="*.debug=false;*.info=false;*.warning=false"
export PYTHONDONTWRITEBYTECODE=1

ENTRY="magic_mirror.py"
ARGS=()
for arg in "$@"; do
    if [[ "$arg" == "--classic" ]]; then
        echo "Warning: --classic (viewer.py) is deprecated and has been unified into magic_mirror.py. Launching magic_mirror.py..." >&2
    else
        ARGS+=("$arg")
    fi
done

if [[ -x "/home/rawmeat/.venv/bin/python" ]]; then
    exec /home/rawmeat/.venv/bin/python "$ENTRY" "${ARGS[@]}"
fi
exec uv run python "$ENTRY" "${ARGS[@]}"
