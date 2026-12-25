#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"
export TORCH_BLAS_PREFER_HIPBLASLT="${TORCH_BLAS_PREFER_HIPBLASLT:-1}"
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
if [[ "${1:-}" == "--classic" ]]; then
    shift
    ENTRY="viewer.py"
fi

if [[ -x "./.venv/bin/python" ]]; then
    exec ./.venv/bin/python "$ENTRY" "$@"
fi
if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    exec "${VIRTUAL_ENV}/bin/python" "$ENTRY" "$@"
fi
exec uv run python "$ENTRY" "$@"
