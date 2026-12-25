#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-FAST}"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"
export TORCH_BLAS_PREFER_HIPBLASLT="${TORCH_BLAS_PREFER_HIPBLASLT:-1}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-garbage_collection_threshold:0.75,max_split_size_mb:128}"
export HF_HUB_OFFLINE=1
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
while [[ $# -gt 0 ]]; do
    arg="$1"
    case "$arg" in
        --classic)
            echo "Warning: --classic (viewer.py) is deprecated and has been unified into magic_mirror.py. Launching magic_mirror.py..." >&2
            shift
            ;;
        --cpu)
            export MAGIC_MIRROR_DEVICE="cpu"
            ARGS+=("--cpu")
            shift
            ;;
        --device)
            if [[ $# -lt 2 ]]; then
                echo "Error: --device requires a value (auto|cpu|cuda|mps)." >&2
                exit 2
            fi
            export MAGIC_MIRROR_DEVICE="$2"
            ARGS+=("--device" "$2")
            shift 2
            ;;
        --device=*)
            dev_val="${arg#--device=}"
            export MAGIC_MIRROR_DEVICE="$dev_val"
            ARGS+=("$arg")
            shift
            ;;
        *)
            ARGS+=("$arg")
            shift
            ;;
    esac
done

if [[ -x ".venv/bin/python" ]]; then
    exec .venv/bin/python "$ENTRY" "${ARGS[@]}"
fi
exec uv run python "$ENTRY" "${ARGS[@]}"
