$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

if (-not $env:MIOPEN_FIND_MODE) { $env:MIOPEN_FIND_MODE = "FAST" }
if (-not $env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL) { $env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1" }
if (-not $env:TORCH_BLAS_PREFER_HIPBLASLT) { $env:TORCH_BLAS_PREFER_HIPBLASLT = "1" }
if (-not $env:PYTORCH_ALLOC_CONF) { $env:PYTORCH_ALLOC_CONF = "garbage_collection_threshold:0.75,max_split_size_mb:128" }
if (-not $env:HF_HUB_OFFLINE) { $env:HF_HUB_OFFLINE = "1" }
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:HF_HUB_DISABLE_PROGRESS_BARS = "1"
$env:DO_NOT_TRACK = "1"
$env:TQDM_DISABLE = "1"
$env:DIFFUSERS_VERBOSITY = "error"
$env:TRANSFORMERS_VERBOSITY = "error"
$env:QT_LOGGING_RULES = "*.debug=false;*.info=false;*.warning=false"
$env:PYTHONDONTWRITEBYTECODE = "1"

$entry = "magic_mirror.py"
$forwardArgs = @()
foreach ($arg in $args) {
    if ($arg -eq "--classic") {
        Write-Warning "--classic (viewer.py) is deprecated and has been unified into magic_mirror.py. Launching magic_mirror.py..."
    } else {
        $forwardArgs += $arg
    }
}

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    & $venvPython -c "import torch, PySide6" 2>$null
    if ($LASTEXITCODE -eq 0) {
        & $venvPython $entry @forwardArgs
        exit $LASTEXITCODE
    }
    Write-Error ".venv exists but is missing PyTorch/PySide6. Run .\setup-windows-rocm.ps1 to install AMD ROCm 7.2.1 dependencies."
    exit 1
}

Write-Error "No .venv found. Run .\setup-windows-rocm.ps1 first to create the Python 3.12 Windows ROCm environment."
exit 1
