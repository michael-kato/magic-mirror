$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Set-Location -Path $PSScriptRoot

$rocmBaseUrl = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"
$venvDir = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

function Resolve-Python312 {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        return "uv"
    }
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "C:\Python312\python.exe"
    )
    foreach ($cand in $candidates) {
        if (Test-Path $cand) {
            return $cand
        }
    }
    return $null
}

$localBinDir = Join-Path $PSScriptRoot ".python\bin"
$localUv = Join-Path $localBinDir "uv.exe"

$pyRunner = Resolve-Python312
if (-not $pyRunner -and (Test-Path $localUv)) {
    $env:PATH = "$localBinDir;$env:PATH"
    $pyRunner = "uv"
}
if (-not $pyRunner) {
    Write-Host "Downloading standalone uv into $localBinDir to provision Python 3.12..."
    New-Item -ItemType Directory -Force -Path $localBinDir | Out-Null
    $uvZip = Join-Path $PSScriptRoot ".python\uv.zip"
    Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $uvZip -UseBasicParsing
    Expand-Archive -Path $uvZip -DestinationPath $localBinDir -Force
    Remove-Item -Path $uvZip -Force -ErrorAction SilentlyContinue
    $env:PATH = "$localBinDir;$env:PATH"
    $pyRunner = "uv"
}

$env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot ".python"
$env:UV_CACHE_DIR = Join-Path $env:TEMP "uv-cache"

if (-not (Test-Path $venvPython)) {
    if ($pyRunner -eq "uv") {
        Write-Host "Creating Python 3.12 virtual environment via uv..."
        & uv venv --python 3.12 --seed $venvDir
    } else {
        Write-Host "Creating Python 3.12 virtual environment via $pyRunner..."
        & $pyRunner -m venv $venvDir
    }
}

$useUvPip = ($pyRunner -eq "uv")
function Install-Pkgs {
    param([string[]]$Packages)
    if ($useUvPip) {
        & uv pip install --python $venvPython --no-cache @Packages
    } else {
        & $venvPython -m pip install --no-cache-dir @Packages
    }
}

Write-Host "Installing AMD ROCm 7.2.1 SDK wheels for Windows..."
Install-Pkgs @(
    "$rocmBaseUrl/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
    "$rocmBaseUrl/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
    "$rocmBaseUrl/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
    "$rocmBaseUrl/rocm-7.2.1.tar.gz"
)

Write-Host "Installing PyTorch 2.9.1 for ROCm 7.2.1 (Python 3.12)..."
Install-Pkgs @(
    "$rocmBaseUrl/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"
)

Write-Host "Installing Magic Mirror application dependencies from pyproject.toml..."
$pyprojectPath = Join-Path $PSScriptRoot "pyproject.toml"
$depExtractScript = @'
import re, sys, tomllib
with open(sys.argv[1], "rb") as f:
    deps = tomllib.load(f).get("project", {}).get("dependencies", [])
for dep in deps:
    if "sys_platform == 'linux'" in dep or 'sys_platform == "linux"' in dep:
        continue
    name = re.split(r"[\s\[<>=!~;@]", dep, maxsplit=1)[0].strip().lower()
    if name and name not in {"torch", "pytorch-triton-rocm"}:
        print(dep)
'@
$appDeps = @(& $venvPython -c $depExtractScript $pyprojectPath | Where-Object { $_ -and $_.Trim() -ne "" })
if ($LASTEXITCODE -ne 0 -or $appDeps.Count -eq 0) {
    throw "Failed to parse application dependencies from $pyprojectPath"
}
Install-Pkgs $appDeps

Write-Host "Verifying PyTorch ROCm installation..."
& $venvPython -c "import torch, PySide6, requests; print('PyTorch:', torch.__version__, 'HIP:', torch.version.hip, 'GPU available:', torch.cuda.is_available()); print('PySide6:', PySide6.__version__, 'requests:', requests.__version__)"
Write-Host "Done! Launch with .\app.bat or .\magic-mirror.ps1"
