# One-time local model setup for Windows (RTX 3050 / CPU).
# Run from the Space Sync repository root:
# powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Setup-Neural.ps1
#
# This installs optional dependencies only into apps/api/.venv. The official
# DA3 model repo is cloned next to the Space Sync repo (never bundled here).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$api = Join-Path $root "apps\api"
$python = Join-Path $api ".venv\Scripts\python.exe"
if (-not (Test-Path $python -PathType Leaf)) {
    throw "Create apps/api/.venv with Python 3.12 first. See README Quick start."
}
Write-Host "Space Sync local AI setup"
Write-Host "Using Python: $python"
Push-Location $api
try {
    & $python -m pip install -r requirements-inference.txt
    if ($LASTEXITCODE -ne 0) { throw "Installing local AI dependencies failed." }
    $da3Dir = Join-Path (Split-Path -Parent $root) "depth-anything-3"
    if (-not (Test-Path (Join-Path $da3Dir ".git"))) {
        & git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git $da3Dir
        if ($LASTEXITCODE -ne 0) { throw "Could not clone official Depth Anything 3 source." }
    }
    & $python -m pip install -e $da3Dir
    if ($LASTEXITCODE -ne 0) { throw "Installing official Depth Anything 3 package failed." }
    & $python -c "import torch; from depth_anything_3.api import DepthAnything3; print('DA3 imported'); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
    if ($LASTEXITCODE -ne 0) { throw "DA3 import check failed." }
} finally {
    Pop-Location
}
Write-Host "Setup complete. First model inference downloads pretrained weights."
Write-Host "If CUDA is False, install an appropriate NVIDIA-enabled PyTorch build from https://pytorch.org/get-started/locally/."
