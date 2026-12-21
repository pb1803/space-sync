# Space Sync: non-destructive first-laptop preflight.
# Run from repository root:
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Check-Windows.ps1
# Pass -ColmapPath "C:\Tools\COLMAP\COLMAP.bat" if COLMAP is not on PATH.
param([string]$ColmapPath = "")

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
$Api = Join-Path $Root "apps\api"
$Web = Join-Path $Root "apps\web"
$VenvPython = Join-Path $Api ".venv\Scripts\python.exe"

function Show-Status([string]$label, [bool]$ok, [string]$detail) {
    $status = if ($ok) { "OK" } else { "MISSING" }
    Write-Host ("[{0}] {1} - {2}" -f $status, $label, $detail)
}

Write-Host "=== Space Sync / Windows first-test check ==="
Write-Host "Project: $Root"
Write-Host ""

$git = Get-Command git -ErrorAction SilentlyContinue
Show-Status "Git" ($null -ne $git) $(if($git){(git --version)}else{"Install Git for Windows"})

$node = Get-Command node -ErrorAction SilentlyContinue
Show-Status "Node.js" ($null -ne $node) $(if($node){(node --version)}else{"Install Node.js 22 or later"})

$npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
Show-Status "npm" ($null -ne $npm) $(if($npm){(npm.cmd --version)}else{"npm.cmd missing"})

$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) {
    $pythonVersion = (& py -3.12 --version 2>&1 | Out-String).Trim()
    $pythonOk = $LASTEXITCODE -eq 0
} else {
    $pythonVersion = "Python launcher 'py' not available"
    $pythonOk = $false
}
Show-Status "Python 3.12" $pythonOk $pythonVersion

$nvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidia) {
    $gpu = (& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | Out-String).Trim()
    Show-Status "NVIDIA GPU / VRAM" ($LASTEXITCODE -eq 0) $gpu
} else {
    Show-Status "NVIDIA GPU / VRAM" $false "nvidia-smi missing; verify NVIDIA driver"
}

$colmap = $ColmapPath
if (-not $colmap) { $colmap = $env:SPACE_SYNC_COLMAP_BIN }
if (-not $colmap) {
    $candidate = Get-Command COLMAP.bat -ErrorAction SilentlyContinue
    if (-not $candidate) { $candidate = Get-Command colmap -ErrorAction SilentlyContinue }
    if ($candidate) { $colmap = $candidate.Source }
}
if ($colmap -and (Test-Path $colmap -PathType Leaf)) {
    $colmapHelp = (& $colmap help 2>&1 | Out-String)
    Show-Status "COLMAP CLI" ($LASTEXITCODE -eq 0) $colmap
    if ($LASTEXITCODE -eq 0) {
        $hasPatch = $colmapHelp -match "patch_match_stereo"
        Show-Status "COLMAP dense command" $hasPatch $(if($hasPatch){"patch_match_stereo listed"}else{"No patch_match_stereo in CLI help"})
    }
} else {
    Show-Status "COLMAP CLI" $false "Download the Windows CUDA ZIP from github.com/colmap/colmap/releases"
    Write-Host 'Hint: set $env:SPACE_SYNC_COLMAP_BIN to the full path of COLMAP.bat in the API terminal.'
}

if (Test-Path $VenvPython -PathType Leaf) {
    # Avoid Python -c nested quotes, which Windows PowerShell may strip.
    $installedPackages = (& $VenvPython -m pip list --format=freeze 2>&1 | Out-String)
    $pipOk = $LASTEXITCODE -eq 0
    $required = @("fastapi", "opencv-python", "open3d", "trimesh", "pytest")
    $report = @()
    $allInstalled = $pipOk
    foreach ($package in $required) {
        $found = $pipOk -and ($installedPackages -match "(?im)^$([regex]::Escape($package))==")
        if (-not $found) { $allInstalled = $false }
        $report += ("{0}={1}" -f $package, $found)
    }
    Show-Status "Python dependencies" $allInstalled ($report -join ", ")
} else {
    Show-Status "Python virtual environment" $false "Install apps/api/requirements-dense.txt into .venv"
}

$nodeModules = Test-Path (Join-Path $Web "node_modules") -PathType Container
Show-Status "Frontend dependencies" $nodeModules $(if($nodeModules){"node_modules present"}else{"Run npm install in apps/web"})

Write-Host ""
Write-Host "This checks dependency presence only. CUDA, native COLMAP reconstruction, and real room accuracy remain unverified."
Write-Host "See docs/first-laptop-test.md for the photo-to-3D test."
