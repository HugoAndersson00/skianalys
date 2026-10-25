# Builds dist\Skianalys\Skianalys.exe (a folder build: fast startup, few antivirus false alarms).
# Pass -OneFile for a single self-contained .exe instead (slower to start, unpacks to temp).
param([switch]$OneFile)

$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$mode = if ($OneFile) { "--onefile" } else { "--onedir" }

& $python -m PyInstaller `
    --noconfirm --clean --windowed $mode `
    --name Skianalys `
    --paths (Join-Path $PSScriptRoot "src") `
    --distpath (Join-Path $PSScriptRoot "dist") `
    --workpath (Join-Path $PSScriptRoot "build") `
    --specpath (Join-Path $PSScriptRoot "build") `
    (Join-Path $PSScriptRoot "packaging\launcher.py")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$exe = if ($OneFile) { "dist\Skianalys.exe" } else { "dist\Skianalys\Skianalys.exe" }
Write-Host "Built $exe"
