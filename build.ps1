# Builds dist\Skianalys\Skianalys.exe: a folder build (fast startup, few antivirus false
# alarms) with the pose models included, so tracking works offline from the first run.
# Pass -Zip to also create dist\Skianalys-<version>.zip for sharing.
param([switch]$Zip)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$build = Join-Path $root "build"
$dist = Join-Path $root "dist"

# 1. Models (downloaded once if missing) and the icon.
$models = & $python (Join-Path $root "packaging\prepare.py") $build
if ($LASTEXITCODE -ne 0) { throw "Preparing models and icon failed" }
$env:SKIANALYS_MODELS = ($models | Select-Object -Last 1)

# 2. The app.
& $python -m PyInstaller --noconfirm --clean --distpath $dist --workpath $build `
    (Join-Path $root "packaging\skianalys.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

# 3. Check that the built app can load and run the pose models.
$report = Join-Path $build "selftest.txt"
Remove-Item $report -ErrorAction SilentlyContinue
$exe = Join-Path $dist "Skianalys\Skianalys.exe"
$test = Start-Process $exe -ArgumentList "--self-test", "`"$report`"" -WindowStyle Hidden -PassThru -Wait
$result = Get-Content $report -ErrorAction SilentlyContinue
if ($test.ExitCode -ne 0 -or -not "$result".StartsWith("ok")) { throw "Self-test failed: $result" }
Write-Host "Self-test: $result"

$size = (Get-ChildItem (Join-Path $dist "Skianalys") -Recurse | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("Built {0} ({1:N0} MB)" -f $exe, $size)

# 4. Optional zip for sharing.
if ($Zip) {
    $version = & $python -c "import sys; sys.path.insert(0, r'$root\src'); import skianalys; print(skianalys.__version__)"
    $archive = Join-Path $dist "Skianalys-$version.zip"
    Remove-Item $archive -ErrorAction SilentlyContinue
    Compress-Archive -Path (Join-Path $dist "Skianalys") -DestinationPath $archive
    Write-Host ("Zipped {0} ({1:N0} MB)" -f $archive, ((Get-Item $archive).Length / 1MB))
}
