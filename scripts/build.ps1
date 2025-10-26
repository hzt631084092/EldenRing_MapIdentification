param(
    [switch]$RecreateVenv,
    [switch]$OneFile
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -LiteralPath $MyInvocation.MyCommand.Path
$root = Split-Path -LiteralPath $here
Set-Location -LiteralPath $root

# 1) Prepare venv
if ($RecreateVenv -and (Test-Path (Join-Path $root '.venv'))) {
    Remove-Item -Recurse -Force (Join-Path $root '.venv')
}
if (-not (Test-Path (Join-Path $root '.venv'))) {
    python -m venv (Join-Path $root '.venv')
}
$venvActivate = Join-Path $root '.venv\Scripts\Activate.ps1'

. $venvActivate
$pyExe = Join-Path $root '.venv\Scripts\python.exe'

# 2) Install deps
& $pyExe -m pip install --upgrade pip
& $pyExe -m pip install -r (Join-Path $root 'requirements.txt')
& $pyExe -m pip install cython pyinstaller

# 3) Cython compile (critical modules)
& $pyExe (Join-Path $root 'scripts\cython_build.py')

# 4) Move/rename original sources (optional minimal obfuscation)
#    Keep .py as import shims or delete them; here we keep them to preserve editable fallback.
#    If you want to hide sources, you can rename to .py.txt or strip contents. Commented by default.
# Get-ChildItem -Path (Join-Path $root 'core') -Include example.py,nightking.py,ranker.py -Recurse | ForEach-Object {
#     Rename-Item $_.FullName ($_.FullName + '.src') -Force
# }

# 5) PyInstaller pack
$datas = @(
    'assets;assets',
    'data;data',
    'dataset;dataset',
    'config.yaml;.',
    'config.plan2.yaml;.'
)

$addDataArgs = $datas | ForEach-Object { '--add-data', $_ }
$hidden = @('--hidden-import','cv2','--hidden-import','PyQt6','--hidden-import','numpy')

$commonArgs = @('--noconfirm','--clean','--name','NightreignFilter') + $addDataArgs + $hidden
if ($OneFile) { $commonArgs += '--onefile' } else { $commonArgs += '--onedir' }

& $pyExe -m PyInstaller @commonArgs (Join-Path $root 'main.py')

Write-Host 'Build finished. Output in dist/.' -ForegroundColor Green
