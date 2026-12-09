# Recreate this installation on a Windows x64 PC with Python 3.13.
param([switch]$AllModels)
$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot -Parent
$python = Join-Path $project '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    py -3.13 -m venv (Join-Path $project '.venv')
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& $python -m pip install -r (Join-Path $project 'requirements.txt')
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$modelArguments = @()
if ($AllModels) { $modelArguments = @('--model', 'all') }
& $python (Join-Path $PSScriptRoot 'prepare_models.py') @modelArguments
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& (Join-Path $PSScriptRoot 'build_launcher.ps1')
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Write-Host 'TranslatePhone.exe is ready in the project directory.'
Write-Host 'Generating optional demo audio using the installed German Windows voice...'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'make_samples.ps1')
if ($LASTEXITCODE) { Write-Warning 'Demo audio could not be generated. Live and audio-file modes are available.' }
exit 0
