param([switch]$HelperOnly)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$compiler = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
$runtime = Join-Path $root 'runtime'
[void][IO.Directory]::CreateDirectory($runtime)
$wpf = Join-Path (Split-Path $compiler -Parent) 'WPF'
& $compiler /nologo /codepage:65001 /target:exe /platform:x64 "/reference:$wpf/UIAutomationClient.dll" "/reference:$wpf/UIAutomationTypes.dll" "/reference:$wpf/WindowsBase.dll" "/out:$runtime/PhoneLinkMute.exe" (Join-Path $PSScriptRoot 'PhoneLinkMute.cs')
if ($LASTEXITCODE) { exit $LASTEXITCODE }
if ($HelperOnly) { return }
& $compiler /nologo /codepage:65001 /target:winexe /reference:System.Windows.Forms.dll "/out:$root/TranslatePhone.exe" (Join-Path $PSScriptRoot 'Launcher.cs')
if ($LASTEXITCODE) { exit $LASTEXITCODE }
