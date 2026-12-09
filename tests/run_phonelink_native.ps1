$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$framework = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319'
$wpf = Join-Path $framework 'WPF'
$refs = 'WindowsBase','UIAutomationTypes','UIAutomationClient','PresentationCore','PresentationFramework' |
    ForEach-Object { "/reference:$wpf/$_.dll" }
$out = Join-Path $root '.bench/PhoneLinkMuteTests.exe'
[void][IO.Directory]::CreateDirectory((Split-Path $out -Parent))
& "$framework/csc.exe" /nologo /codepage:65001 /target:exe /platform:x64 /main:PhoneLinkMuteTests "/out:$out" $refs /reference:System.Xaml.dll (Join-Path $root 'tools/PhoneLinkMute.cs') (Join-Path $PSScriptRoot 'PhoneLinkMuteTests.cs')
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $out
exit $LASTEXITCODE
