$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot -Parent
$sampleDir = [IO.Directory]::CreateDirectory((Join-Path $project 'samples')).FullName
$parts = [IO.Directory]::CreateDirectory((Join-Path $sampleDir 'parts')).FullName
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $de = $voice.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'de-DE' } | Select-Object -First 1
    if (-not $de) { throw 'A German Windows speech voice is required to generate these test fixtures.' }
    $voice.SelectVoice($de.VoiceInfo.Name)
    $lines = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'demo_de.txt') -Encoding UTF8
    for ($i = 0; $i -lt $lines.Length; $i++) {
        $file = Join-Path $parts ('{0:d2}.wav' -f ($i + 1))
        $voice.SetOutputToWaveFile($file)
        $voice.Speak($lines[$i])
        $voice.SetOutputToNull()
    }
} finally {
    $voice.Dispose()
}
& (Join-Path $project '.venv/Scripts/python.exe') (Join-Path $PSScriptRoot 'combine_samples.py')
exit $LASTEXITCODE
