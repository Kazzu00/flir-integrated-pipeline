param(
    [Parameter(Mandatory)][string]$CleaningRepo,
    [Parameter(Mandatory)][string]$PanopticRepo,
    [Parameter(Mandatory)][string]$Videos,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/mount-example.ps1"
$workspace = Split-Path $PSScriptRoot -Parent
$settings = Join-Path $workspace 'study.local.toml'
$outputRoot = New-Item -ItemType Directory -Path (Join-Path $Output ([guid]::NewGuid().ToString('N')))
$native = Join-Path $env:FLIR_OE5_ARCHIVE '.venv/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONPATH = Join-Path $workspace 'src'
$receipt = & uv run --project $workspace --locked python -m flir_integrated.cli run --config $settings --output $outputRoot
if ($LASTEXITCODE) { throw 'Semantic replay failed' }
$run = ($receipt | Select-Object -Last 1 | ConvertFrom-Json).directory
& $native "$PSScriptRoot/source_lineage.py" $CleaningRepo $Videos $env:FLIR_HANDOFF "$outputRoot/lineage.json"
if ($LASTEXITCODE) { throw 'Source verification failed' }
foreach ($arm in 'A','B') {
    & $native "$PSScriptRoot/decoder_check.py" $settings "$outputRoot/fusion-$arm" $arm --fusion-repository $PanopticRepo *> "$outputRoot/fusion-$arm.log"
    if ($LASTEXITCODE) { throw "Native fusion failed for $arm" }
}
& $native "$PSScriptRoot/join_results.py" $run "$outputRoot/lineage.json" "$outputRoot/fusion-A" "$outputRoot/fusion-B" "$outputRoot/integrated_manifest.json"
if ($LASTEXITCODE) { throw 'Integrated manifest verification failed' }
Write-Output $outputRoot.FullName
