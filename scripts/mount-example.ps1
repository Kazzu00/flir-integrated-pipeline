# Dot-source after entering the integration workspace. Override each variable for a different mount.
$workspace = Split-Path $PSScriptRoot -Parent
$bundle = Join-Path ([Environment]::GetFolderPath("MyDocuments")) "Tesis_FLIR/Entregas"
if (!$env:FLIR_OE5_ARCHIVE) { $env:FLIR_OE5_ARCHIVE = Join-Path $bundle "OE5_Inferencia_Real_20261116_v1" }
if (!$env:FLIR_HANDOFF) { $env:FLIR_HANDOFF = Join-Path $bundle "BHA_OE5_Ejecucion_Minima_20261115_v1/private_integration" }
if (!$env:FLIR_OE4) { $env:FLIR_OE4 = Join-Path (Split-Path $workspace -Parent) "05_RESULTADOS_Y_ANALISIS/Metricas/flir-resultados-oe4-20261122" }
