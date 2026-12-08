# Inicio rápido del pipeline FLIR

Abre PowerShell en la raíz de `flir-integrated-pipeline`. En el workspace original queda junto a `tesis-data` y `flir-leakage-pipeline`, dentro de `Desktop/Tesis Final`. `(Resolve-Path .).Path` muestra la ruta absoluta. El commit histórico `95026a3` contiene el ejecutor que tardó **105,55 s**. La repetición de ese ejecutor para esta guía tardó **117,21 s** y los ocho SHA-256 coincidieron. El tiempo depende de la máquina y de la caché de lectura.

## Código, configuración y puntos de entrada

```text
flir-integrated-pipeline/
├── pyproject.toml / uv.lock
├── configs/                 pines Git y plantillas TOML
├── src/flir_integrated/     CLI, contratos y orquestación
│   ├── console.py           entrada de usuario final
│   ├── cli.py               CLI histórica del replay semántico
│   ├── contracts.py         handoff y pertenencia histórica
│   ├── reproduction.py     reproducción científica con montajes reubicables
│   ├── panoptic_worker.py   extracción e inferencia en el entorno nativo
│   ├── deliveries.py       auditoría independiente de entregas ZIP
│   └── runtime.py          procesos, registros y manifiestos
├── scripts/                 adaptadores y ejecutor histórico
├── jobs/                    auditoría de entregas para Slurm
├── tests/                   fixtures sintéticas y contratos
├── docs/                    documentación
├── reports/                 informes y figuras privados del estudio local
└── artifacts/               ejecuciones locales y sus resultados
```

El paquete está en [src/flir_integrated](src/flir_integrated). La CLI consolidada invoca [console.py](src/flir_integrated/console.py). El ejecutor completo histórico de `95026a3` es [replay-study.ps1](scripts/replay-study.ps1). [components.toml](configs/components.toml) identifica los commits upstream. [Plantillas TOML](configs) y archivos locales `*.local.toml` contienen las rutas y hashes. El ejecutor histórico lee `study.local.toml` en la raíz y el `REAL_SMOKE_SPEC.json` del archivo OE5.

## Entornos

```powershell
uv sync --locked
. .\.venv\Scripts\Activate.ps1  # Opcional con uv run
uv run --locked python -m flir_integrated.console --help
uv run --locked python -m flir_integrated.console doctor
```

Para ejecutar módulos de visión, configura otro intérprete. En esta máquina se usó el de `Documents\Tesis_FLIR\Entregas\OE5_Inferencia_Real_20261116_v1\.venv\Scripts\python.exe`, Python 3.11.9, Torch 2.7.1 CPU, torchvision 0.22.1 CPU, OpenCV 4.11.0.86 y NumPy 2.4.6. Instala un entorno separado si el paquete nativo o la plataforma lo requieren. [Instalación](docs/installation.md)

## Comando histórico de 105,55 segundos

Este comando vuelve a lanzar el mismo script y la misma selección. La carpeta base de salida cambia para conservar la ejecución de referencia. El script imprime el nuevo UUID al terminar.

```powershell
. .\scripts\mount-example.ps1
$refs = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'Tesis_FLIR\00_Administracion\Ejecucion_Frontend_Fase2B_20261111_v1\respaldo_selectivo\.references'
$videos = (Resolve-Path '..\tesis-data\fac\Videos').Path
$out = Join-Path (Get-Location).Path 'artifacts\quickstart-replays'
$watch = [Diagnostics.Stopwatch]::StartNew()
& .\scripts\replay-study.ps1 -CleaningRepo (Join-Path $refs 'proyecto-FAC') -PanopticRepo (Join-Path $refs 'proyecto-segementacion-panoptica') -Videos $videos -Output $out
$watch.Stop()
$watch.Elapsed.TotalSeconds
```

La CLI actual permite reubicar los archivos. Con `configs/reproduction.local.toml` configurado según [reproducción](docs/reproduction.md), ejecuta:

```powershell
uv run --locked python -m flir_integrated.console reproduce --config configs/reproduction.local.toml --dry-run
uv run --locked python -m flir_integrated.console reproduce --config configs/reproduction.local.toml --verbose
```

## Localizar las imágenes, los mapas y las figuras

La ejecución histórica está en `artifacts\final-study\9439837dd96240d2a0610a7a1d90a457`. Contiene `fusion-A\sample-01-panoptic.npy` a `sample-04-panoptic.npy` y los cuatro archivos del mismo nombre en `fusion-B`. Usa el manifiesto para ver la ruta absoluta de cada una de las ocho salidas y localizar los cuatro PNG originales o sin HUD.

```powershell
. .\scripts\mount-example.ps1
$report = Get-Content -Raw -Encoding UTF8 reports/END_TO_END_RESULTS.json | ConvertFrom-Json
$historic = (Resolve-Path $report.full_run).Path
$maps = Get-Content -Raw -Encoding UTF8 (Join-Path $historic 'integrated_manifest.json') | ConvertFrom-Json
$maps | Select-Object arm,image_variant,split,prediction_path | Format-List
$spec = Get-Content -Raw -Encoding UTF8 (Join-Path $env:FLIR_OE5_ARCHIVE 'REAL_SMOKE_SPEC.json') | ConvertFrom-Json
Import-Csv -LiteralPath $spec.samples.path | Select-Object variant,split,image_path | Format-List
Get-ChildItem -LiteralPath reports/figures -File | Select-Object -ExpandProperty FullName
```

Los originales y las variantes proceden de `$env:FLIR_HANDOFF\views\original` y `$env:FLIR_HANDOFF\views\nohud`. Para la demostración, `SMOKE_SELECTED_FOUR_IMAGES.csv` fija los dos pares de entrada. Las figuras en `reports/figures` son `01_architecture`, `02_paired_panoptic_example`, `03_lineage`, `04_oe4_common_test` y `05_identity_limitations`, cada una en PDF y PNG. Las carpetas privadas pueden no existir en otro clon.

## Qué hace cada componente

| Componente | Adaptador y llamada efectiva | Evidencia reutilizada |
|---|---|---|
| Laura | `scripts/source_lineage.py` lee `config/videos.json` del commit fijado con `git show`, busca el índice de fotograma con OpenCV y compara los píxeles. `contracts.handoff` verifica pares, etiquetas y dimensiones. | Correspondencias, originales y no-HUD. Se vuelven a decodificar fotogramas puntuales de los vídeos. Se reutiliza la limpieza archivada. |
| Jorge | `contracts.assignments` valida pertenencia, duplicados y test fijo contra los manifiestos nativos. `scripts/check_c10.py` y `deliveries.py` son auditorías independientes. | Grupos del handoff, manifiestos A/B y agregados OE4. C10 se audita aparte. La corrida de fusión utiliza asignaciones ya construidas. |
| Manuela | El comando histórico invoca `run_real_smoke.py`, que llama `panoptic_mining.inference.load_model` y `predict`. `scripts/decoder_check.py` observa el forward, llama `PanopticFCN.decode_instances` y ejecuta `generate_panoptic_map` del baseline fijado. La CLI actual invoca las mismas funciones nativas, con la preparación `load_image_like_training`. | Código y checkpoints A/B. El forward, la decodificación y la fusión vuelven a ejecutarse. |
| Integrador | `scripts/join_results.py` combina los manifiestos históricos. `reproduction.py` coteja la geometría, hashes, fotogramas y los ocho mapas con la referencia. | Recibos semánticos, identidades y hashes de referencia. |

## Escenarios de uso

| Escenario | Implementación y disponibilidad | Evidencia, entradas y salidas |
|---|---|---|
| A. Demostración exacta | Sí. Ejecutable con los montajes del expediente. | Cuatro PNG de dos pares, dos checkpoints, asignaciones, recibos y vídeos. Ocho tensores semánticos y ocho mapas comprobados por SHA-256 en la CLI actual. |
| B. Imagen FLIR | Sí, inferencia con la variante ya disponible. | Imagen, variante declarada y checkpoint con hash. Genera mapa uint32, taxonomía, manifiesto y metadatos. Validación sobre una imagen real de la muestra congelada. La calidad en una imagen FLIR distinta sigue pendiente. |
| C. Vídeo FLIR nuevo | Implementada la ruta segmentación desde píxeles suministrados, con muestreo. | Vídeo, FPS de muestreo opcional y checkpoint. Genera PNG, mapas y manifiesto. Dos fotogramas originales de un vídeo FLIR del archivo se procesaron y verificaron. La automatización de limpieza y una validación en un vuelo nuevo siguen pendientes. |
| D. Particiones de Jorge | Disponible como delegación a la CLI original. | YAML de inputs, comparación de clustering, configuración y etiquetas, o cuatro recibos del protocolo de test fijo. Produce asignaciones, métricas y manifiestos en los destinos de la CLI nativa. El piloto histórico real se verificó. |
| E. Preparar, entrenar o evaluar Manuela | Existen preparación y evaluación nativas. El entrenamiento queda en el ejecutor original. | La preparación exige una asignación compatible, imágenes y anotaciones. La evaluación PQ pide predicción y referencia independiente en NPZ por clase. Los ocho mapas tienen un contrato distinto. Los scripts de entrenamiento requieren además SAM, máscaras, clases verificadas, entorno CUDA y protocolo experimental admitido. |

### B y C desde variantes disponibles

```powershell
uv run --locked python -m flir_integrated.console panoptic infer --config configs/inference.local.toml --input $image --kind image --variant nohud
uv run --locked python -m flir_integrated.console run --mode inference --config configs/inference.local.toml --input $video --kind video --variant original --sampling-fps 1 --max-frames 2
```

Define `$image` y `$video` con las rutas que quieras procesar. `--variant` declara el contenido de la entrada. No activa la eliminación de HUD ni el denoising. Para extraer sólo PNG se utiliza `data extract` con las mismas opciones de muestreo.

### D y E con las herramientas originales

Los comandos y sus argumentos nativos están en la [referencia CLI](docs/cli-reference.md). El comando de validación real de Jorge fue `splitting verify-fixed-test-train-val` sobre el piloto archivado. Para una partición nueva, usa un destino distinto y conserva el test protegido. En Manuela, el ejecutor nativo `scripts/run_fixed_split.ps1 -Assignment $assignment -Name $name -Partition $partition -RelCoords` prepara el dataset, genera pseudomáscaras, entrena y evalúa validación. Se documenta como referencia para un experimento autorizado. Su ejecución requiere el árbol de datos esperado por el script y un entorno GPU completo. El flag `-EvalTest` pertenece a su protocolo de test.

Para convertir el prototipo en un recorrido desde vídeo crudo con limpieza automática faltan el paquete de pesos y configuraciones de Laura, el origen de máscaras/ventanas y la política para variantes ausentes. El contrato requiere declarar versión, hash, índice y variante de cada frame, ejecutar limpieza en su entorno, aplicar el checkpoint aprobado para ese dominio y probar el recorrido sobre una secuencia real independiente. [Arquitectura](docs/architecture.md) · [Límites](docs/limitations.md)
