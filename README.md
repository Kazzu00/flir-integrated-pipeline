# FLIR Integrated Pipeline

Command-line research software for integrating FLIR pre-processing, leakage-aware dataset development and panoptic segmentation in the study of illegal mining. Version 0.1.0 targets scientific replay and offline research. The research concerns imagery from the Colombian Aerospace Force. The dataset and model deliverables are held separately.

## Team and source repositories

| Contributor | Contribution | Repository |
|---|---|---|
| Laura Fernanda Martínez Galindo | Video processing, HUD removal and denoising | [proyecto-FAC](https://github.com/Laura-Martinez-Galindo/proyecto-FAC) |
| Jorge Eduardo Solórzano Díaz | Content identity, visual grouping, leakage audits and dataset partitioning | [flir-leakage-pipeline](https://github.com/Kazzu00/flir-leakage-pipeline) |
| Manuela Galarza Velasco | Panoptic detection, instance decoding, segmentation and fusion | [proyecto-segementacion-panoptica](https://github.com/manugalarza/proyecto-segementacion-panoptica) |

[Component pins](configs/components.toml) record the exact revisions. The panoptic component has two: the frozen S1-0 revision, used only by the scientific replay, and the final revision (C10 partition, ResNet-50 COCO), used by inference and development stages. The integration distributes orchestration and contracts. Each upstream retains its authorship and terms. The [group manuscript repository](https://github.com/manugalarza/documento-proyecto-de-grado) holds the academic account.

## Architecture

```mermaid
flowchart TD
  subgraph Development
    D[Authorised collection] --> X[Identity and variant receipts]
    X --> G[Visual embeddings and grouping]
    G --> S[Group-aware partition and protected test]
    S --> P[Prepare annotations and evaluate with reference data]
  end
  subgraph Inference
    I[Image or video with declared variant] --> F[Decode and sample video when needed]
    F --> M[Pinned Panoptic FCN preprocessing and checkpoint]
    M --> O[Instance decoding and native fusion]
    O --> R[Maps and checksummed manifest]
  end
  subgraph Scientific replay
    A[Frozen original and no-HUD views plus source videos]
    A --> V[Check lineage, groups and split receipts]
    V --> M
    R --> H[Compare the eight original map digests]
  end
```

## Install and run

Use a clean clone with Python 3.11, Git and uv. The core environment contains Pillow and tooling. The native inference environment is isolated and must provide the authorised weights and the compatible CPU or CUDA PyTorch stack. [Installation](docs/installation.md)

```console
uv sync --locked
uv run --locked python -m flir_integrated.console --help
uv run --locked python -m flir_integrated.console doctor
uv run --offline --locked python -m pytest -q
```

The console entry point is `flir-integrated`. Module invocation is equivalent and works on the Windows host where application control blocks the generated launcher. [Quick start](QUICKSTART.md) · [Full CLI](docs/cli-reference.md)

- **Scientific reproduction.** Mount the archived evidence, checkpoints, frame views, videos and reference manifest. Populate the local TOML from the example and run `uv run --locked python -m flir_integrated.console reproduce --config configs/reproduction.local.toml`. The verification covers provenance, semantic tensors and fused-map digests. [Reproduction protocol](docs/reproduction.md)
- **Development.** Call the pinned native embedding, clustering, splitting or panoptic dataset/evaluation stages with their original arguments. The integrator records the invocation and native log. Chaining the outputs into a new protected experiment remains a methodological task. [CLI reference](docs/cli-reference.md)
- **Inference.** Declare an input image or video, its variant and a pinned checkpoint. The inference command accepts original pixels and previously processed pixels, decodes videos with OpenCV, and uses the native decoder and fusion. The native cleaning adapter requires the producer's private runtime and weights. The current branch verifies HUD masks on real footage. [Cleaning adapter](docs/native-cleaning.md) [Configuration](docs/configuration.md) · [Limitations](docs/limitations.md)

Each run creates a unique directory with resolved settings, a checksummed manifest and the artifacts actually produced. Inference exports native uint32 arrays and a taxonomy. Absolute paths in run receipts are local provenance. [Data contracts](docs/data-contracts.md)

## Interfaz web

La interfaz local usa Streamlit y escucha solo en 127.0.0.1. Se abre con:

```console
uv run --locked python -m flir_integrated.console ui
```

Elige un TOML local de limpieza (por ejemplo `configs/cleaning.local.toml`), el video, el frame inicial y la cantidad. La interfaz escribe un TOML derivado `*.ui.local.toml` junto al elegido y llama a los comandos existentes `cleaning masks`, `cleaning hud`, `cleaning denoise`, `cleaning run`, `panoptic infer` y `verify`. Cada etapa corre primero con `--dry-run` y la pantalla lista los recursos que faltan. No reimplementa ninguna etapa.

Pantallas: video y ventana de frames; progreso y log de cada etapa; tabla de regímenes por frame con las etiquetas A, B y C, con aviso cuando un régimen es desconocido o minoritario; comparación de original, sin HUD, limpio y panóptico superpuesto; reporte de calidad sin etiquetas (porcentaje de HUD quitado, reducción de grano, bordes conservados p25 con meta mayor o igual a 0,8 y ΔE, calculados con las funciones de proyecto-FAC en su entorno); enlace al manifiesto y resultado de `verify`. Las corridas quedan en `artifacts/ui`, y los frames, máscaras, mapas, pesos y logs no se versionan.

## Evidence and data access

The scientific replay is a functional check on four development views from two verified pairs. The archived weights and published methodology belong to their original experimental populations. Read the independent comparison and follow the original protected-test protocol for any new evaluation. Public CI exercises synthetic contracts and checksums, with no FLIR assets, checkpoints or GPU. [Reproduction](docs/reproduction.md) · [Hypatia](docs/hypatia.md)

The [citation file](CITATION.cff) lists the three thesis authors. We acknowledge the Colombian Aerospace Force and Universidad de los Andes in the context of the study and its data governance.
