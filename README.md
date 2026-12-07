# FLIR integrated pipeline

Workspace de investigación para verificar entregas congeladas y repetir la integración OE5 sobre la muestra de desarrollo predeclarada por los autores. La unidad de transferencia es el par original/variante. La unidad del entrenamiento histórico de los dos checkpoints es el contenido exacto. Los dos manifiestos tienen procedencias distintas.

La configuración pública fija los cuatro repositorios en [components.toml](configs/components.toml). Los recibos privados, resultados por imagen y paquetes editoriales se conservan fuera de Git. La entrega local incluye `reports/INTEGRATION_VALIDATION_REPORT.md` y `reports/RUN_MANIFEST.json`.

## Ejecución en Windows

Desde este directorio, use Python 3.11 y los montajes privados de la investigación. `study.local.toml` contiene los digests de referencia de la entrega local. El archivo no debe regenerarse a partir de entradas dudosas. El entorno de los modelos pertenece a la entrega nativa OE5. Sus especificaciones congeladas resuelven rutas absolutas del productor y exigen los bytes originales.

```powershell
uv sync --locked
. ./scripts/mount-example.ps1
uv run --locked ruff check .
uv run --locked pytest -q
uv run --locked python -m flir_integrated.cli doctor --config study.local.toml
uv run --locked python -m flir_integrated.cli audit --config study.local.toml --dry-run
uv run --locked python -m flir_integrated.cli run --config study.local.toml
```

`run` crea un directorio con UUID, comprueba ambos checkpoints, valida las parejas y ejecuta el productor semántico archivado en un proceso por modelo. `verify --replay DIRECTORIO` valida las mismas salidas ya existentes. `run --resume DIRECTORIO` reutiliza cada brazo completo que concuerda con la evidencia congelada y recalcula los restantes en una ejecución nueva. Un fallo conserva un manifiesto y las salidas parciales. En un sistema que permite ejecutar el lanzador generado por Python, `flir-integrated` y `python -m flir_integrated.cli` ofrecen la misma interfaz.

La auditoría de paquetes, la verificación C10, la decodificación y fusión retrospectivas sobre los cuatro inputs, las figuras y la compilación usan los comandos documentados en `reports/REPRODUCIBILITY_REPORT.md`. Cada corrida de fusión conserva modelo, muestra, dimensiones, IDs y hashes. Las salidas de prueba se guardan en el espacio privado. El tiempo de inferencia se mide por modelo, sin extrapolarlo al vídeo completo.

## Interfaces

- Laura aporta los vídeos, el registro de régimen anterior al borrado del HUD y las variantes. El adaptador consume las correspondencias documentadas y verifica píxeles y hashes.
- Jorge aporta las identidades, las asignaciones y el test congelado. La auditoría lee las decisiones existentes y contrasta los grupos. Los agregados YOLO y los manifiestos efectivos A/B se validan por separado.
- Manuela aporta el checkpoint, el preprocesamiento del modelo, el decodificador y la fusión. El ejecutor llama al código nativo fijado sobre la muestra OE5. La regla histórica de superposición del baseline y los pesos ResNet-18 tienen un alcance distinto al estudio final sobre máscaras manuales.

Los datos institucionales, el test, las variantes, los checkpoints y las figuras de casos permanecen en almacenamiento autorizado. No se requiere acceso a ellos para ejecutar los tests sintéticos.
