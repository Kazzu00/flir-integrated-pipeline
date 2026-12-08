# Limpieza nativa · recursos y evidencia de la fase

## Resultado y alcance

Se recuperaron los objetos Git de Laura `50d5e41` y Manuela `01facb17` / `849a2db`. Los nombres de recurso se cotejaron con scripts, configuraciones, documentación grupal y listados de archivos y archivos comprimidos. Las referencias remotas consultadas apuntaban a esas revisiones. Se inspeccionaron el workspace Tesis Final, el archivo científico, las entregas locales, las descargas y la caché local por nombre/extensión. Se abrieron los índices de los paquetes de Laura, su no-HUD y denoised, el handoff y los paquetes de Manuela. Se conservaron los originales. El intento autorizado a Hypatia con SSH BatchMode y verificación de host llegó al servidor, que respondió `Permission denied (publickey,gssapi-keyex,gssapi-with-mic,password)`. Los recibos locales de jobs se consideran históricos. El almacenamiento remoto sigue sin comprobarse.

El ensayo real de máscaras usó 32 fotogramas consecutivos de `video1`, índices fuente 990–1021 en base cero, núcleo 1000–1011 y ±10 de contexto. El detector de HUD leyó directamente `HDEO_HAZE` en los 32. El segmentador produjo 32 PNG válidos a resolución original. El 14,2903 % informado por el productor es **proporción media de máscara**, antes de eliminar el HUD. Fue una prueba de 29,17 s en CPU para extracción, lectura y máscaras. Se corrigió un problema de salida Unicode del primer intento de PowerShell y se conserva su recibo separado.

El TAR denoised contiene 1.116 vistas y un manifiesto. Su resumen declara 97 casos CVF-SID, 823 Frame2Frame con corrección de color, 162 PUCA y 34 casos minoritarios copiados de no-HUD. La copia histórica de los 34 casos no acredita denoising. La nueva cadena detiene el procesamiento de regímenes sin un ganador comprobado.

La regresión de v0.1.0 comparó **8/8 mapas y 8/8 tensores semánticos** con los recibos originales. Los pesos A y B son ResNet-18 historical-S1-0. Sus replays funcionales aceptaron vistas originales/sin HUD. No se encontró un recibo que los vincule con la variante denoised producida por esta receta.

## Solicitud mínima para el fragmento de prueba

| Responsable | Archivo o conjunto | Formato y ruta esperada del productor | Finalidad y comando |
|---|---|---|---|
| Laura | Snapshot completo de ProPainter y commit | Repositorio Git o bundle privado con revisión de 40 caracteres. En la raíz debe existir `inference_propainter.py`, junto a módulos de flujo y modelo | `cleaning hud` y `cleaning run` llaman el inpainting original dentro de los bloques de Laura. |
| Laura | `raft-things.pth` | Checkpoint PyTorch, `ProPainter/weights/raft-things.pth` | Flujo óptico de ProPainter. `cleaning hud`, `cleaning run`. |
| Laura | `recurrent_flow_completion.pth` | Checkpoint PyTorch, `ProPainter/weights/recurrent_flow_completion.pth` | Completar flujo en regiones enmascaradas. `cleaning hud`, `cleaning run`. |
| Laura | `ProPainter.pth` | Checkpoint PyTorch, `ProPainter/weights/ProPainter.pth` | Propagación e inpainting. `cleaning hud`, `cleaning run`. |
| Laura | Configuración efectiva de HUD, bloques y entorno | `config/videos.json` efectivo, identificación de software/FFmpeg, `pip freeze` de `fac_env311`, versión CUDA/Torch/torchvision y job/log de ProPainter | Vincular el snapshot a 960 × 540, bloques 80, solape 10, vecinos 10, referencia 10, subvídeo 40 y precisión efectiva. El script nativo requiere CUDA. |
| Laura | Referencia de máscaras por fotograma | `videos/video1/mascaras_hud/frame_<N>.png`, PNG de un canal, o índice y SHA-256 vinculados con los frames originales | Comparar generación nativa de máscaras con la referencia si se requiere reproducir los mismos bytes. Para un clip nuevo se generan con el segmentador. |
| Laura | `cvfsid_f2/modelo.pt` y `configuracion.json` | `cache/denoising/HDEO_HAZE/cvfsid_f2/`, checkpoint nativo con `metodo=cvfsid`, `paso=12000`, argumentos y state_dict | Primer denoiser necesario para el fragmento observado. `cleaning denoise`, `cleaning run`. |
| Manuela | Checkpoint denoised aprobado y su configuración | Ruta a confirmar por Manuela. En el montaje se espera `private/denoised-epoch_150.pt` o una ruta local equivalente, más recibo JSON con hash, revisión, talla de entrada, taxonomía, firma de limpieza y procedencia | Impide sustituir un modelo de otra variante. Se reporta ResNet-50 COCO full C10 denoised en el manuscrito. El artefacto ejecutable y el hash siguen pendientes. `cleaning run`. |

## Recursos para ampliar a otros regímenes o evaluar

| Responsable | Archivo o conjunto | Formato y ruta esperada del productor | Finalidad y comando |
|---|---|---|---|
| Laura | `f2f_f2/modelo.pt` y `configuracion.json` | `cache/denoising/HDEO_DDE_HAZE/f2f_f2/`, `metodo=f2f`, `paso=5000` | El inferidor exige anterior y posterior compuestos del mismo régimen. `color_original.py` produce `f2f_f2_ycolor` con mediana 5 y sigma 1,5. `cleaning denoise`, `cleaning run`. |
| Laura | `puca_f2/modelo.pt` y `configuracion.json` | `cache/denoising/HDEO_DDE/puca_f2/`, `metodo=puca`, `paso=2000` | Ejecutar el ganador original en HDEO_DDE. `cleaning denoise`, `cleaning run`. |
| Laura | CSV de evaluación y metadatos del régimen | `resultados/denoising/listas_fase2/<FAMILIA>_evaluacion.csv`, `datasets/dataset_original/regimenes_dataset.csv` y listas de vecinos cuando correspondan | Reproducir membresía, números de frame y ventanas históricas. Un clip nuevo se clasifica desde sus originales. |
| Manuela | Pesos por variante original, no-HUD y denoised | Nombres y rutas de origen a confirmar con la autora. Checkpoint PyTorch por variante/semilla, recibo de su elección, configuración nativa, hash, manifest del conjunto y correspondencias | Identificar de forma verificable qué pesos y geometrías corresponden a cada variante. Los paquetes de seis clases recuperados contienen pesos YOLO, de otro contrato. |
| Equipo | Cohorte común admitida y máscaras independientes | Manifiesto por ocurrencia y grupo, versión de taxonomía, anotaciones/mascaras de referencia con procedencia y recibos de separación de particiones | Evaluación científica integral. Este ensayo se limita a funcionamiento parcial. |

Para todos los paquetes de pesos se necesita un listado SHA-256 emitido sobre los bytes entregados. Los nombres de ProPainter se contrastaron con su [cargador oficial](https://github.com/sczhou/ProPainter/blob/main/inference_propainter.py). La revisión que usó Laura debe venir de su recibo, ya que el código actual del productor histórico no la fija.
