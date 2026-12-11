"""Streamlit pages for the local interface. Run through `console ui`, never directly."""

from pathlib import Path

import streamlit as st

from flir_integrated import webui

st.set_page_config(page_title="FLIR · interfaz local", layout="wide")


@st.cache_resource
def registry():
    return {"job": None}


def local_tomls():
    found = sorted((webui.ROOT / "configs").glob("*.toml"))
    skip = (".example.toml", ".ui.local.toml")
    return [
        p for p in found if not p.name.endswith(skip) and p.name != "components.toml"
    ]


def choose_toml(title, key, options, required):
    names = [str(p) for p in options] + ["Otra ruta"]
    if not required:
        names = ["Ninguno", *names]
    choice = st.sidebar.selectbox(title, names, key=key)
    if choice == "Otra ruta":
        choice = st.sidebar.text_input(f"Ruta del {title.lower()}", key=key + "_path")
    if not choice or choice == "Ninguno":
        return None
    path = Path(choice).expanduser().resolve()
    if not path.is_file():
        st.sidebar.error(f"No existe: {path}")
        return None
    return path


def pct(value):
    text = webui.decimal(value, 1)
    return text if text == "s/d" else text + " %"


def show_missing(results):
    for item in results:
        state = item["estado"]
        box = {"listo": st.success, "pendiente": st.info}.get(state, st.error)
        box(f"{item['etapa']}: {state}")
        for missing in item["faltantes"]:
            st.markdown(f"- falta o no coincide: `{missing}`")
        if item["detalle"] and state != "pendiente":
            with st.expander("Salida del dry-run"):
                st.code(item["detalle"], language="text")
        elif state == "pendiente":
            st.caption(item["detalle"])


# ---------------------------------------------------------------- sidebar

state = registry()
job = state["job"]
st.sidebar.header("Configuración")
config = choose_toml("TOML de limpieza", "toml", local_tomls(), True)
infer_options = [p for p in local_tomls() if "inference" in p.name]
infer_config = choose_toml("TOML de inferencia", "infer_toml", infer_options, False)
output = Path(
    st.sidebar.text_input(
        "Carpeta de salida", str(webui.ROOT / "artifacts" / "ui"), key="output"
    )
).resolve()
mode = st.sidebar.radio(
    "Plan", list(webui.MODES), format_func=lambda m: webui.MODES[m][0], key="mode"
)
plan = webui.MODES[mode][1]
st.sidebar.caption(
    "Comandos: " + " → ".join(webui.STAGES[s] for s in plan) + " → verify"
)
manual = st.sidebar.text_area(
    "Corridas existentes (una carpeta por línea)",
    key="runs",
    help="Para revisar resultados sin volver a ejecutar.",
)
runs = [Path(line.strip()) for line in manual.splitlines() if line.strip()]
if job:
    runs = [*job.runs(), *runs]
runs = [r for r in dict.fromkeys(runs) if r.is_dir()]
try:
    results = webui.load_results(runs)
except (OSError, ValueError, KeyError) as exc:
    st.sidebar.error(webui.sanitize(f"No se pudieron leer las corridas: {exc}"))
    results = {"receipt": None, "frames": []}
frames = results["frames"]

st.title("Pipeline FLIR · interfaz local")
st.caption(
    f"Escucha solo en {webui.HOST}. Llama a los comandos existentes de la consola."
)
tabs = st.tabs(
    [
        "1 Video",
        "2 Progreso",
        "3 Regímenes",
        "4 Comparación",
        "5 Calidad",
        "6 Manifiesto",
    ]
)

# ---------------------------------------------------------------- 1 video

with tabs[0]:
    if config is None:
        st.info(
            "Elige un TOML de limpieza local. Copia configs/cleaning.example.toml a "
            "configs/cleaning.local.toml y completa las rutas y huellas."
        )
    else:
        clip = webui.load_toml(config).get("clip", {})
        context = int(clip.get("context", 0))
        candidates = webui.video_candidates(config)
        labels = [str(p) for p in candidates] + ["Otra ruta"]
        choice = st.selectbox("Video", labels, format_func=lambda v: Path(v).name or v)
        if choice == "Otra ruta":
            choice = st.text_input("Ruta del video")
        c1, c2, c3 = st.columns(3)
        video_id = c1.text_input("Identificador nativo", clip.get("video_id", "video1"))
        first = c2.number_input(
            "Frame inicial (base cero)",
            min_value=context,
            value=max(context, int(clip.get("first_frame", context))),
            step=1,
        )
        count = c3.number_input(
            "Cantidad de frames",
            min_value=1,
            max_value=max(1, 1000 - 2 * context),
            value=min(max(1, int(clip.get("count", 12))), max(1, 1000 - 2 * context)),
            step=1,
        )
        st.caption(
            f"Contexto del TOML: {context} frames reales a cada lado. Se escribe un TOML "
            f"derivado en {webui.derived_path(config).name}, fuera del control de versiones."
        )
        busy = bool(job and job.running)
        b1, b2 = st.columns(2)
        check = b1.button("Comprobar recursos (dry-run)", disabled=busy)
        start = b2.button("Ejecutar plan", type="primary", disabled=busy)
        if check or start:
            try:
                derived = webui.derive_config(
                    config, choice, video_id, int(first), int(count)
                )
            except (OSError, ValueError, TypeError) as exc:
                st.error(webui.sanitize(exc))
                derived = None
            if derived and check:
                with st.spinner("Corriendo --dry-run"):
                    st.session_state["preflight"] = webui.preflight(
                        plan, derived, output, infer_config
                    )
                st.session_state["inventory"] = webui.inventory(derived)
            if derived and start:
                state["job"] = webui.Job(plan, derived, output, infer_config).start()
                st.success("Plan en marcha. Sigue el avance en Progreso.")
                st.rerun()
        if "inventory" in st.session_state:
            st.subheader("Rutas declaradas en el TOML")
            st.dataframe(st.session_state["inventory"], hide_index=True)
        if "preflight" in st.session_state:
            st.subheader("Resultado del dry-run")
            show_missing(st.session_state["preflight"])

# ---------------------------------------------------------------- 2 progress


@st.fragment(run_every=1.0 if job and job.running else None)
def progress():
    current = registry()["job"]
    if current is None:
        st.info("Todavía no hay un plan en ejecución en esta sesión.")
        return
    st.progress(current.progress, text=f"Estado: {current.state}")
    for stage, info in current.stages.items():
        line = f"{webui.STAGES[stage]}: {info['estado']}"
        if info["runs"]:
            line += f" · {len(info['runs'])} corrida(s)"
        st.markdown(f"- {line}")
        for missing in info["faltantes"]:
            st.markdown(f"  - falta o no coincide: `{missing}`")
    st.code("\n".join(current.lines[-400:]) or "sin salida", language="text")
    st.caption(f"Log de la interfaz: {current.log_path}")
    if st.session_state.get("was_running") and not current.running:
        st.session_state["was_running"] = False
        st.rerun(scope="app")
    st.session_state["was_running"] = current.running


with tabs[1]:
    progress()

# ---------------------------------------------------------------- 3 regimes

with tabs[2]:
    rows = webui.regime_table(results)
    if not rows:
        st.info("Ejecuta al menos la etapa de máscaras o abre una corrida existente.")
    else:
        for warning in webui.regime_warnings(rows):
            st.warning(warning)
        counts = {}
        for r in rows:
            if r["objetivo"]:
                counts[r["régimen"]] = counts.get(r["régimen"], 0) + 1
        cols = st.columns(max(1, len(counts)))
        for col, (name, n) in zip(cols, sorted(counts.items()), strict=False):
            col.metric(f"Régimen {name}", n, help="Frames objetivo")
        only = st.toggle("Solo frames objetivo", value=True)
        st.dataframe([r for r in rows if r["objetivo"] or not only], hide_index=True)

# ---------------------------------------------------------------- 4 comparison

with tabs[3]:
    if not frames:
        st.info("No hay frames objetivo en las corridas elegidas.")
    else:
        index = st.select_slider(
            "Frame", options=[f["index"] for f in frames], key="frame_cmp"
        )
        frame = next(f for f in frames if f["index"] == index)
        cols = st.columns(4)
        for col, (key, title) in zip(
            cols,
            (
                ("original", "Original"),
                ("nohud", "Sin HUD"),
                ("clean", "Limpio"),
                ("panoptic", "Panóptico superpuesto"),
            ),
            strict=True,
        ):
            col.markdown(f"##### {title}")
            path = frame.get(key)
            if not path or not Path(path).is_file():
                col.info("No disponible en estas corridas")
            elif key == "panoptic":
                try:
                    image, legend = webui.overlay(
                        frame["clean"], path, frame.get("taxonomy")
                    )
                    col.image(image, width="stretch")
                    col.dataframe(
                        [{k: v for k, v in r.items() if k != "color"} for r in legend],
                        hide_index=True,
                    )
                except (OSError, ValueError) as exc:
                    col.error(webui.sanitize(exc))
            else:
                col.image(path, width="stretch")

# ---------------------------------------------------------------- 5 quality

with tabs[4]:
    st.caption(
        "Sin etiquetas ni imagen de referencia. El HUD quitado compara original y sin HUD "
        "dentro de la máscara. Grano, bordes conservados y ΔE vienen de las funciones de "
        f"proyecto-FAC. Meta: bordes conservados p25 ≥ {webui.decimal(webui.EDGE_GOAL, 1)}."
    )
    if not frames:
        st.info("No hay frames objetivo en las corridas elegidas.")
    elif st.button("Calcular reporte de calidad"):
        with st.spinner("Calculando"):
            metrics = (
                webui.fac_metrics(config, frames)
                if config
                else {"error": "Elige un TOML de limpieza"}
            )
            st.session_state["quality"] = (
                metrics,
                *webui.quality_report(frames, metrics),
            )
    if "quality" in st.session_state:
        metrics, qrows, summary = st.session_state["quality"]
        if "error" in metrics:
            st.warning("Métricas de proyecto-FAC no disponibles: " + metrics["error"])
        c = st.columns(4)
        c[0].metric(
            "HUD quitado (media)",
            pct(summary["hud_quitado_pct_media"]),
        )
        c[1].metric(
            "Reducción de grano (p50)",
            pct(summary["reduccion_grano_pct_p50"]),
        )
        goal = summary["cumple_meta_bordes"]
        c[2].metric(
            "Bordes conservados p25",
            webui.decimal(summary["bordes_conservados_p25"]),
            {True: "cumple la meta", False: "bajo la meta", None: None}[goal],
            delta_color="normal" if goal else "inverse",
        )
        c[3].metric("ΔE (p50)", webui.decimal(summary["delta_e_p50"]))
        if goal is False:
            st.warning(
                "Los bordes conservados p25 están bajo 0,8: posible sobresuavizado."
            )
        st.dataframe(
            [
                {
                    "frame": r["frame"],
                    "HUD quitado %": webui.decimal(r["hud_quitado_pct"], 1),
                    "reducción de grano %": webui.decimal(r["reduccion_grano_pct"], 1),
                    "bordes conservados": webui.decimal(r["bordes_conservados"]),
                    "ΔE": webui.decimal(r["delta_e"]),
                }
                for r in qrows
            ],
            hide_index=True,
        )

# ---------------------------------------------------------------- 6 manifest

with tabs[5]:
    if not runs:
        st.info("No hay corridas en esta sesión.")
    known = st.session_state.setdefault("verify", {})
    if job:
        for info in job.stages.values():
            known.update(info["verify"])
    for folder in runs:
        path = webui.manifest(folder)
        st.subheader(folder.name)
        if path is None:
            st.error("La carpeta no tiene run_manifest.json")
            continue
        st.markdown(f"[run_manifest.json]({path.as_uri()}) · `{path}`")
        st.download_button(
            "Descargar copia con regímenes anonimizados",
            webui.sanitize(path.read_text(encoding="utf-8")),
            file_name="run_manifest.json",
            key=f"dl-{folder}",
        )
        result = known.get(str(folder))
        if st.button("Correr verify", key=f"verify-{folder}"):
            result = webui.verify(folder)
            known[str(folder)] = result
        if result:
            if "error" in result:
                st.error("verify falló")
                st.code(result["error"], language="text")
            else:
                st.success(
                    f"verify: {result.get('verified_files', 0)} archivos coinciden"
                )
                st.json(result, expanded=False)
