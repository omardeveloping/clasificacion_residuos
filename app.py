import logging
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import streamlit as st

from recicla.history import History
from recicla.images import open_photo, preview_photo
from recicla.pretrained import load_pretrained_classifier
from recicla.site import LABELS, ROOT, load_site

STYLES = """
<style>
[data-testid="stHeader"] { display: none; }
.stMainBlockContainer { max-width: 38rem; padding-top: 2rem; padding-bottom: 2rem; }
.recicla-hero {
    background: #103C2E;
    color: #EAF2EB;
    padding: clamp(1.25rem, 5vw, 2rem);
    border-radius: 1.25rem;
    margin: .4rem 0 1rem;
}
.recicla-hero h1 {
    color: #FFF;
    font-size: clamp(2rem, 7vw, 3rem);
    line-height: 1.06;
    font-weight: 750;
    padding: 0;
    margin: 0 0 .65rem;
}
.recicla-hero p { color: #EAF2EB; font-size: 1.05rem; margin: 0; }
.stButton button { min-height: 2.85rem; border-radius: .85rem; }
[data-testid="stImage"] img { border-radius: 1rem; }
</style>
"""

PAGE_SIZE = 10
LOCAL_TIME = ZoneInfo("America/Santiago")


@st.cache_resource(show_spinner=False)
def classifier_for():
    return load_pretrained_classifier()


def navigate(page: str) -> None:
    if page in {"inicio", "historial", "foto"}:
        st.session_state.pop("analysis", None)
    st.session_state.page = page
    st.rerun()


def navigation() -> None:
    st.divider()
    home, history = st.columns(2)
    if home.button("Inicio", width="stretch", icon=":material/home:"):
        navigate("inicio")
    if history.button("Historial", width="stretch", icon=":material/history:"):
        st.session_state.history_page = 0
        navigate("historial")


def home_page(site_name: str) -> None:
    st.caption(site_name)
    st.markdown(
        """
<div class="recicla-hero">
    <h1>¿Dónde va este residuo?</h1>
    <p>Encuentra su contenedor con una foto.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    if st.button("Tomar o subir foto", type="primary", width="stretch",
                 icon=":material/photo_camera:"):
        navigate("foto")


def photo_page() -> None:
    st.header("Foto del residuo")
    st.write("Fotografía un solo objeto, con buena luz y sin personas en la imagen.")
    source = st.radio("Origen de la foto", ["Cámara", "Subir foto"], horizontal=True)
    if source == "Cámara":
        photo_file = st.camera_input("Tomar foto")
    else:
        photo_file = st.file_uploader("Elegir foto", type=["jpg", "jpeg", "png", "webp"])

    if photo_file is None:
        return
    try:
        photo = open_photo(photo_file.getvalue())
    except ValueError as exc:
        st.warning(str(exc))
        return

    preview = preview_photo(photo)
    st.image(preview, width="stretch")
    if not st.button("Analizar foto", type="primary", width="stretch",
                     icon=":material/search:"):
        return

    try:
        with st.spinner("Analizando el residuo…"):
            prediction = classifier_for().predict(photo)
    except (OSError, ImportError, RuntimeError, ValueError, TypeError, KeyError):
        logging.getLogger(__name__).exception("Error al clasificar la imagen")
        st.error("No se pudo analizar la foto. Revisa el registro de la aplicación.")
        return

    st.session_state.analysis = {
        "id": uuid4().hex,
        "prediction": prediction,
        "preview": preview,
    }
    navigate("repetir" if prediction.needs_another_photo else "resultado")


def retry_page(analysis: dict) -> None:
    st.header("Toma otra foto")
    st.image(analysis["preview"], width="stretch")
    st.caption("Decisión de depósito")
    st.subheader(LABELS["no_aceptado"])
    st.warning("La confianza fue baja. Acerca el objeto y prueba con mejor luz.")
    if st.button("Tomar o subir otra foto", type="primary", width="stretch"):
        navigate("foto")


def save_result(history: History, analysis: dict, category: str, instruction: str) -> None:
    try:
        history.save(analysis["id"], analysis["prediction"], category, instruction)
    except sqlite3.Error:
        st.error("No se pudo guardar la clasificación. Intenta nuevamente.")
        return
    st.session_state.saved_notice = (
        "Clasificación guardada." if category == analysis["prediction"].category
        else "Corrección guardada."
    )
    st.session_state.history_page = 0
    navigate("historial")


def result_page(history: History, analysis: dict, instructions: dict[str, str]) -> None:
    prediction = analysis["prediction"]
    st.header("Resultado")
    st.image(analysis["preview"], width="stretch")
    st.caption("Material sugerido")
    st.subheader(LABELS[prediction.category])
    st.progress(prediction.confidence,
                text=f"Confianza del modelo · {prediction.confidence:.0%}")
    with st.container(border=True):
        st.caption("Indicación de depósito")
        st.write(instructions[prediction.category])
    if st.button("Confirmar y guardar", type="primary", width="stretch",
                 icon=":material/check:"):
        save_result(history, analysis, prediction.category, instructions[prediction.category])
    if st.button("Corregir resultado", width="stretch", icon=":material/edit:"):
        navigate("correccion")


def correction_page(history: History, analysis: dict, instructions: dict[str, str]) -> None:
    prediction = analysis["prediction"]
    st.header("Corregir resultado")
    st.info(f"Sugerencia de la IA · {LABELS[prediction.category]} · {prediction.confidence:.0%}")
    choices = tuple(LABELS)
    category = st.radio(
        "¿Cuál es la categoría correcta?", choices,
        index=choices.index(prediction.category), format_func=LABELS.__getitem__,
    )
    with st.container(border=True):
        st.caption("Indicación de depósito")
        st.write(instructions[category])
    if st.button("Guardar corrección", type="primary", width="stretch",
                 disabled=category == prediction.category):
        save_result(history, analysis, category, instructions[category])
    if st.button("Volver al resultado", width="stretch"):
        navigate("resultado")


def history_page(history: History, site_name: str) -> None:
    st.header("Historial")
    st.caption(site_name)
    if notice := st.session_state.pop("saved_notice", None):
        st.success(notice)
    page = st.session_state.get("history_page", 0)
    try:
        rows = history.recent(PAGE_SIZE + 1, PAGE_SIZE * page)
    except sqlite3.Error:
        st.error("No se pudo cargar el historial. Intenta nuevamente.")
        return
    if not rows:
        st.info("Todavía no hay clasificaciones guardadas.")
        return

    for row in rows[:PAGE_SIZE]:
        time = datetime.fromisoformat(row["created_at"]).astimezone(LOCAL_TIME)
        state = "Corregido" if row["corrected"] else "Confirmado"
        with st.container(border=True):
            st.caption(f"{time:%d/%m/%Y · %H:%M} · {state}")
            st.markdown(f"**{LABELS[row['final_category']]}**")
            st.write(row["instruction"])
            if row["corrected"]:
                st.caption(f"Sugerencia original · {LABELS[row['prediction']]}")

    older, newer = st.columns(2)
    if page and newer.button("Más recientes", width="stretch"):
        st.session_state.history_page = page - 1
        st.rerun()
    if len(rows) > PAGE_SIZE and older.button("Más antiguos", width="stretch"):
        st.session_state.history_page = page + 1
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Recicla en la sede", page_icon="♻️", layout="centered")
    st.markdown(STYLES, unsafe_allow_html=True)
    st.markdown("**Recicla en la sede**")
    try:
        site_name, instructions = load_site()
        db_path = Path(os.getenv("RECICLA_DB", str(ROOT / ".recicla" / "historial.sqlite3")))
        history = History(db_path)
    except (OSError, sqlite3.Error, KeyError, ValueError, TypeError):
        st.error("No se pudo iniciar la aplicación. Revisa la configuración y la base de datos.")
        return

    page = st.session_state.get("page", "inicio")
    analysis = st.session_state.get("analysis")
    if page == "historial":
        history_page(history, site_name)
    elif page == "foto":
        photo_page()
    elif analysis is not None and page == "resultado":
        result_page(history, analysis, instructions)
    elif analysis is not None and page == "correccion":
        correction_page(history, analysis, instructions)
    elif analysis is not None and page == "repetir":
        retry_page(analysis)
    else:
        home_page(site_name)
    navigation()


if __name__ == "__main__":
    main()
