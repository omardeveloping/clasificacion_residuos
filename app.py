import logging
import os
import sqlite3
from base64 import b64decode
from pathlib import Path
from uuid import uuid4

import streamlit as st

from recicla.history import History
from recicla.images import MAX_BYTES, open_photo, preview_photo
from recicla.pretrained import load_pretrained_classifier
from recicla.site import LABELS, ROOT, load_site
from recicla.web import render_app

PAGE_SIZE = 10
COMPONENT_KEY = "recicla_ui"
ANALYSIS_PAGES = {"resultado", "correccion", "repetir"}
SHELL = """
<style>
[data-testid="stHeader"] { display: none; }
[data-testid="stAppViewContainer"] { background: #e5ede2; }
.stApp .stMainBlockContainer { max-width: none; padding: 0; }
</style>
"""


@st.cache_resource(show_spinner=False)
def classifier_for():
    return load_pretrained_classifier()


@st.cache_resource(show_spinner=False)
def interface():
    assets = ROOT / "recicla"
    return st.components.v2.component(
        "recicla_mockup",
        html='<div data-recicla></div>',
        css=(assets / "web.css").read_text(encoding="utf-8"),
        js=(assets / "web.js").read_text(encoding="utf-8"),
    )


def navigate(state: dict, page: str) -> None:
    state["page"] = page
    if page not in ANALYSIS_PAGES:
        for key in ("analysis", "draft", "draft_preview"):
            state.pop(key, None)
    if page == "historial":
        state["history_page"] = 0


def analyze_photo(state: dict, encoded: str | None) -> None:
    try:
        if encoded is None:
            data = state.get("draft", b"")
        else:
            state.pop("draft", None)
            state.pop("draft_preview", None)
            if not isinstance(encoded, str) or len(encoded) > ((MAX_BYTES + 2) // 3) * 4:
                raise ValueError("Elige una foto de hasta 12 MB.")
            try:
                data = b64decode(encoded, validate=True)
            except ValueError as exc:
                raise ValueError("La foto no se pudo abrir. Toma o sube otra.") from exc
        photo = open_photo(data)
    except ValueError as exc:
        state["error"] = str(exc)
        return

    preview = preview_photo(photo)
    state["draft"] = data
    state["draft_preview"] = preview
    try:
        prediction = classifier_for().predict(photo)
    except (OSError, ImportError, RuntimeError, ValueError, TypeError, KeyError):
        logging.getLogger(__name__).exception("Error al clasificar la imagen")
        state["error"] = "No se pudo analizar la foto. Revisa el registro de la aplicación."
        return

    state["analysis"] = {"id": uuid4().hex, "prediction": prediction, "preview": preview}
    state.pop("draft", None)
    state.pop("draft_preview", None)
    state["page"] = "repetir" if prediction.needs_another_photo else "resultado"


def save_result(state: dict, history: History, instructions: dict[str, str], category: str) -> None:
    analysis = state["analysis"]
    try:
        history.save(analysis["id"], analysis["prediction"], category, instructions[category])
    except sqlite3.Error:
        state["error"] = "No se pudo guardar la clasificación. Intenta nuevamente."
        return
    state["notice"] = (
        "Clasificación guardada." if category == analysis["prediction"].category
        else "Corrección guardada."
    )
    navigate(state, "historial")


def handle_action(state: dict, history: History, instructions: dict[str, str]) -> None:
    event = st.session_state.get(COMPONENT_KEY, {}).get("action")
    if not isinstance(event, dict):
        return
    state["revision"] = state.get("revision", 0) + 1
    state.pop("error", None)
    state.pop("notice", None)
    page = state.get("page", "inicio")
    analysis = state.get("analysis")
    action = event.get("action")

    if action == "navigate":
        target = event.get("page")
        if not isinstance(target, str):
            return
        if target in ("inicio", "historial", "foto"):
            navigate(state, target)
        elif analysis and (page, target) in {("resultado", "correccion"), ("correccion", "resultado")}:
            navigate(state, target)
    elif action == "analyze" and page == "foto":
        analyze_photo(state, event.get("photo"))
    elif action == "save" and page == "resultado" and analysis:
        save_result(state, history, instructions, analysis["prediction"].category)
    elif action == "save-correction" and page == "correccion" and analysis:
        category = event.get("category")
        if isinstance(category, str) and category in LABELS and category != analysis["prediction"].category:
            save_result(state, history, instructions, category)
    elif action == "history-page" and page == "historial" and event.get("step") in ("-1", "1"):
        state["history_page"] = max(0, state.get("history_page", 0) + int(event["step"]))


def main() -> None:
    st.set_page_config(page_title="Recicla en la sede", page_icon="♻️", layout="wide")
    st.html(SHELL)
    try:
        site_name, instructions = load_site()
        db_path = Path(os.getenv("RECICLA_DB", str(ROOT / ".recicla" / "historial.sqlite3")))
        history = History(db_path)
    except (OSError, sqlite3.Error, KeyError, ValueError, TypeError):
        st.error("No se pudo iniciar la aplicación. Revisa la configuración y la base de datos.")
        return

    state = st.session_state.setdefault("recicla_view", {})
    page = state.get("page", "inicio")
    if page in ANALYSIS_PAGES and not state.get("analysis"):
        navigate(state, "inicio")
        page = "inicio"
    rows = []
    if page == "historial":
        try:
            rows = history.recent(PAGE_SIZE + 1, PAGE_SIZE * state.get("history_page", 0))
        except sqlite3.Error:
            state["error"] = "No se pudo cargar el historial. Intenta nuevamente."

    content = render_app(page, site_name, instructions, state, rows=rows[:PAGE_SIZE], has_next=len(rows) > PAGE_SIZE)
    interface()(
        data={"markup": content, "revision": state.get("revision", 0)},
        key=COMPONENT_KEY,
        on_action_change=lambda: handle_action(state, history, instructions),
    )


if __name__ == "__main__":
    main()
