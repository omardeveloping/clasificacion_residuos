from base64 import b64encode
from datetime import datetime
from html import escape
from itertools import groupby
from zoneinfo import ZoneInfo

from recicla.images import MAX_BYTES
from recicla.site import LABELS

LOCAL_TIME = ZoneInfo("America/Santiago")
MONTHS = (
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
)
MATERIAL_ORDER = ("metal", "plastico", "papel_carton", "vidrio", "no_aceptado")
MATERIAL_ICONS = {
    "metal": "can", "plastico": "bottle", "papel_carton": "paper",
    "vidrio": "glass", "no_aceptado": "bin",
}
ICONS = {
    "leaf": '<path d="M20 3c-6 1-13 2-15 8l1 5 5 3c6-1 8-8 9-16ZM3 21 17 7"/>',
    "pin": '<path d="M19 9c0 5-7 11-7 11S5 14 5 9a7 7 0 1 1 14 0Z"/><circle cx="12" cy="9" r="2.3"/>',
    "back": '<path d="m15 4-8 8 8 8"/>',
    "check": '<path d="m4 12 5 5L20 6"/>',
    "camera": '<path d="M3 7h4l2-3h6l2 3h4v13H3z"/><circle cx="12" cy="13" r="3"/>',
    "upload": '<path d="M12 16V3m-5 5 5-5 5 5M3 15v6h18v-6"/>',
    "home": '<path d="m2 11 10-9 10 9M5 9v12h5v-6h4v6h5V9"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 2"/>',
    "bin": '<path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7"/>',
    "can": '<rect x="6" y="3" width="12" height="18" rx="3"/><path d="M6 7h12M6 17h12"/>',
    "paper": '<path d="M5 2h9l5 6v14H5zM14 2v6h5M8 12h8m-8 4h8"/>',
    "bottle": '<path d="M9 3h6v4l3 4v10H6V11l3-4zM9 7h6"/>',
    "glass": '<path d="M5 3h14l-2 18H7zM6 11c4 2 8-2 12 0"/>',
}


def icon(name: str) -> str:
    return (
        '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'{ICONS[name]}</svg>'
    )


def photo_url(preview: bytes) -> str:
    return "data:image/jpeg;base64," + b64encode(preview).decode("ascii")


def bin_name(instruction: str) -> str:
    prefix = "Contenedor de "
    if instruction.startswith(prefix):
        name = instruction[len(prefix):]
        return name[:1].upper() + name[1:]
    return instruction


def header(page: str) -> str:
    if page in {"inicio", "historial"}:
        return f'<header class="app-header"><span class="brand-icon">{icon("leaf")}</span>Recicla en la sede</header>'
    back = {"foto": "inicio", "correccion": "resultado"}.get(page, "foto")
    title = "Foto del residuo" if page == "foto" else "Análisis de residuos"
    return f"""
        <header class="app-header">
            <button type="button" class="back" data-action="navigate" data-page="{back}" aria-label="Volver">
                {icon("back")}
            </button>
            <span>{title}</span>
        </header>
    """


def navigation(page: str) -> str:
    active = "historial" if page == "historial" else "inicio"
    items = []
    for target, label, symbol in (("inicio", "Inicio", "home"), ("historial", "Historial", "clock")):
        current = ' aria-current="page"' if target == active else ""
        items.append(f"""
            <button type="button" class="nav-item" data-action="navigate" data-page="{target}"{current}>
                <span class="nav-icon">{icon(symbol)}</span><span>{label}</span>
            </button>
        """)
    return f'<nav class="app-nav" aria-label="Navegación principal">{"".join(items)}</nav>'


def home(site_name: str) -> str:
    return f"""
        <div class="site-chip">{icon("pin")}<span>{escape(site_name)}</span></div>
        <div class="two-column">
            <section class="hero">
                <h1>¿Dónde va<br> este residuo?</h1>
                <p>Encuentra el contenedor de tu residuo con una foto.</p>
                <span class="hero-icon">{icon("leaf")}</span>
            </section>
            <div class="control-panel">
                <button type="button" class="action primary" data-action="navigate" data-page="foto">
                    {icon("camera")} Tomar o subir foto
                </button>
                <p class="home-tip">{icon("check")}<span>Fotografía un objeto a la vez.</span></p>
            </div>
        </div>
    """


def photo_form(preview: bytes | None) -> str:
    img_source = f' src="{photo_url(preview)}"' if preview else " hidden"
    ready = "" if preview else " hidden"
    disabled = "" if preview else " disabled"
    return f"""
        <h1>Agrega una foto</h1>
        <p class="lead">Muestra un solo objeto con buena luz.</p>
        <div class="two-column">
            <div class="photo photo-input" data-photo-area>
                <div class="photo-placeholder" data-placeholder{(" hidden" if preview else "")}>{icon("camera")}</div>
                <img data-photo-preview alt="Foto del residuo"{img_source}>
                <span class="photo-ready" data-photo-ready{ready}>{icon("check")} Foto lista</span>
                <video data-camera-video autoplay playsinline muted hidden></video>
                <div class="camera-controls" data-camera-controls hidden>
                    <button type="button" class="action outline" data-action="close-camera">Cerrar</button>
                    <button type="button" class="action primary" data-action="capture">Tomar foto</button>
                </div>
            </div>
            <div class="control-panel">
                <input type="file" accept="image/jpeg,image/png,image/webp" data-image-input hidden>
                <input type="file" accept="image/*" capture="environment" data-camera-input hidden>
                <div class="photo-actions">
                    <button type="button" class="action outline" data-action="open-camera">{icon("camera")} Cámara</button>
                    <button type="button" class="action outline" data-action="upload">{icon("upload")} Subir foto</button>
                </div>
                <p class="notice error" role="alert" data-photo-error hidden></p>
                <button type="button" class="action primary" data-action="analyze"{disabled}>Analizar foto</button>
                <p class="photo-note">La imagen se usa para estimar el material.</p>
            </div>
        </div>
    """


def result(analysis: dict, instructions: dict[str, str]) -> str:
    prediction = analysis["prediction"]
    category = prediction.category
    confidence = min(100, max(0, prediction.confidence * 100))
    display = f"{confidence:.0f} %"
    title = "Indicación de depósito" if category == "no_aceptado" else "Contenedor sugerido"
    return f"""
        <h1>Resultado</h1>
        <div class="two-column">
            <div class="photo result-photo"><img src="{photo_url(analysis["preview"])}" alt="Foto del residuo"></div>
            <div class="control-panel">
                <div class="material"><p>Material sugerido</p><h2>{escape(LABELS[category])}</h2></div>
                <div class="confidence">
                    <div><span>Confianza del modelo</span><strong>{display}</strong></div>
                    <progress value="{confidence:.2f}" max="100" aria-label="Confianza del modelo">{display}</progress>
                </div>
                <div class="container-card">
                    {icon("bin")}<div><span>{title}</span><strong>{escape(bin_name(instructions[category]))}</strong></div>
                </div>
                <button type="button" class="action primary" data-action="save">Confirmar y guardar</button>
                <button type="button" class="text-action" data-action="navigate" data-page="correccion">Corregir resultado</button>
            </div>
        </div>
    """


def correction(analysis: dict, instructions: dict[str, str]) -> str:
    prediction = analysis["prediction"]
    original = prediction.category
    options = []
    for category in MATERIAL_ORDER:
        checked = " checked" if category == original else ""
        target = escape(bin_name(instructions[category]))
        options.append(f"""
            <label class="material-option">
                <input type="radio" name="material" value="{category}" data-bin="{target}"{checked}>
                <span>{escape(LABELS[category])}</span>
            </label>
        """)
    return f"""
        <h1>Corregir resultado</h1>
        <div class="two-column">
            <div class="correction-overview">
                <div class="photo correction-photo">
                    <img src="{photo_url(analysis["preview"])}" alt="Foto del residuo">
                </div>
                <div class="suggestion"><span>Sugerencia de la IA</span>
                    <strong>{escape(LABELS[original])} · {prediction.confidence * 100:.0f} %</strong>
                </div>
            </div>
            <div class="control-panel">
                <fieldset class="materials" data-original="{original}">
                    <legend>¿De qué material es?</legend>
                    {"".join(options)}
                </fieldset>
                <p class="updated-bin" aria-live="polite">Contenedor actualizado ·
                    <span data-updated-bin>{escape(bin_name(instructions[original]))}</span>
                </p>
                <button type="button" class="action primary" data-action="save-correction" disabled>Guardar corrección</button>
            </div>
        </div>
    """


def retry(analysis: dict) -> str:
    return f"""
        <h1>Toma otra foto</h1>
        <div class="two-column">
            <div class="photo result-photo"><img src="{photo_url(analysis["preview"])}" alt="Foto del residuo"></div>
            <div class="control-panel">
                <div class="suggestion retry"><strong>No aceptado en la sede</strong>
                    <p>La confianza fue baja. Acerca el objeto y prueba con mejor luz.</p>
                </div>
                <button type="button" class="action primary" data-action="navigate" data-page="foto">Tomar o subir otra foto</button>
            </div>
        </div>
    """


def local_datetime(row) -> datetime:
    return datetime.fromisoformat(row["created_at"]).astimezone(LOCAL_TIME)


def history_view(site_name: str, rows: list, page_index: int, has_next: bool) -> str:
    site = ("la " + site_name[:1].lower() + site_name[1:]) if site_name.lower().startswith("sede ") else site_name
    groups = []
    for day, entries in groupby(rows, key=lambda row: local_datetime(row).date()):
        cards = []
        for row in entries:
            category = row["final_category"]
            corrected = row["corrected"]
            status = "Corregido" if corrected else "Confirmado"
            original = f' title="Sugerencia original · {escape(LABELS[row["prediction"]])}"' if corrected else ""
            cards.append(f"""
                <article class="history-card">
                    <span class="history-icon">{icon(MATERIAL_ICONS[category])}</span>
                    <div class="history-item">
                        <h3>{escape(LABELS[category])}</h3>
                        <span class="badge{(" corrected" if corrected else "")}"{original}>{status}</span>
                        <time datetime="{escape(row["created_at"])}">{local_datetime(row):%H:%M}</time>
                        <p>{escape(bin_name(row["instruction"]))}</p>
                    </div>
                </article>
            """)
        date = f"{day.day} de {MONTHS[day.month - 1]} de {day.year}"
        groups.append(f'<section class="history-group"><h2>{date}</h2>{"".join(cards)}</section>')
    pager = ""
    if page_index or has_next:
        previous = '<button type="button" class="text-action" data-action="history-page" data-step="-1">Más recientes</button>' if page_index else ""
        following = '<button type="button" class="text-action" data-action="history-page" data-step="1">Más antiguos</button>' if has_next else ""
        pager = f'<div class="pager">{previous}{following}</div>'
    entries = "".join(groups) or '<p class="notice">Todavía no hay clasificaciones guardadas.</p>'
    return f'<h1>Historial</h1><p class="lead">Consultas de {escape(site)}</p>{entries}{pager}'


def render_app(page: str, site_name: str, instructions: dict[str, str], state: dict, *, rows=None, has_next=False) -> str:
    analysis = state.get("analysis")
    if page == "foto":
        content = photo_form(state.get("draft_preview"))
    elif page == "resultado":
        content = result(analysis, instructions)
    elif page == "correccion":
        content = correction(analysis, instructions)
    elif page == "repetir":
        content = retry(analysis)
    elif page == "historial":
        content = history_view(site_name, rows or [], state.get("history_page", 0), has_next)
    else:
        content = home(site_name)
    notice, error = state.get("notice"), state.get("error")
    feedback = f'<p class="notice error" role="alert">{escape(error)}</p>' if error else ""
    if notice:
        feedback += f'<p class="notice" role="status">{escape(notice)}</p>'
    return f"""
        <div class="recicla-app" data-max-photo-bytes="{MAX_BYTES}">
            {header(page)}
            <main class="screen screen-{page}">{feedback}{content}</main>
            {navigation(page)}
        </div>
    """
