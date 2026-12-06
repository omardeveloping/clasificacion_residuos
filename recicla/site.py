import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "plastico": "Plástico",
    "papel_carton": "Papel y cartón",
    "vidrio": "Vidrio",
    "metal": "Metal",
    "no_aceptado": "No aceptado en la sede",
}
CLASS_IDS = tuple(LABELS)


def load_site(path: Path = ROOT / "config" / "sede.json") -> tuple[str, dict[str, str]]:
    config = json.loads(path.read_text(encoding="utf-8"))
    name = config["nombre"].strip()
    instructions = {key: value.strip() for key, value in config["indicaciones"].items()}
    if not name or instructions.keys() != LABELS.keys() or not all(instructions.values()):
        raise ValueError("La sede debe tener un nombre y una indicación por categoría.")
    return name, instructions
