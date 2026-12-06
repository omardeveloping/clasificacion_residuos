import hashlib
import random
from pathlib import Path, PurePath, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from recicla.images import model_pixels, open_photo
from recicla.site import CLASS_IDS

TRASHNET_URL = (
    "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
)
TRASHNET_CLASSES = {
    "plastic": "plastico",
    "paper": "papel_carton",
    "cardboard": "papel_carton",
    "glass": "vidrio",
    "metal": "metal",
    "trash": "no_aceptado",
}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def download_trashnet(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        downloaded = Path(temporary) / "dataset.zip"
        with urlopen(TRASHNET_URL, timeout=60) as response, downloaded.open("wb") as target:
            while block := response.read(1024 * 1024):
                target.write(block)
        with ZipFile(downloaded) as dataset:
            if not dataset.namelist():
                raise ValueError("El archivo descargado está vacío.")
        downloaded.replace(path)


def is_dataset_image(path: PurePath) -> bool:
    return (
        path.suffix.lower() in EXTENSIONS
        and "__MACOSX" not in path.parts
        and not path.name.startswith("._")
    )


def read_samples(source: Path):
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            category = TRASHNET_CLASSES.get(path.parent.name, path.parent.name)
            if category in CLASS_IDS and is_dataset_image(relative) and path.is_file():
                yield relative.as_posix(), category, path.read_bytes()
    else:
        with ZipFile(source) as dataset:
            for entry in sorted(dataset.infolist(), key=lambda item: item.filename):
                path = PurePosixPath(entry.filename)
                category = TRASHNET_CLASSES.get(path.parent.name, path.parent.name)
                if category in CLASS_IDS and is_dataset_image(path) and not entry.is_dir():
                    yield entry.filename, category, dataset.read(entry)


def load_dataset(source: Path) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    # Agrupar por hash evita que una copia exacta aparezca en dos particiones.
    samples = {}
    ambiguous = set()
    for name, category, content in read_samples(source):
        digest = hashlib.sha256(content).hexdigest()
        if digest in samples:
            if samples[digest][1] != category:
                ambiguous.add(digest)
            continue
        try:
            pixels = model_pixels(open_photo(content))
        except ValueError as exc:
            raise ValueError(f"Imagen inválida en el conjunto: {name}: {exc}") from exc
        samples[digest] = (name, category, pixels)

    records, images, targets = [], [], []
    for digest, (name, category, pixels) in samples.items():
        if digest in ambiguous:
            continue
        records.append({"path": name, "class": category, "sha256": digest})
        images.append(pixels)
        targets.append(CLASS_IDS.index(category))
    if not samples or not records:
        raise ValueError("No se encontraron fotos en las carpetas de las cinco categorías.")
    return np.stack(images), np.asarray(targets, dtype=np.int32), records


def stratified_split(targets: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    split = {"train": [], "validation": [], "test": []}
    randomizer = random.Random(seed)
    for index, category in enumerate(CLASS_IDS):
        positions = np.flatnonzero(targets == index).tolist()
        if len(positions) < 3:
            raise ValueError(f"La categoría {category} requiere al menos tres fotos diferentes.")
        randomizer.shuffle(positions)
        holdout = max(1, round(.15 * len(positions)))
        split["test"].extend(positions[:holdout])
        split["validation"].extend(positions[holdout:2 * holdout])
        split["train"].extend(positions[2 * holdout:])
    for positions in split.values():
        randomizer.shuffle(positions)
    return {name: np.asarray(positions, dtype=np.int32) for name, positions in split.items()}
