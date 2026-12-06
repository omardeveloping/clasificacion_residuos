import argparse
import hashlib
import os
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import urlopen

MODEL_REPO = "prithivMLmods/Augmented-Waste-Classifier-SigLIP2"
MODEL_REVISION = "d203b52311f70ac3245d5fb8345d88344bec138e"
MODEL_VERSION = f"siglip2-augmented-{MODEL_REVISION[:12]}"
MODEL_WEIGHTS = "model.safetensors"
MODEL_FILES = {
    "config.json": (915, "fb8a5db785c284f74c4611ba21e34dbfe063ab246b191001971a87e4f0db6e08"),
    "preprocessor_config.json": (394, "9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc"),
    MODEL_WEIGHTS: (371_592_608, "11d60d0db24713901fd72b86723a6724438d46aee34014afb5c575dac3ee7269"),
}
BLOCK_SIZE = 1024 * 1024


def model_directory() -> Path:
    default = Path(__file__).resolve().parents[1] / "models"
    return Path(os.getenv("RECICLA_MODEL_DIR", str(default)))


def verify_file(path: Path, size: int, sha256: str) -> None:
    if path.stat().st_size != size:
        raise ValueError(f"Tamaño inesperado para {path.name} en {MODEL_REVISION}.")
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(BLOCK_SIZE):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise ValueError(f"SHA-256 inesperado para {path.name} en {MODEL_REVISION}.")


def verify_model_files(directory: Path) -> None:
    for name, (size, sha256) in MODEL_FILES.items():
        verify_file(directory / name, size, sha256)


def download_file(path: Path, size: int, sha256: str) -> None:
    url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{path.name}"
    received = 0
    digest = hashlib.sha256()
    next_report = monotonic() + 5
    print(f"Descargando {path.name} ({size / 1e6:.2f} MB)…", flush=True)
    try:
        with urlopen(url, timeout=60) as response, path.open("wb") as target:
            while block := response.read1(BLOCK_SIZE):
                received += len(block)
                if received > size:
                    raise ValueError(f"La descarga de {path.name} excedió el tamaño publicado.")
                target.write(block)
                digest.update(block)
                now = monotonic()
                if now >= next_report:
                    print(f"{path.name}: {received / 1e6:.1f} de {size / 1e6:.1f} MB", flush=True)
                    next_report = now + 5
    except (OSError, HTTPException) as exc:
        raise OSError(f"Descarga de {path.name} incompleta tras {received / 1e6:.1f} MB: {exc}") from exc
    if received != size or digest.hexdigest() != sha256:
        raise ValueError(f"El archivo descargado {path.name} no coincide con {MODEL_REVISION}.")
    print(f"Archivo verificado: {path.name}", flush=True)


def fetch_model_files(directory: Path, *, require_local_weights: bool = False) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    download_files = MODEL_FILES.copy()
    if require_local_weights:
        verify_file(directory / MODEL_WEIGHTS, *download_files.pop(MODEL_WEIGHTS))
        print(f"Archivo local verificado: {MODEL_WEIGHTS}", flush=True)

    for name, (size, sha256) in download_files.items():
        target = directory / name
        try:
            verify_file(target, size, sha256)
            continue
        except (FileNotFoundError, ValueError):
            pass
        with TemporaryDirectory(dir=directory) as temporary:
            staged = Path(temporary) / name
            download_file(staged, size, sha256)
            staged.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepara los archivos fijados de SigLIP2.")
    parser.add_argument("directory", type=Path, nargs="?", default=model_directory())
    parser.add_argument(
        "--require-local-weights", action="store_true",
        help="Verifica los pesos locales y prepara la configuración.",
    )
    args = parser.parse_args()
    try:
        fetch_model_files(args.directory, require_local_weights=args.require_local_weights)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo preparar SigLIP2: {exc}\n")
