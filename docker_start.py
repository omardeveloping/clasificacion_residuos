import os
import sys

from recicla.model_assets import MODEL_VERSION, model_directory, verify_model_files
from recicla.site import ROOT


def main() -> None:
    try:
        verify_model_files(model_directory())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"No se pudo preparar el modelo: {exc}") from exc

    print(f"Modelo listo ({MODEL_VERSION}). Iniciando Recicla en la sede.")
    os.execv(sys.executable, [
        sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
        "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true",
    ])


if __name__ == "__main__":
    main()
