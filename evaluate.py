import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from recicla.dataset import read_samples
from recicla.evaluation import choose_threshold, evaluate
from recicla.images import open_photo
from recicla.model import Classifier
from recicla.pretrained import load_pretrained_classifier
from recicla.site import CLASS_IDS, ROOT


def score_partition(
    directory: Path, classifier: Classifier, validation_hashes: frozenset[str] = frozenset(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, frozenset[str]]:
    if not directory.is_dir():
        raise ValueError(f"La carpeta de fotos no existe: {directory}")
    targets, probabilities, timings = [], [], []
    seen: dict[str, str] = {}
    for name, category, data in read_samples(directory):
        digest = hashlib.sha256(data).hexdigest()
        if digest in validation_hashes:
            raise ValueError(f"La foto {name} aparece tanto en validación como en prueba.")
        if digest in seen:
            if seen[digest] != category:
                raise ValueError(f"La foto {name} tiene etiquetas distintas en {directory}.")
            continue
        seen[digest] = category
        started = perf_counter()
        try:
            scores = classifier.probabilities(open_photo(data))
        except ValueError as exc:
            raise ValueError(f"Error al procesar {name}: {exc}") from exc
        timings.append((perf_counter() - started) * 1_000)
        targets.append(CLASS_IDS.index(category))
        probabilities.append(scores)
    if not targets:
        raise ValueError(f"No hay fotos etiquetadas en {directory}.")
    return (
        np.asarray(targets, dtype=np.int64), np.stack(probabilities),
        np.asarray(timings), frozenset(seen),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibra y evalúa SigLIP2 con fotos de la sede.")
    parser.add_argument("--validacion", type=Path, required=True, help="Carpeta para calibrar el umbral.")
    parser.add_argument("--prueba", type=Path, required=True, help="Carpeta independiente para la métrica final.")
    parser.add_argument("--min-coverage", type=float, default=.70, help="Fracción mínima aceptada en validación.")
    parser.add_argument("--output", type=Path, default=ROOT / ".recicla" / "evaluacion-siglip2.json")
    args = parser.parse_args()
    if not 0 < args.min_coverage <= 1:
        parser.error("--min-coverage debe ser mayor que 0 y menor o igual a 1.")

    try:
        import torch

        started = perf_counter()
        classifier = load_pretrained_classifier()
        load_ms = (perf_counter() - started) * 1_000
        started = perf_counter()
        classifier.probabilities(Image.new("RGB", (224, 224)))
        warmup_ms = (perf_counter() - started) * 1_000

        valid_y, valid_scores, _, validation_hashes = score_partition(args.validacion, classifier)
        threshold = choose_threshold(valid_y, valid_scores, args.min_coverage)
        test_y, test_scores, timings, _ = score_partition(args.prueba, classifier, validation_hashes)
        test = evaluate(test_y, test_scores, threshold)
        test["latency_ms"] = {
            "mean": float(timings.mean()),
            "p50": float(np.percentile(timings, 50)),
            "p95": float(np.percentile(timings, 95)),
        }
        report = {
            "model_version": classifier.version,
            "class_order": list(CLASS_IDS),
            "rejection_column": "repetir_foto",
            "threshold": threshold,
            "minimum_validation_coverage": args.min_coverage,
            "environment": {
                "device": "cpu",
                "platform": platform.platform(),
                "logical_cpus": os.cpu_count(),
                "torch_threads": torch.get_num_threads(),
                "torch_version": str(torch.__version__),
            },
            "model_load_ms": load_ms,
            "warmup_ms": warmup_ms,
            "validation": evaluate(valid_y, valid_scores, threshold),
            "test": test,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Evaluación incompleta: {exc}\n")

    print(f"Exactitud en prueba: {test['accuracy']:.1%} ({test['count']} fotos)")
    print(f"Cobertura: {test['coverage']:.1%}. Latencia mediana: {test['latency_ms']['p50']:.1f} ms.")
    print(f"RECICLA_REJECT_THRESHOLD={threshold:.2f}")
    print(f"Informe: {args.output}")


if __name__ == "__main__":
    main()
