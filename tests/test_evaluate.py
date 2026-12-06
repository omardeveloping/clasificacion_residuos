import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

import evaluate
from recicla.model import Classifier
from recicla.site import CLASS_IDS


def save_photo(directory: Path, category: str, number: int) -> None:
    folder = directory / category
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (number, 0, 0)).save(folder / f"{number}.png")


class EvaluationTests(unittest.TestCase):
    def test_cli_calibrates_on_validation_and_reports_rejections_on_test(self):
        predictions = [
            ("plastico", .90),
            ("plastico", .80),
            ("metal", .40),
            ("vidrio", .90),
            ("no_aceptado", .80),
            ("plastico", .90),
            ("metal", .40),
            ("no_aceptado", .90),
        ]

        def score(photo):
            category, confidence = predictions[photo.getpixel((0, 0))[0]]
            probabilities = np.full(len(CLASS_IDS), (1 - confidence) / (len(CLASS_IDS) - 1))
            probabilities[CLASS_IDS.index(category)] = confidence
            return probabilities

        classifier = Classifier(score, .60, "fixture")
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            validation, test, output = root / "validacion", root / "prueba", root / "informe.json"
            for number, category in enumerate(("plastico", "plastico", "vidrio", "no_aceptado"), 1):
                save_photo(validation, category, number)
            for number, category in enumerate(("plastico", "vidrio", "no_aceptado"), 5):
                save_photo(test, category, number)
            args = ["evaluate.py", "--validacion", str(validation), "--prueba", str(test), "--output", str(output)]
            with patch.object(sys, "argv", args), patch.object(
                evaluate, "load_pretrained_classifier", return_value=classifier,
            ) as load, patch("builtins.print"):
                evaluate.main()
            load.assert_called_once_with()
            report = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(report["threshold"], .45)
        self.assertEqual(report["validation"]["coverage"], .75)
        self.assertAlmostEqual(report["test"]["coverage"], 2 / 3)
        self.assertEqual(report["test"]["accepted_accuracy"], 1.0)
        self.assertEqual(report["test"]["confusion_matrix_with_rejection"][CLASS_IDS.index("vidrio")][-1], 1)
        self.assertGreaterEqual(report["test"]["latency_ms"]["p95"], report["test"]["latency_ms"]["p50"])

    def test_detects_identical_photos_across_partitions(self):
        classifier = Classifier(lambda _photo: np.full(len(CLASS_IDS), 1 / len(CLASS_IDS)), .60, "fixture")
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            validation, test = root / "validacion", root / "prueba"
            save_photo(validation, "vidrio", 9)
            save_photo(test, "vidrio", 9)
            _, _, _, hashes = evaluate.score_partition(validation, classifier)
            with self.assertRaisesRegex(ValueError, "tanto en validación como en prueba"):
                evaluate.score_partition(test, classifier, hashes)
