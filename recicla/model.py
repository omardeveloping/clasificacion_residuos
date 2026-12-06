from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from recicla.site import CLASS_IDS, ROOT

MODEL_DIR = ROOT / "artifacts"


@dataclass(frozen=True)
class Prediction:
    category: str
    confidence: float
    threshold: float
    model_version: str

    @property
    def needs_another_photo(self) -> bool:
        return self.confidence < self.threshold


@dataclass(frozen=True)
class Classifier:
    score_photo: Callable[[Image.Image], np.ndarray]
    threshold: float
    version: str
    output_categories: tuple[str, ...] = CLASS_IDS

    def probabilities(self, photo: Image.Image) -> np.ndarray:
        scores = np.asarray(self.score_photo(photo), dtype=np.float64)
        if (
            scores.shape != (len(self.output_categories),)
            or not np.isfinite(scores).all()
            or not ((0 <= scores) & (scores <= 1)).all()
            or not np.isclose(scores.sum(), 1, atol=1e-5)
        ):
            raise ValueError("El modelo devolvió un resultado inválido.")

        probabilities = dict.fromkeys(CLASS_IDS, 0.0)
        for category, score in zip(self.output_categories, scores, strict=True):
            probabilities[category] += float(score)
        return np.fromiter(probabilities.values(), dtype=np.float64)

    def predict(self, photo: Image.Image) -> Prediction:
        scores = self.probabilities(photo)
        index = int(np.argmax(scores))
        confidence = min(float(scores[index]), 1.0)
        return Prediction(CLASS_IDS[index], confidence, self.threshold, self.version)
