import os

from recicla.model import Classifier
from recicla.model_assets import MODEL_VERSION, model_directory, verify_model_files

SOURCE_CATEGORIES = {
    "Battery": "no_aceptado",
    "Biological": "no_aceptado",
    "Cardboard": "papel_carton",
    "Clothes": "no_aceptado",
    "Glass": "vidrio",
    "Metal": "metal",
    "Paper": "papel_carton",
    "Plastic": "plastico",
    "Shoes": "no_aceptado",
    "Trash": "no_aceptado",
}


def confidence_threshold() -> float:
    threshold = float(os.getenv("RECICLA_REJECT_THRESHOLD", "0.60"))
    if not 0 <= threshold <= 1:
        raise ValueError("RECICLA_REJECT_THRESHOLD debe estar entre 0 y 1.")
    return threshold


def load_pretrained_classifier() -> Classifier:
    directory = model_directory()
    threshold = confidence_threshold()
    verify_model_files(directory)

    import torch
    from transformers import SiglipForImageClassification, SiglipImageProcessor

    processor = SiglipImageProcessor.from_pretrained(directory, local_files_only=True)
    model = SiglipForImageClassification.from_pretrained(
        directory, local_files_only=True, use_safetensors=True,
    ).to("cpu").eval()

    labels = tuple(model.config.id2label[index] for index in range(model.config.num_labels))
    if len(labels) != len(SOURCE_CATEGORIES) or set(labels) != set(SOURCE_CATEGORIES):
        raise ValueError("SigLIP2 devolvió un mapa de etiquetas distinto de la revisión fijada.")
    output_categories = tuple(SOURCE_CATEGORIES[label] for label in labels)

    def score_photo(photo):
        with torch.inference_mode():
            inputs = processor(images=photo.convert("RGB"), return_tensors="pt")
            logits = model(**inputs).logits
            return logits.softmax(dim=-1)[0].float().cpu().numpy()

    return Classifier(score_photo, threshold, MODEL_VERSION, output_categories)
