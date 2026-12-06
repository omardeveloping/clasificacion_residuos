import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from zipfile import BadZipFile

import numpy as np

from recicla.dataset import TRASHNET_URL, download_trashnet, load_dataset, stratified_split
from recicla.evaluation import choose_threshold, evaluate
from recicla.images import IMAGE_SIZE
from recicla.model import MODEL_DIR
from recicla.site import CLASS_IDS, ROOT


def build_model(keras):
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype="uint8")
    augmentation = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(.08, fill_mode="nearest"),
        keras.layers.RandomZoom(.12),
        keras.layers.RandomContrast(.15),
    ])
    pixels = keras.layers.Rescaling(1 / 127.5, offset=-1)(augmentation(inputs))
    base = keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), weights="imagenet", include_top=False,
    )
    base.trainable = False
    features = base(pixels, training=False)
    pooled = keras.layers.GlobalAveragePooling2D()(features)
    outputs = keras.layers.Dense(len(CLASS_IDS), activation="softmax")(
        keras.layers.Dropout(.2)(pooled),
    )
    return keras.Model(inputs, outputs), base


def train_model(images, targets, split, head_epochs: int, fine_tune_epochs: int, seed: int):
    import tensorflow as tf
    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    model, base = build_model(keras)
    train_indices = split["train"]
    validation_indices = split["validation"]
    training = tf.data.Dataset.from_tensor_slices(
        (images[train_indices], targets[train_indices]),
    ).shuffle(len(train_indices), seed=seed).batch(32).prefetch(tf.data.AUTOTUNE)
    validation = tf.data.Dataset.from_tensor_slices(
        (images[validation_indices], targets[validation_indices]),
    ).batch(32).prefetch(tf.data.AUTOTUNE)
    counts = np.bincount(targets[train_indices], minlength=len(CLASS_IDS))
    class_weights = {index: float(np.sqrt(counts.max() / count))
                     for index, count in enumerate(counts)}

    def fit(epochs: int, learning_rate: float):
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate),
            loss="sparse_categorical_crossentropy", metrics=["accuracy"],
        )
        return model.fit(
            training, validation_data=validation, epochs=epochs, class_weight=class_weights,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=2, restore_best_weights=True,
            )],
        )

    head = fit(head_epochs, 1e-3)
    if fine_tune_epochs:
        head_weights = model.get_weights()
        base.trainable = True
        for index, layer in enumerate(base.layers):
            layer.trainable = (index >= len(base.layers) - 30
                               and not isinstance(layer, keras.layers.BatchNormalization))
        fine_tuning = fit(fine_tune_epochs, 1e-5)
        if min(fine_tuning.history["val_loss"]) >= min(head.history["val_loss"]):
            model.set_weights(head_weights)
    return model


def publish(model, directory: Path, threshold: float, metrics: dict, records: list[dict]):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        stage = Path(temporary)
        model_path = stage / "modelo.keras"
        model.save(model_path)
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        version = f"mobilenetv2-{digest[:12]}"
        metadata = {
            "version": version,
            "sha256": digest,
            "classes": list(CLASS_IDS),
            "image_size": IMAGE_SIZE,
            "threshold": threshold,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        reports = {
            f"{version}-metricas.json": metrics | {"model_version": version},
            f"{version}-particiones.json": records,
            "metadata.json": metadata,
        }
        for name, contents in reports.items():
            (stage / name).write_text(
                json.dumps(contents, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
            )
        model_path.replace(directory / f"{version}.keras")
        # El manifiesto pasa a apuntar a la versión nueva cuando todos sus archivos existen.
        for name in reports:
            (stage / name).replace(directory / name)
    return version


def main():
    parser = argparse.ArgumentParser(description="Entrena y evalúa el clasificador de residuos.")
    parser.add_argument("--dataset", type=Path, help="Carpeta de fotos por clase o ZIP local.")
    parser.add_argument("--artifacts", type=Path, default=MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.fine_tune_epochs < 0:
        parser.error("Usa al menos una época y cero o más épocas de ajuste fino.")

    dataset_path = args.dataset or (ROOT / ".recicla" / "dataset-resized.zip")
    try:
        if args.dataset is None and not dataset_path.exists():
            print("Descargando TrashNet…", flush=True)
            download_trashnet(dataset_path)
        images, targets, records = load_dataset(dataset_path)
        split = stratified_split(targets, args.seed)
    except URLError as exc:
        parser.exit(1, f"No se pudo descargar TrashNet: {exc.reason}\nUsa --dataset con una copia local.\n")
    except (BadZipFile, OSError, ValueError) as exc:
        parser.exit(1, f"No se pudo preparar el conjunto de imágenes: {exc}\n")
    for partition, indices in split.items():
        for index in indices:
            records[index]["partition"] = partition

    model = train_model(images, targets, split, args.epochs, args.fine_tune_epochs, args.seed)
    validation_indices, test_indices = split["validation"], split["test"]
    validation_probabilities = model.predict(images[validation_indices], verbose=0)
    threshold = choose_threshold(targets[validation_indices], validation_probabilities)
    test_probabilities = model.predict(images[test_indices], verbose=0)
    test_results = evaluate(targets[test_indices], test_probabilities, threshold)
    metrics = {
        "dataset": TRASHNET_URL if args.dataset is None else "Conjunto local",
        "seed": args.seed,
        "class_order": list(CLASS_IDS),
        "partition_sizes": {name: int(len(indices)) for name, indices in split.items()},
        "threshold": threshold,
        "validation": evaluate(targets[validation_indices], validation_probabilities, threshold),
        "test": test_results,
    }
    version = publish(model, args.artifacts, threshold, metrics, records)
    print(f"Exactitud en prueba: {test_results['accuracy']:.1%} ({test_results['count']} fotos)")
    print(f"F1 macro: {test_results['macro_f1']:.3f}. Cobertura: {test_results['coverage']:.1%}.")
    print(f"Resultados: {args.artifacts / f'{version}-metricas.json'}")


if __name__ == "__main__":
    main()
