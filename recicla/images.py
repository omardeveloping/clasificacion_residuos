from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_SIZE = 160
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 40_000_000


def open_photo(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Elige una foto de hasta 12 MB.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Usa una foto JPG, PNG o WebP.")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Reduce la resolución de la foto o toma otra.")
            if min(image.size) < 64:
                raise ValueError("La foto es muy pequeña. Toma otra más cerca del residuo.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("La foto no se pudo abrir. Toma o sube otra.") from exc


def model_pixels(photo: Image.Image) -> np.ndarray:
    fitted = ImageOps.pad(
        photo, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR,
        color=(255, 255, 255),
    )
    return np.asarray(fitted, dtype=np.uint8)


def preview_photo(photo: Image.Image) -> bytes:
    preview = photo.copy()
    preview.thumbnail((850, 850))
    buffer = BytesIO()
    preview.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()
