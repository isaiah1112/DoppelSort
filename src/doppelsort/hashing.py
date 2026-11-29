from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def _compute_content_hash(image_path: Path) -> str:
    digest = hashlib.sha256()
    with image_path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compute_perceptual_hash(image_path: Path) -> str | None:
    try:
        from PIL import Image, ImageOps
    except Exception:
        return None

    try:
        with Image.open(image_path) as opened:
            oriented = ImageOps.exif_transpose(opened)
            resampling = getattr(Image, "Resampling", Image)
            resized = oriented.convert("L").resize((8, 8), resampling.LANCZOS)
            pixels = np.asarray(resized, dtype=np.float32)
    except Exception:
        return None

    mean_value = float(pixels.mean())
    bits = (pixels > mean_value).astype(np.uint8).flatten()
    packed = np.packbits(bits).tobytes()
    return f"{int.from_bytes(packed, 'big'):064x}"


def _perceptual_hash_distance(left: str, right: str) -> int:
    return int(left, 16).__xor__(int(right, 16)).bit_count()
