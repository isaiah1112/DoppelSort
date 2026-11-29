from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from .models import SUPPORTED_IMAGE_SUFFIXES

os.environ.setdefault("DEEPFACE_LOG_LEVEL", str(logging.ERROR))
from deepface import DeepFace


def _normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    array = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm > 0.0:
        array = array / norm
    return array.astype(np.float32)


def _list_candidate_images(target_dir: Path) -> list[Path]:
    candidates: list[Path] = []
    for root, dirnames, filenames in os.walk(target_dir, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = Path(root) / name
            if path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES:
                candidates.append(path)
    return sorted(candidates, key=lambda path: str(path))


def _extract_face_entries(
    image_path: Path,
    model_name: str,
    detector_backend: str,
) -> list[dict[str, Any]]:
    result = DeepFace.represent(
        img_path=str(image_path),
        model_name=model_name,
        detector_backend=detector_backend,
        enforce_detection=True,
        align=True,
    )

    if isinstance(result, dict):
        payload = [result]
    elif isinstance(result, list) and result and isinstance(result[0], dict):
        payload = result
    elif isinstance(result, list):
        payload = [{"embedding": result}]
    else:
        payload = []

    faces: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        embedding = item.get("embedding")
        if embedding is None:
            continue

        arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            continue

        bbox = item.get("facial_area") or item.get("bbox") or {"x": 0, "y": 0, "w": 0, "h": 0}
        faces.append({"embedding": _normalize_embedding(arr), "bbox": bbox})

    return faces


def _bbox_area(bbox: object) -> float:
    if not isinstance(bbox, dict):
        return 0.0
    try:
        return float(bbox.get("w", 0)) * float(bbox.get("h", 0))
    except (TypeError, ValueError):
        return 0.0


def _select_primary_face(faces: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose one representative face, preferring the largest detected region."""
    if not faces:
        raise ValueError("At least one detected face is required to select the primary face.")
    return max(faces, key=lambda face: _bbox_area(face.get("bbox")))


def _serialize_embedding(embedding: np.ndarray) -> bytes:
    return _normalize_embedding(embedding).tobytes()


def _deserialize_embedding(blob: bytes) -> np.ndarray:
    return _normalize_embedding(np.frombuffer(blob, dtype=np.float32))
