from __future__ import annotations

from pathlib import Path

import numpy as np

from .db import _load_db_face_matrix, _read_index_meta_at
from . import embeddings
from .models import DEFAULT_MATCH_THRESHOLD, MODEL_COSINE_DISTANCE_THRESHOLDS


def _to_similarity_percent(similarity: float) -> float:
    return round(max(0.0, min(100.0, float(similarity) * 100.0)), 2)


def _to_distance_percent(similarity: float) -> float:
    return round(max(0.0, min(100.0, (1.0 - float(similarity)) * 100.0)), 2)


def _resolve_threshold(model_name: str, threshold: float | None) -> float:
    if threshold is not None:
        return float(threshold)
    return MODEL_COSINE_DISTANCE_THRESHOLDS.get(model_name, DEFAULT_MATCH_THRESHOLD)


def _score_embeddings(source_embedding: np.ndarray, candidate_embedding: np.ndarray) -> tuple[float, float]:
    """Return cosine distance and cosine similarity for two embeddings."""
    source = embeddings._normalize_embedding(source_embedding)
    candidate = embeddings._normalize_embedding(candidate_embedding)
    similarity = float(np.dot(source, candidate))
    similarity = max(-1.0, min(1.0, similarity))
    return 1.0 - similarity, similarity


def _format_result_line(index: int, result: dict[str, object]) -> str:
    match_label = "yes" if result.get("is_match") else "no"
    return (
        f"{index}. {result['path']} | distance={result['distance']}% "
        f"| similarity={result['similarity']}% | match={match_label}"
    )


def _sort_match_rows(rows: list[dict[str, object]], sort_by: str) -> list[dict[str, object]]:
    normalized_sort = sort_by.lower()
    if normalized_sort not in {"similarity", "distance"}:
        raise ValueError("sort_by must be either 'similarity' or 'distance'")

    if normalized_sort == "distance":
        # Lower distance is better when ranking by distance.
        return sorted(rows, key=lambda item: (float(item["_raw_distance"]), -float(item["_raw_similarity"])))

    return sorted(rows, key=lambda item: (-float(item["_raw_similarity"]), float(item["_raw_distance"])))


def match_source_to_db(
    source_image: Path,
    db_path: Path,
    top_n: int = 5,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
    sort_by: str = "similarity",
    threshold: float | None = None,
) -> list[dict[str, object]]:
    if not source_image.exists():
        raise FileNotFoundError(f"Source image not found: {source_image}")

    source_faces = embeddings._extract_face_entries(
        image_path=source_image,
        model_name=model_name,
        detector_backend=detector_backend,
    )
    if not source_faces:
        raise ValueError(
            "No valid face was detected in the source image. Check that the source image contains a detectable portrait."
        )

    source_embedding = embeddings._select_primary_face(source_faces)["embedding"]
    match_threshold = _resolve_threshold(model_name, threshold)
    db_meta = _read_index_meta_at(db_path)
    indexed_model = db_meta.get("model_name")
    if indexed_model and indexed_model != model_name:
        raise ValueError(
            f"Index was built with model '{indexed_model}', but '{model_name}' was requested. "
            "Use the model that created the index or rescan with --overwrite."
        )
    indexed_dim = db_meta.get("embedding_dim")
    if indexed_dim and int(indexed_dim) != int(np.asarray(source_embedding).shape[0]):
        raise ValueError(
            f"Index embeddings have dimension {indexed_dim}, but model '{model_name}' produced "
            f"{int(np.asarray(source_embedding).shape[0])}."
        )
    matrix, record_ids, paths, bboxes = _load_db_face_matrix(db_path)
    if matrix.size == 0:
        raise ValueError(f"No face embeddings were found in the SQLite database: {db_path}")

    source_vector = embeddings._normalize_embedding(np.asarray(source_embedding, dtype=np.float32))
    if matrix.shape[1] != source_vector.shape[0]:
        raise ValueError(
            f"Index embeddings have dimension {matrix.shape[1]}, but model '{model_name}' produced "
            f"{source_vector.shape[0]}."
        )

    with np.errstate(all="ignore"):
        similarities = matrix @ source_vector
    np.clip(similarities, -1.0, 1.0, out=similarities)
    distances = 1.0 - similarities

    normalized_sort = sort_by.lower()
    if normalized_sort not in {"similarity", "distance"}:
        raise ValueError("sort_by must be either 'similarity' or 'distance'")
    if normalized_sort == "distance":
        order = np.lexsort((-similarities, distances))
    else:
        order = np.lexsort((distances, -similarities))

    scored_matches: list[dict[str, object]] = []
    for index in order[:top_n]:
        position = int(index)
        distance = float(distances[position])
        similarity = float(similarities[position])
        scored_matches.append(
            {
                "id": record_ids[position],
                "path": paths[position],
                "bbox": bboxes[position],
                "distance": _to_distance_percent(similarity),
                "similarity": _to_similarity_percent(similarity),
                "is_match": bool(distance <= match_threshold),
            }
        )
    return scored_matches


def find_top_matches(
    source_image: Path,
    target_dir: Path,
    top_n: int = 5,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
    sort_by: str = "similarity",
) -> list[dict[str, object]]:
    if not source_image.exists():
        raise FileNotFoundError(f"Source image not found: {source_image}")
    if not target_dir.exists():
        raise FileNotFoundError(f"Target directory not found: {target_dir}")
    if not target_dir.is_dir():
        raise NotADirectoryError(f"Target path is not a directory: {target_dir}")

    candidates = embeddings._list_candidate_images(target_dir)
    if not candidates:
        raise ValueError(f"No supported image files were found in {target_dir}")

    matches: list[dict[str, object]] = []
    for target_image in candidates:
        try:
            result = embeddings.DeepFace.verify(
                img1_path=str(source_image),
                img2_path=str(target_image),
                model_name=model_name,
                detector_backend=detector_backend,
                enforce_detection=True,
            )
        except Exception:
            continue

        distance = float(result.get("distance", 1.0))
        similarity = max(0.0, 1.0 - distance)
        matches.append(
            {
                "path": str(target_image),
                "distance": _to_distance_percent(similarity),
                "similarity": _to_similarity_percent(similarity),
                "_raw_distance": distance,
                "_raw_similarity": similarity,
            }
        )

    if not matches:
        raise ValueError(
            "No valid face matches were found. Check that the source and target images contain detectable faces."
        )

    matches = _sort_match_rows(matches, sort_by)

    for item in matches:
        item.pop("_raw_distance", None)
        item.pop("_raw_similarity", None)
    return matches[:top_n]


def compare_images(
    source_image: Path,
    target_image: Path,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
    sort_by: str = "similarity",
    threshold: float | None = None,
) -> list[dict[str, object]]:
    if not source_image.exists():
        raise FileNotFoundError(f"Source image not found: {source_image}")
    if not target_image.exists():
        raise FileNotFoundError(f"Target image not found: {target_image}")

    source_faces = embeddings._extract_face_entries(
        image_path=source_image,
        model_name=model_name,
        detector_backend=detector_backend,
    )
    target_faces = embeddings._extract_face_entries(
        image_path=target_image,
        model_name=model_name,
        detector_backend=detector_backend,
    )
    if not source_faces or not target_faces:
        raise ValueError(
            "No valid faces were detected in the source or target image. Check that both images contain detectable portraits."
        )

    source_embedding = embeddings._select_primary_face(source_faces)["embedding"]
    target_embedding = embeddings._select_primary_face(target_faces)["embedding"]
    match_threshold = _resolve_threshold(model_name, threshold)
    distance, similarity = _score_embeddings(source_embedding, target_embedding)

    result: list[dict[str, object]] = [
        {
            "path": str(target_image),
            "distance": _to_distance_percent(similarity),
            "similarity": _to_similarity_percent(similarity),
            "is_match": bool(distance <= match_threshold),
            "_raw_distance": distance,
            "_raw_similarity": similarity,
        }
    ]

    result = _sort_match_rows(result, sort_by)
    for item in result:
        item.pop("_raw_distance", None)
        item.pop("_raw_similarity", None)
    return result
