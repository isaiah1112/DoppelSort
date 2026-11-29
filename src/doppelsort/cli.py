from __future__ import annotations

import hashlib
import json as json_module
import logging
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click
import numpy as np

os.environ.setdefault("DEEPFACE_LOG_LEVEL", str(logging.ERROR))
from deepface import DeepFace

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# DeepFace's published cosine-distance thresholds. A pair is considered a match
# when the cosine distance between embeddings is at or below the model's value.
MODEL_COSINE_DISTANCE_THRESHOLDS: dict[str, float] = {
    "VGG-Face": 0.68,
    "Facenet": 0.40,
    "Facenet512": 0.30,
    "OpenFace": 0.10,
    "DeepFace": 0.23,
    "DeepID": 0.015,
    "ArcFace": 0.68,
    "Dlib": 0.07,
    "SFace": 0.593,
    "GhostFaceNet": 0.65,
}
DEFAULT_MATCH_THRESHOLD = 0.68


def _normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    array = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if norm > 0.0:
        array = array / norm
    return array.astype(np.float32)


def _warn_if_cpu_only() -> None:
    try:
        import tensorflow as tf
    except Exception:
        return

    try:
        gpus = tf.config.list_physical_devices("GPU")
    except (AttributeError, RuntimeError, ValueError):
        gpus = []

    if not gpus:
        click.echo(
            "Warning: TensorFlow is running on CPU because no GPU device was detected. Performance may be slower.",
            err=True,
        )


def _list_candidate_images(target_dir: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in target_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        ),
        key=lambda path: str(path),
    )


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


def _compute_content_hash(image_path: Path) -> str:
    digest = hashlib.sha256()
    with image_path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compute_perceptual_hash(image_path: Path) -> str | None:
    try:
        from PIL import Image
    except Exception:
        return None

    try:
        with Image.open(image_path) as image:
            image = image.convert("L").resize((8, 8), getattr(Image, "Resampling", Image).LANCZOS)
            pixels = np.asarray(image, dtype=np.float32)
    except Exception:
        return None

    mean_value = float(pixels.mean())
    bits = (pixels > mean_value).astype(np.uint8).flatten()
    hash_value = int("".join(str(bit) for bit in bits), 2)
    return f"{hash_value:064x}"


def _ensure_image_schema(conn: sqlite3.Connection) -> None:
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "images" not in tables:
        conn.execute(
            """
            CREATE TABLE images (
                id INTEGER PRIMARY KEY,
                image_path TEXT NOT NULL UNIQUE,
                content_hash TEXT,
                perceptual_hash TEXT,
                timestamp INTEGER NOT NULL,
                file_size INTEGER,
                mtime INTEGER
            )
            """
        )

    image_columns = {row[1] for row in conn.execute("PRAGMA table_info(images)").fetchall()}
    if "content_hash" not in image_columns:
        conn.execute("ALTER TABLE images ADD COLUMN content_hash TEXT")
    if "perceptual_hash" not in image_columns:
        conn.execute("ALTER TABLE images ADD COLUMN perceptual_hash TEXT")
    if "timestamp" not in image_columns:
        conn.execute("ALTER TABLE images ADD COLUMN timestamp INTEGER NOT NULL DEFAULT 0")
    if "file_size" not in image_columns:
        conn.execute("ALTER TABLE images ADD COLUMN file_size INTEGER")
    if "mtime" not in image_columns:
        conn.execute("ALTER TABLE images ADD COLUMN mtime INTEGER")

    conn.execute("CREATE INDEX IF NOT EXISTS idx_images_content_hash ON images(content_hash)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_images_perceptual_hash ON images(perceptual_hash)")


def _ensure_face_schema(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(faces)").fetchall()}
    if "content_hash" not in columns:
        conn.execute("ALTER TABLE faces ADD COLUMN content_hash TEXT")
    if "perceptual_hash" not in columns:
        conn.execute("ALTER TABLE faces ADD COLUMN perceptual_hash TEXT")
    if "image_id" not in columns:
        conn.execute("ALTER TABLE faces ADD COLUMN image_id INTEGER")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_image_path ON faces(image_path)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_content_hash ON faces(content_hash)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_perceptual_hash ON faces(perceptual_hash)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_image_id ON faces(image_id)")


def _ensure_index_meta_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )


def _read_index_meta(conn: sqlite3.Connection) -> dict[str, str]:
    table_names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "index_meta" not in table_names:
        return {}
    return {str(key): str(value) for key, value in conn.execute("SELECT key, value FROM index_meta").fetchall()}


def _read_index_meta_at(db_path: Path) -> dict[str, str]:
    conn = sqlite3.connect(db_path)
    try:
        return _read_index_meta(conn)
    finally:
        conn.close()


def _write_index_meta(conn: sqlite3.Connection, *, model_name: str, embedding_dim: int | None) -> None:
    _ensure_index_meta_schema(conn)
    values = {"model_name": model_name}
    if embedding_dim is not None:
        values["embedding_dim"] = str(embedding_dim)
    conn.executemany(
        "INSERT INTO index_meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        list(values.items()),
    )


def _create_face_index_db(db_path: Path, *, overwrite: bool = False) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY,
            image_path TEXT NOT NULL,
            bbox TEXT NOT NULL,
            embedding BLOB NOT NULL,
            embedding_norm REAL,
            timestamp INTEGER NOT NULL,
            content_hash TEXT,
            perceptual_hash TEXT,
            image_id INTEGER
        )
        """
    )
    _ensure_image_schema(conn)
    _ensure_face_schema(conn)
    _ensure_index_meta_schema(conn)
    if overwrite:
        conn.execute("DELETE FROM faces")
        conn.execute("DELETE FROM images")
        conn.execute("DELETE FROM index_meta")
    return conn


@dataclass
class ScanStats:
    indexed: int = 0
    skipped_duplicate: int = 0
    no_face: int = 0
    failed: int = 0

    def __add__(self, other: "ScanStats") -> "ScanStats":
        return ScanStats(
            indexed=self.indexed + other.indexed,
            skipped_duplicate=self.skipped_duplicate + other.skipped_duplicate,
            no_face=self.no_face + other.no_face,
            failed=self.failed + other.failed,
        )


def _index_target_directory_into_conn(
    conn: sqlite3.Connection,
    target_dir: Path,
    *,
    model_name: str,
    detector_backend: str,
) -> ScanStats:
    if not target_dir.exists():
        raise FileNotFoundError(f"Target directory not found: {target_dir}")
    if not target_dir.is_dir():
        raise NotADirectoryError(f"Target path is not a directory: {target_dir}")

    candidates = _list_candidate_images(target_dir)
    if not candidates:
        raise ValueError(f"No supported image files were found in {target_dir}")

    meta = _read_index_meta(conn)
    indexed_model = meta.get("model_name")
    if indexed_model and indexed_model != model_name:
        raise ValueError(
            f"Index was built with model '{indexed_model}', but '{model_name}' was requested. "
            "Rescan with --overwrite or use the model that created the index."
        )
    embedding_dim = int(meta["embedding_dim"]) if meta.get("embedding_dim") else None

    stats = ScanStats()
    pending_face_rows: list[tuple[str, str, bytes, float, int, str | None, str | None, int | None]] = []
    with click.progressbar(candidates, label=f"Indexing {target_dir.name}") as progress:
        for image_path in progress:
            content_hash = _compute_content_hash(image_path)
            perceptual_hash = _compute_perceptual_hash(image_path)
            file_stat = image_path.stat()

            existing_image = conn.execute(
                "SELECT id FROM images WHERE content_hash = ? LIMIT 1",
                (content_hash,),
            ).fetchone()
            if content_hash and existing_image is not None:
                stats.skipped_duplicate += 1
                continue

            conn.execute(
                """
                INSERT INTO images (image_path, content_hash, perceptual_hash, timestamp, file_size, mtime)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(image_path) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    perceptual_hash = excluded.perceptual_hash,
                    timestamp = excluded.timestamp,
                    file_size = excluded.file_size,
                    mtime = excluded.mtime
                """,
                (
                    str(image_path),
                    content_hash,
                    perceptual_hash,
                    int(time.time()),
                    file_stat.st_size,
                    int(file_stat.st_mtime),
                ),
            )
            image_row = conn.execute(
                "SELECT id FROM images WHERE image_path = ? LIMIT 1",
                (str(image_path),),
            ).fetchone()
            image_id_value = int(image_row[0]) if image_row is not None else None

            try:
                faces = _extract_face_entries(image_path, model_name=model_name, detector_backend=detector_backend)
            except Exception as exc:
                stats.failed += 1
                logger.warning("Failed to extract faces from %s: %s", image_path, exc)
                continue

            if not faces:
                stats.no_face += 1
                logger.debug("No face detected in %s", image_path)
                continue

            for face in faces:
                embedding = face["embedding"]
                face_dim = int(np.asarray(embedding).shape[0])
                if embedding_dim is None:
                    embedding_dim = face_dim
                elif embedding_dim != face_dim:
                    raise ValueError(
                        f"Embedding dimension {face_dim} does not match the index dimension {embedding_dim}."
                    )
                bbox = face["bbox"]
                pending_face_rows.append(
                    (
                        str(image_path),
                        json_module.dumps(bbox, sort_keys=True),
                        _serialize_embedding(embedding),
                        float(np.linalg.norm(embedding)),
                        int(time.time()),
                        content_hash,
                        perceptual_hash,
                        image_id_value,
                    )
                )

            if len(pending_face_rows) >= 128:
                conn.executemany(
                    """
                    INSERT INTO faces (image_path, bbox, embedding, embedding_norm, timestamp, content_hash, perceptual_hash, image_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    pending_face_rows,
                )
                stats.indexed += len(pending_face_rows)
                pending_face_rows.clear()

    if pending_face_rows:
        conn.executemany(
            """
            INSERT INTO faces (image_path, bbox, embedding, embedding_norm, timestamp, content_hash, perceptual_hash, image_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            pending_face_rows,
        )
        stats.indexed += len(pending_face_rows)
        pending_face_rows.clear()

    _write_index_meta(conn, model_name=model_name, embedding_dim=embedding_dim)
    return stats


def index_target_directory(
    target_dir: Path,
    db_path: Path,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
    overwrite: bool = True,
) -> ScanStats:
    conn = _create_face_index_db(db_path, overwrite=overwrite)
    try:
        stats = _index_target_directory_into_conn(
            conn,
            target_dir,
            model_name=model_name,
            detector_backend=detector_backend,
        )
        conn.commit()
        return stats
    finally:
        conn.close()


def index_target_directories(
    target_dirs: list[Path],
    db_path: Path,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
    overwrite: bool = True,
) -> ScanStats:
    if not target_dirs:
        raise ValueError("At least one target directory is required.")

    conn = _create_face_index_db(db_path, overwrite=overwrite)
    stats = ScanStats()
    try:
        for target_dir in target_dirs:
            stats = stats + _index_target_directory_into_conn(
                conn,
                target_dir,
                model_name=model_name,
                detector_backend=detector_backend,
            )
            conn.commit()
        return stats
    finally:
        conn.close()


def _load_db_face_matrix(
    db_path: Path,
) -> tuple[np.ndarray, list[int], list[str], list[dict[str, Any]]]:
    if not db_path.exists():
        raise FileNotFoundError(f"Face database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT id, image_path, bbox, embedding FROM faces"
        ).fetchall()
    finally:
        conn.close()

    embeddings: list[np.ndarray] = []
    record_ids: list[int] = []
    paths: list[str] = []
    bboxes: list[dict[str, Any]] = []
    for record_id, image_path, bbox_json, embedding_blob in rows:
        if not embedding_blob:
            continue

        arr = _deserialize_embedding(embedding_blob)
        if arr.size == 0:
            continue

        embeddings.append(np.asarray(arr, dtype=np.float32))
        record_ids.append(int(record_id))
        paths.append(str(image_path))
        bboxes.append(json_module.loads(bbox_json) if bbox_json else {})

    if not embeddings:
        return np.empty((0, 0), dtype=np.float32), [], [], []

    matrix = np.vstack(embeddings)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32), record_ids, paths, bboxes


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
    source = _normalize_embedding(source_embedding)
    candidate = _normalize_embedding(candidate_embedding)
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

    source_faces = _extract_face_entries(
        image_path=source_image,
        model_name=model_name,
        detector_backend=detector_backend,
    )
    if not source_faces:
        raise ValueError(
            "No valid face was detected in the source image. Check that the source image contains a detectable portrait."
        )

    source_embedding = _select_primary_face(source_faces)["embedding"]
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

    source_vector = _normalize_embedding(np.asarray(source_embedding, dtype=np.float32))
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

    candidates = _list_candidate_images(target_dir)
    if not candidates:
        raise ValueError(f"No supported image files were found in {target_dir}")

    matches: list[dict[str, object]] = []
    for target_image in candidates:
        try:
            result = DeepFace.verify(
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

    source_faces = _extract_face_entries(
        image_path=source_image,
        model_name=model_name,
        detector_backend=detector_backend,
    )
    target_faces = _extract_face_entries(
        image_path=target_image,
        model_name=model_name,
        detector_backend=detector_backend,
    )
    if not source_faces or not target_faces:
        raise ValueError(
            "No valid faces were detected in the source or target image. Check that both images contain detectable portraits."
        )

    source_embedding = _select_primary_face(source_faces)["embedding"]
    target_embedding = _select_primary_face(target_faces)["embedding"]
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


def _dedupe_key_expression(face_columns: set[str]) -> str:
    """Return the SQL expression used to group duplicate face rows."""
    if "content_hash" in face_columns:
        return "COALESCE(content_hash, image_path)"
    return "image_path"


def get_db_summary(db_path: Path) -> dict[str, int | str | None]:
    if not db_path.exists():
        raise FileNotFoundError(f"Face database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        face_columns = {row[1] for row in conn.execute("PRAGMA table_info(faces)").fetchall()}
        image_columns = {row[1] for row in conn.execute("PRAGMA table_info(images)").fetchall()} if "images" in {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        } else set()

        row_count = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        unique_images = conn.execute("SELECT COUNT(DISTINCT image_path) FROM faces").fetchone()[0]
        unique_embeddings = conn.execute("SELECT COUNT(DISTINCT embedding) FROM faces").fetchone()[0]
        dedupe_key = _dedupe_key_expression(face_columns)
        duplicate_groups, duplicate_rows = conn.execute(
            f"SELECT COUNT(*), COALESCE(SUM(dup_count - 1), 0) "
            f"FROM (SELECT COUNT(*) AS dup_count FROM faces GROUP BY {dedupe_key}, embedding HAVING COUNT(*) > 1)"
        ).fetchone()
        unique_content_hashes = None
        duplicate_content_hashes = None
        if "content_hash" in face_columns:
            unique_content_hashes = conn.execute(
                "SELECT COUNT(DISTINCT content_hash) FROM faces WHERE content_hash IS NOT NULL"
            ).fetchone()[0]
            duplicate_content_hashes = conn.execute(
                "SELECT COUNT(*) FROM (SELECT content_hash, COUNT(*) AS dup_count FROM faces WHERE content_hash IS NOT NULL GROUP BY content_hash HAVING dup_count > 1)"
            ).fetchone()[0]
        if "content_hash" in image_columns:
            unique_content_hashes = conn.execute(
                "SELECT COUNT(DISTINCT content_hash) FROM images WHERE content_hash IS NOT NULL"
            ).fetchone()[0]
            duplicate_content_hashes = conn.execute(
                "SELECT COUNT(*) FROM (SELECT content_hash, COUNT(*) AS dup_count FROM images WHERE content_hash IS NOT NULL GROUP BY content_hash HAVING dup_count > 1)"
            ).fetchone()[0]
        index_meta = _read_index_meta(conn)
        timestamp_min = conn.execute("SELECT MIN(timestamp) FROM faces").fetchone()[0]
        timestamp_max = conn.execute("SELECT MAX(timestamp) FROM faces").fetchone()[0]
    finally:
        conn.close()

    return {
        "rows": int(row_count),
        "unique_images": int(unique_images),
        "unique_embeddings": int(unique_embeddings),
        "duplicate_groups": int(duplicate_groups),
        "duplicate_rows": int(duplicate_rows),
        "unique_content_hashes": int(unique_content_hashes) if unique_content_hashes is not None else None,
        "duplicate_content_hashes": int(duplicate_content_hashes) if duplicate_content_hashes is not None else None,
        "model_name": index_meta.get("model_name"),
        "embedding_dim": int(index_meta["embedding_dim"]) if index_meta.get("embedding_dim") else None,
        "first_seen": int(timestamp_min) if timestamp_min is not None else None,
        "last_seen": int(timestamp_max) if timestamp_max is not None else None,
    }


def optimize_db(db_path: Path) -> dict[str, int | str]:
    if not db_path.exists():
        raise FileNotFoundError(f"Face database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(faces)").fetchall()}
        before_rows = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        dedupe_key = _dedupe_key_expression(columns)
        duplicate_groups, duplicate_rows = conn.execute(
            f"SELECT COUNT(*), COALESCE(SUM(dup_count - 1), 0) "
            f"FROM (SELECT COUNT(*) AS dup_count FROM faces GROUP BY {dedupe_key}, embedding HAVING COUNT(*) > 1)"
        ).fetchone()

        conn.execute(
            f"""
            DELETE FROM faces
            WHERE id IN (
                SELECT id FROM (
                    SELECT id, ROW_NUMBER() OVER (
                        PARTITION BY {dedupe_key}, embedding ORDER BY id
                    ) AS row_number
                    FROM faces
                )
                WHERE row_number > 1
            )
            """
        )
        conn.commit()
        after_rows = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    finally:
        conn.close()

    return {
        "removed_rows": int(before_rows - after_rows),
        "duplicate_groups": int(duplicate_groups),
        "duplicate_rows": int(duplicate_rows),
        "rows_after": int(after_rows),
    }


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Match a source portrait against indexed candidate faces or build a face index from a target directory.",
)
def main() -> None:
    """CLI entry point for indexing and matching portraits."""
    return


@main.group("db")
def db() -> None:
    """Inspect or maintain the SQLite face index."""
    return


@db.command("info")
@click.argument("db_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def db_info(db_path: Path) -> None:
    """Print summary information about the face database."""
    try:
        summary = get_db_summary(db_path)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Database: {db_path}")
    click.echo(f"rows: {summary['rows']}")
    click.echo(f"unique_images: {summary['unique_images']}")
    click.echo(f"unique_embeddings: {summary['unique_embeddings']}")
    click.echo(f"duplicate_groups: {summary['duplicate_groups']}")
    click.echo(f"duplicate_rows: {summary['duplicate_rows']}")
    click.echo(f"model_name: {summary['model_name']}")
    click.echo(f"embedding_dim: {summary['embedding_dim']}")
    if summary["unique_content_hashes"] is not None:
        click.echo(f"unique_content_hashes: {summary['unique_content_hashes']}")
    if summary["duplicate_content_hashes"] is not None:
        click.echo(f"duplicate_content_hashes: {summary['duplicate_content_hashes']}")
    if summary["first_seen"] is not None:
        click.echo(f"first_seen: {summary['first_seen']}")
    if summary["last_seen"] is not None:
        click.echo(f"last_seen: {summary['last_seen']}")


@db.command("optimize")
@click.argument("db_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def db_optimize(db_path: Path) -> None:
    """Remove duplicate face rows while keeping the earliest record for each image + embedding."""
    try:
        result = optimize_db(db_path)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Removed {result['removed_rows']} duplicate rows from {db_path}")
    click.echo(f"Duplicate groups: {result['duplicate_groups']}")
    click.echo(f"Rows after optimization: {result['rows_after']}")


@main.command("scan")
@click.argument("target_dirs", nargs=-1, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--db-path",
    default="faces.db",
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Destination SQLite database path for the face index.",
)
@click.option(
    "--model-name",
    default="ArcFace",
    show_default=True,
    help="DeepFace embedding model to use while indexing target portraits.",
)
@click.option(
    "--detector-backend",
    default="retinaface",
    show_default=True,
    type=click.Choice(["retinaface", "mtcnn", "opencv", "ssd", "dlib", "mediapipe"], case_sensitive=False),
    help="Detector backend used to find faces in the target image set.",
)
@click.option(
    "--overwrite/--append",
    default=True,
    show_default=True,
    help="Clear the existing index before scanning or append new faces to the database.",
)
def scan(
    target_dirs: tuple[Path, ...],
    db_path: Path,
    model_name: str,
    detector_backend: str,
    overwrite: bool,
) -> None:
    """Scan one or more directories of portraits and create or extend a SQLite face index."""
    _warn_if_cpu_only()
    if not target_dirs:
        raise click.UsageError("At least one target directory is required.")

    try:
        stats = index_target_directories(
            target_dirs=list(target_dirs),
            db_path=db_path,
            model_name=model_name,
            detector_backend=detector_backend,
            overwrite=overwrite,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Indexed {stats.indexed} faces into {db_path}")
    if stats.skipped_duplicate:
        click.echo(f"Skipped {stats.skipped_duplicate} duplicate images")
    if stats.no_face:
        click.echo(f"No face detected in {stats.no_face} images", err=True)
    if stats.failed:
        click.echo(f"Failed to process {stats.failed} images", err=True)


@main.command("compare")
@click.argument("source_image", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("target_image", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--model-name",
    default="ArcFace",
    show_default=True,
    help="DeepFace embedding model to use for the comparison.",
)
@click.option(
    "--detector-backend",
    default="retinaface",
    show_default=True,
    type=click.Choice(["retinaface", "mtcnn", "opencv", "ssd", "dlib", "mediapipe"], case_sensitive=False),
    help="Detector backend used to find faces in the source and target images.",
)
@click.option(
    "--by-similarity/--by-distance",
    default=True,
    help="Rank the comparison by the highest similarity score or the lowest distance value (lower distance is better).",
)
@click.option(
    "--threshold",
    default=None,
    type=click.FloatRange(0.0, 2.0),
    help="Cosine-distance threshold for the match decision (default: per-model threshold).",
)
@click.option(
    "--json",
    is_flag=True,
    default=False,
    help="Emit the result as JSON instead of a text row.",
)
def compare(
    source_image: Path,
    target_image: Path,
    model_name: str,
    detector_backend: str,
    by_similarity: bool,
    threshold: float | None,
    json: bool,
) -> None:
    """Compare two portraits and report their similarity and distance scores."""
    _warn_if_cpu_only()
    sort_by = "similarity" if by_similarity else "distance"
    try:
        results = compare_images(
            source_image=source_image,
            target_image=target_image,
            model_name=model_name,
            detector_backend=detector_backend,
            sort_by=sort_by,
            threshold=threshold,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if json:
        click.echo(json_module.dumps(results, indent=2))
        return

    for idx, result in enumerate(results, start=1):
        click.echo(_format_result_line(idx, result))


@main.command("match")
@click.argument("source_image", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--db-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="SQLite face index created by the scan command.",
)
@click.option(
    "--top-n",
    default=5,
    show_default=True,
    type=click.IntRange(1),
    help="Return the N closest matches from the SQLite database.",
)
@click.option(
    "--model-name",
    default="ArcFace",
    show_default=True,
    help="DeepFace embedding model to use for the source image comparison.",
)
@click.option(
    "--detector-backend",
    default="retinaface",
    show_default=True,
    type=click.Choice(["retinaface", "mtcnn", "opencv", "ssd", "dlib", "mediapipe"], case_sensitive=False),
    help="Detector backend used to find the face in the source image.",
)
@click.option(
    "--by-similarity/--by-distance",
    default=True,
    help="Rank matches by the highest similarity score or the lowest distance value (lower distance is better).",
)
@click.option(
    "--threshold",
    default=None,
    type=click.FloatRange(0.0, 2.0),
    help="Cosine-distance threshold for the match decision (default: per-model threshold).",
)
@click.option(
    "--json",
    is_flag=True,
    default=False,
    help="Emit the results as JSON instead of a text table.",
)
def match(
    source_image: Path,
    db_path: Path,
    top_n: int,
    model_name: str,
    detector_backend: str,
    by_similarity: bool,
    threshold: float | None,
    json: bool,
) -> None:
    """Match a source portrait against faces already indexed in SQLite."""
    _warn_if_cpu_only()
    sort_by = "similarity" if by_similarity else "distance"
    try:
        results = match_source_to_db(
            source_image=source_image,
            db_path=db_path,
            top_n=top_n,
            model_name=model_name,
            detector_backend=detector_backend,
            sort_by=sort_by,
            threshold=threshold,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if json:
        click.echo(json_module.dumps(results, indent=2))
        return

    for idx, result in enumerate(results, start=1):
        click.echo(_format_result_line(idx, result))


if __name__ == "__main__":
    main()
