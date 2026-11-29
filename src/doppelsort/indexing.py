from __future__ import annotations

import json as json_module
import logging
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click
import numpy as np

from . import embeddings
from .db import _create_face_index_db, _read_index_meta, _write_index_meta
from .hashing import _compute_content_hash, _compute_perceptual_hash, _perceptual_hash_distance
from .models import ScanStats

logger = logging.getLogger(__name__)


def _precompute_hashes(
    candidates: list[Path],
    near_duplicate_threshold: int,
    workers: int,
) -> list[tuple[Path, str, str | None, os.stat_result]]:
    def compute(path: Path) -> tuple[Path, str, str | None, os.stat_result]:
        content_hash = _compute_content_hash(path)
        perceptual_hash = (
            _compute_perceptual_hash(path) if near_duplicate_threshold else None
        )
        return path, content_hash, perceptual_hash, path.stat()

    if workers <= 1:
        return [compute(path) for path in candidates]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(compute, candidates))


def _index_target_directory_into_conn(
    conn: sqlite3.Connection,
    target_dir: Path,
    *,
    model_name: str,
    detector_backend: str,
    near_duplicate_threshold: int = 0,
    workers: int = 4,
) -> ScanStats:
    if not target_dir.exists():
        raise FileNotFoundError(f"Target directory not found: {target_dir}")
    if not target_dir.is_dir():
        raise NotADirectoryError(f"Target path is not a directory: {target_dir}")

    candidates = embeddings._list_candidate_images(target_dir)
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
    known_perceptual_hashes = [
        str(row[0])
        for row in conn.execute(
            "SELECT perceptual_hash FROM images WHERE perceptual_hash IS NOT NULL"
        ).fetchall()
    ]

    prepared = _precompute_hashes(candidates, near_duplicate_threshold, workers)

    stats = ScanStats()
    pending_face_rows: list[tuple[str, str, bytes, float, int, str | None, str | None, int | None]] = []
    with click.progressbar(prepared, label=f"Indexing {target_dir.name}") as progress:
        for image_path, content_hash, perceptual_hash, file_stat in progress:
            if file_stat.st_size == 0:
                stats.failed += 1
                stats.errors.append(f"{image_path}: empty image file")
                logger.warning("Skipping empty image file: %s", image_path)
                continue

            existing_image = conn.execute(
                "SELECT id FROM images WHERE content_hash = ? LIMIT 1",
                (content_hash,),
            ).fetchone()
            if content_hash and existing_image is not None:
                stats.skipped_duplicate += 1
                continue

            if perceptual_hash and any(
                _perceptual_hash_distance(perceptual_hash, known) <= near_duplicate_threshold
                for known in known_perceptual_hashes
            ):
                stats.skipped_near_duplicate += 1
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
            if perceptual_hash:
                known_perceptual_hashes.append(perceptual_hash)
            image_row = conn.execute(
                "SELECT id FROM images WHERE image_path = ? LIMIT 1",
                (str(image_path),),
            ).fetchone()
            image_id_value = int(image_row[0]) if image_row is not None else None

            try:
                faces = embeddings._extract_face_entries(
                    image_path, model_name=model_name, detector_backend=detector_backend
                )
            except Exception as exc:
                stats.failed += 1
                stats.errors.append(f"{image_path}: {exc}")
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
                        embeddings._serialize_embedding(embedding),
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
    near_duplicate_threshold: int = 0,
    workers: int = 4,
) -> ScanStats:
    conn = _create_face_index_db(db_path, overwrite=overwrite)
    try:
        stats = _index_target_directory_into_conn(
            conn,
            target_dir,
            model_name=model_name,
            detector_backend=detector_backend,
            near_duplicate_threshold=near_duplicate_threshold,
            workers=workers,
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
    near_duplicate_threshold: int = 0,
    workers: int = 4,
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
                near_duplicate_threshold=near_duplicate_threshold,
                workers=workers,
            )
            conn.commit()
        return stats
    finally:
        conn.close()
