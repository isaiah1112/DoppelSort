from __future__ import annotations

import json as json_module
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from .embeddings import _deserialize_embedding

SCHEMA_VERSION = 2


def _create_faces_table(conn: sqlite3.Connection) -> None:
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


def _create_faces_table_v2(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE faces (
            id INTEGER PRIMARY KEY,
            image_path TEXT NOT NULL,
            bbox TEXT NOT NULL,
            embedding BLOB NOT NULL,
            embedding_norm REAL,
            timestamp INTEGER NOT NULL,
            content_hash TEXT,
            perceptual_hash TEXT,
            image_id INTEGER REFERENCES images(id) ON DELETE CASCADE,
            UNIQUE(image_id, embedding)
        )
        """
    )


def _create_face_indexes(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_image_path ON faces(image_path)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_content_hash ON faces(content_hash)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_perceptual_hash ON faces(perceptual_hash)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_image_id ON faces(image_id)")


def _read_schema_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def _migrate_duplicate_rows(conn: sqlite3.Connection) -> None:
    dedupe_key = _dedupe_key_expression(
        {row[1] for row in conn.execute("PRAGMA table_info(faces)").fetchall()}
    )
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


def _migrate_faces_to_v2(conn: sqlite3.Connection) -> None:
    _migrate_duplicate_rows(conn)
    conn.execute("ALTER TABLE faces RENAME TO faces_legacy")
    _create_faces_table_v2(conn)
    conn.execute(
        """
        INSERT OR IGNORE INTO faces (
            id, image_path, bbox, embedding, embedding_norm, timestamp,
            content_hash, perceptual_hash, image_id
        )
        SELECT
            id, image_path, bbox, embedding, embedding_norm, timestamp,
            content_hash, perceptual_hash,
            CASE WHEN image_id IN (SELECT id FROM images) THEN image_id ELSE NULL END
        FROM faces_legacy
        """
    )
    conn.execute("DROP TABLE faces_legacy")
    _create_face_indexes(conn)


def _migrate_schema(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA foreign_keys=ON")
    _ensure_image_schema(conn)
    _ensure_face_schema(conn)
    _ensure_index_meta_schema(conn)
    if _read_schema_version(conn) < 2:
        _migrate_faces_to_v2(conn)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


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
    _create_faces_table(conn)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(faces)").fetchall()}
    if "content_hash" not in columns:
        conn.execute("ALTER TABLE faces ADD COLUMN content_hash TEXT")
    if "perceptual_hash" not in columns:
        conn.execute("ALTER TABLE faces ADD COLUMN perceptual_hash TEXT")
    if "image_id" not in columns:
        conn.execute("ALTER TABLE faces ADD COLUMN image_id INTEGER")
    _create_face_indexes(conn)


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
    _migrate_schema(conn)
    if overwrite:
        conn.execute("DELETE FROM faces")
        conn.execute("DELETE FROM images")
        conn.execute("DELETE FROM index_meta")
    conn.commit()
    return conn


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
