"""Shared builders for DoppelSort tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

DEFAULT_BBOX = '{"x": 1, "y": 2, "w": 3, "h": 4}'


def create_faces_table(conn: sqlite3.Connection, *, content_hash: bool = False) -> None:
    """Create a legacy-compatible ``faces`` table."""
    columns = [
        "id INTEGER PRIMARY KEY",
        "image_path TEXT NOT NULL",
        "bbox TEXT NOT NULL",
        "embedding BLOB NOT NULL",
        "embedding_norm REAL",
        "timestamp INTEGER NOT NULL",
    ]
    if content_hash:
        columns.append("content_hash TEXT")
    conn.execute(f"CREATE TABLE faces ({', '.join(columns)})")


def insert_face(
    conn: sqlite3.Connection,
    image_path: str | Path,
    embedding: np.ndarray,
    *,
    bbox: str = DEFAULT_BBOX,
    norm: float = 1.0,
    timestamp: int = 123,
    content_hash: str | None = None,
) -> None:
    """Insert a face row into a table created by :func:`create_faces_table`."""
    columns = "image_path, bbox, embedding, embedding_norm, timestamp"
    values: list[object] = [
        str(image_path),
        bbox,
        np.asarray(embedding, dtype=np.float32).tobytes(),
        norm,
        timestamp,
    ]
    if content_hash is not None:
        columns += ", content_hash"
        values.append(content_hash)
    placeholders = ", ".join("?" for _ in values)
    conn.execute(f"INSERT INTO faces ({columns}) VALUES ({placeholders})", values)


def patch_single_face(monkeypatch, embedding: np.ndarray) -> None:
    """Make ``DeepFace.represent`` return one face with a fixed embedding."""
    embedding_copy = np.asarray(embedding, dtype=np.float32)
    monkeypatch.setattr(
        "doppelsort.embeddings.DeepFace.represent",
        lambda **kwargs: [{"embedding": embedding_copy}],
    )
