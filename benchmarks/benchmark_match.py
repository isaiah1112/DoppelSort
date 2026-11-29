"""Synthetic benchmark for SQLite-backed cosine matching.

Run from the repository root:

    .venv/bin/python benchmarks/benchmark_match.py --count 100000 --dim 512
"""

from __future__ import annotations

import argparse
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np


def build_db(db_path: Path, count: int, dim: int) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE faces (
            id INTEGER PRIMARY KEY,
            image_path TEXT NOT NULL,
            bbox TEXT NOT NULL,
            embedding BLOB NOT NULL,
            embedding_norm REAL,
            timestamp INTEGER NOT NULL
        )
        """
    )
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(count, dim)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    rows = [(f"/photos/{index}.jpg", "{}", vector.tobytes(), 1.0, index) for index, vector in enumerate(vectors)]
    conn.executemany(
        "INSERT INTO faces (image_path, bbox, embedding, embedding_norm, timestamp) VALUES (?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()


def match_once(db_path: Path, query: np.ndarray, top_n: int) -> np.ndarray:
    conn = sqlite3.connect(db_path)
    try:
        blobs = conn.execute("SELECT embedding FROM faces").fetchall()
    finally:
        conn.close()

    matrix = np.vstack([np.frombuffer(blob[0], dtype=np.float32) for blob in blobs])
    with np.errstate(all="ignore"):
        scores = matrix @ query
    return np.lexsort((1.0 - scores, -scores))[:top_n]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "faces.db"
        build_db(db_path, args.count, args.dim)

        rng = np.random.default_rng(1)
        query = rng.normal(size=args.dim).astype(np.float32)
        query /= np.linalg.norm(query)

        timings: list[float] = []
        for _ in range(args.runs):
            start = time.perf_counter()
            match_once(db_path, query, args.top_n)
            timings.append(time.perf_counter() - start)

    print(
        f"count={args.count} dim={args.dim} "
        f"mean={np.mean(timings):.4f}s min={np.min(timings):.4f}s"
    )


if __name__ == "__main__":
    main()
