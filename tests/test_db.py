"""Database summary and optimization tests."""

import sqlite3

import numpy as np
from click.testing import CliRunner
from support import create_faces_table, insert_face

from doppelsort.cli import main


def test_db_info_renders_summary(tmp_path) -> None:
    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn)
    insert_face(conn, "/tmp/a.jpg", np.array([1.0, 0.0, 0.0], dtype=np.float32), timestamp=123)
    insert_face(conn, "/tmp/b.jpg", np.array([0.0, 1.0, 0.0], dtype=np.float32), timestamp=456)
    conn.commit()
    conn.close()

    runner = CliRunner()
    result = runner.invoke(main, ["db", "info", str(db_path)])

    assert result.exit_code == 0
    assert "rows" in result.output.lower()
    assert "2" in result.output


def test_db_optimize_removes_duplicate_rows(tmp_path) -> None:
    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn)
    duplicate = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    insert_face(conn, "/tmp/a.jpg", duplicate, timestamp=123)
    insert_face(conn, "/tmp/a.jpg", duplicate, timestamp=456)
    conn.commit()
    conn.close()

    runner = CliRunner()
    result = runner.invoke(main, ["db", "optimize", str(db_path)])

    assert result.exit_code == 0
    assert "1" in result.output

    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    conn.close()
    assert count == 1


def test_db_info_summarizes_current_image_hash_metadata(tmp_path) -> None:
    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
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
    create_faces_table(conn, content_hash=True)
    conn.executemany(
        "INSERT INTO images (image_path, content_hash, timestamp) VALUES (?, ?, ?)",
        [
            ("/photos/a.jpg", "same-hash", 10),
            ("/photos/b.jpg", "same-hash", 20),
            ("/photos/c.jpg", "other-hash", 30),
        ],
    )
    embedding_a = np.array([1.0, 0.0], dtype=np.float32)
    embedding_b = np.array([0.0, 1.0], dtype=np.float32)
    insert_face(conn, "/photos/a.jpg", embedding_a, timestamp=10, content_hash="same-hash")
    insert_face(conn, "/photos/a.jpg", embedding_a, timestamp=20, content_hash="same-hash")
    insert_face(conn, "/photos/b.jpg", embedding_a, timestamp=30, content_hash="same-hash")
    insert_face(conn, "/photos/c.jpg", embedding_a, timestamp=40, content_hash="other-hash")
    insert_face(conn, "/photos/c.jpg", embedding_b, timestamp=50, content_hash="other-hash")
    conn.commit()
    conn.close()

    runner = CliRunner()
    result = runner.invoke(main, ["db", "info", str(db_path)])

    assert result.exit_code == 0
    assert "rows: 5" in result.output
    assert "unique_images: 3" in result.output
    assert "unique_embeddings: 2" in result.output
    assert "duplicate_groups: 1" in result.output
    assert "duplicate_rows: 2" in result.output
    assert "unique_content_hashes: 2" in result.output
    assert "duplicate_content_hashes: 1" in result.output
    assert "first_seen: 10" in result.output
    assert "last_seen: 50" in result.output


def test_db_optimize_deduplicates_by_content_hash_for_current_index(tmp_path) -> None:
    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn, content_hash=True)
    embedding_a = np.array([1.0, 0.0], dtype=np.float32)
    embedding_b = np.array([0.0, 1.0], dtype=np.float32)
    rows = [
        ("/photos/a.jpg", embedding_a, 10, "same-hash"),
        ("/photos/a.jpg", embedding_a, 20, "same-hash"),
        ("/photos/b.jpg", embedding_a, 30, "same-hash"),
        ("/photos/c.jpg", embedding_a, 40, "other-hash"),
        ("/photos/c.jpg", embedding_b, 50, "other-hash"),
    ]
    for image_path, embedding, timestamp, content_hash in rows:
        insert_face(conn, image_path, embedding, timestamp=timestamp, content_hash=content_hash)
    conn.commit()
    conn.close()

    runner = CliRunner()
    result = runner.invoke(main, ["db", "optimize", str(db_path)])

    assert result.exit_code == 0
    assert "Removed 2 duplicate rows" in result.output
    conn = sqlite3.connect(db_path)
    remaining_ids = conn.execute("SELECT id FROM faces ORDER BY id").fetchall()
    conn.close()
    assert remaining_ids == [(1,), (4,), (5,)]


def test_db_optimize_keeps_rows_with_null_content_hash_from_different_images(tmp_path) -> None:
    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn, content_hash=True)
    duplicate = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    insert_face(conn, "/photos/a.jpg", duplicate, timestamp=10)
    insert_face(conn, "/photos/b.jpg", duplicate, timestamp=20)
    conn.commit()
    conn.close()

    runner = CliRunner()
    result = runner.invoke(main, ["db", "optimize", str(db_path)])

    assert result.exit_code == 0
    assert "Removed 0 duplicate rows" in result.output
    conn = sqlite3.connect(db_path)
    remaining = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    conn.close()
    assert remaining == 2
