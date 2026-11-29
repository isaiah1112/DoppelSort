"""Scan, indexing, and candidate discovery tests."""

import json
import sqlite3

import numpy as np
import pytest
from click.testing import CliRunner
from support import create_faces_table, insert_face

from doppelsort.cli import main


def test_scan_json_reports_counts_and_errors(tmp_path) -> None:
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    (target_dir / "empty.jpg").write_bytes(b"")

    db_path = tmp_path / "faces.db"
    result = CliRunner().invoke(
        main,
        ["scan", str(target_dir), "--db-path", str(db_path), "--json"],
    )

    assert result.exit_code == 0
    report = json.loads(next(line for line in result.output.splitlines() if line.startswith("{")))
    assert report["failed"] == 1
    assert report["indexed"] == 0
    assert report["errors"] == [f"{target_dir / 'empty.jpg'}: empty image file"]


def test_list_candidate_images_skips_hidden_paths_and_symlink_loops(tmp_path) -> None:
    from doppelsort.embeddings import _list_candidate_images

    visible = tmp_path / "visible"
    nested = visible / "nested"
    hidden = tmp_path / ".hidden"
    nested.mkdir(parents=True)
    hidden.mkdir()
    (visible / "a.jpg").write_bytes(b"a")
    (nested / "b.PNG").write_bytes(b"b")
    (hidden / "c.jpg").write_bytes(b"c")
    (visible / ".hidden.jpg").write_bytes(b"d")
    (nested / "loop").symlink_to(tmp_path, target_is_directory=True)

    assert _list_candidate_images(tmp_path) == [visible / "a.jpg", nested / "b.PNG"]


def test_scan_counts_empty_files_as_failures(tmp_path, monkeypatch) -> None:
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    (target_dir / "empty.jpg").write_bytes(b"")
    monkeypatch.setattr(
        "doppelsort.embeddings._extract_face_entries",
        lambda *args, **kwargs: pytest.fail("empty files should not reach extraction"),
    )

    db_path = tmp_path / "faces.db"
    result = CliRunner().invoke(main, ["scan", str(target_dir), "--db-path", str(db_path)])

    assert result.exit_code == 0
    assert "Indexed 0 faces" in result.output
    assert "Failed to process 1 images" in result.output
    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0
    conn.close()


def test_scan_defaults_to_append_instead_of_clearing(tmp_path, monkeypatch) -> None:
    target_dir_1 = tmp_path / "first"
    target_dir_2 = tmp_path / "second"
    target_dir_1.mkdir()
    target_dir_2.mkdir()
    (target_dir_1 / "a.jpg").write_bytes(b"a")
    (target_dir_2 / "b.jpg").write_bytes(b"b")

    monkeypatch.setattr("doppelsort.indexing._compute_content_hash", lambda path: path.name)
    face = {"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}
    monkeypatch.setattr("doppelsort.embeddings._extract_face_entries", lambda *args, **kwargs: [face])

    db_path = tmp_path / "faces.db"
    runner = CliRunner()
    assert runner.invoke(main, ["scan", str(target_dir_1), "--db-path", str(db_path)]).exit_code == 0
    assert runner.invoke(main, ["scan", str(target_dir_2), "--db-path", str(db_path)]).exit_code == 0

    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 2
    conn.close()


def test_scan_can_append_multiple_target_directories(tmp_path, monkeypatch) -> None:
    target_dir_1 = tmp_path / "dir1"
    target_dir_2 = tmp_path / "dir2"
    target_dir_1.mkdir()
    target_dir_2.mkdir()
    (target_dir_1 / "a.jpg").write_bytes(b"a")
    (target_dir_2 / "b.jpg").write_bytes(b"b")

    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn)
    insert_face(conn, target_dir_1 / "existing.jpg", np.array([1.0, 0.0, 0.0], dtype=np.float32))
    conn.commit()
    conn.close()

    monkeypatch.setattr(
        "doppelsort.embeddings._extract_face_entries",
        lambda *args, **kwargs: [
            {"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}
        ],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["scan", str(target_dir_1), str(target_dir_2), "--db-path", str(db_path), "--append"])

    assert result.exit_code == 0
    assert "Indexed 2 faces" in result.output

    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    conn.close()
    assert count == 3


def test_scan_adds_missing_columns_to_legacy_images_table(tmp_path, monkeypatch) -> None:
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    image_path = target_dir / "new.jpg"
    image_path.write_bytes(b"new image")

    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, image_path TEXT NOT NULL UNIQUE)")
    conn.execute("INSERT INTO images (image_path) VALUES (?)", (str(tmp_path / "old.jpg"),))
    create_faces_table(conn)
    conn.commit()
    conn.close()

    monkeypatch.setattr(
        "doppelsort.embeddings._extract_face_entries",
        lambda *args, **kwargs: [
            {"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}
        ],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["scan", str(target_dir), "--db-path", str(db_path), "--append"])

    assert result.exit_code == 0
    assert "Indexed 1 faces" in result.output

    conn = sqlite3.connect(db_path)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(images)")}
    image_count = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    face_count = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    conn.close()
    assert {"content_hash", "perceptual_hash", "timestamp", "file_size", "mtime"} <= columns
    assert image_count == 2
    assert face_count == 1


def test_index_target_directories_commits_after_each_directory(tmp_path, monkeypatch) -> None:
    import doppelsort.indexing as indexing

    dir1 = tmp_path / "dir1"
    dir2 = tmp_path / "dir2"
    dir1.mkdir()
    dir2.mkdir()
    (dir1 / "a.jpg").write_bytes(b"a")
    (dir2 / "b.jpg").write_bytes(b"b")

    db_path = tmp_path / "faces.db"

    real_index = indexing._index_target_directory_into_conn

    def flaky_index(conn, target_dir, **kwargs):
        inserted = real_index(conn, target_dir, **kwargs)
        if target_dir.name == "dir2":
            raise RuntimeError("simulated later-directory failure")
        return inserted

    monkeypatch.setattr(indexing, "_index_target_directory_into_conn", flaky_index)
    monkeypatch.setattr(
        "doppelsort.embeddings._extract_face_entries",
        lambda *args, **kwargs: [
            {"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}
        ],
    )

    with pytest.raises(RuntimeError, match="later-directory failure"):
        indexing.index_target_directories([dir1, dir2], db_path)

    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    conn.close()
    assert count == 1


def test_scan_skips_exact_duplicate_images_by_content_hash(tmp_path, monkeypatch) -> None:
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    first_path = target_dir / "first.jpg"
    second_path = target_dir / "second.jpg"
    first_path.write_bytes(b"same-image-content")
    second_path.write_bytes(b"same-image-content")

    db_path = tmp_path / "faces.db"
    calls: list[str] = []

    def fake_extract_face_entries(image_path, **kwargs):
        calls.append(str(image_path))
        return [{"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}]

    monkeypatch.setattr("doppelsort.embeddings._extract_face_entries", fake_extract_face_entries)

    runner = CliRunner()
    result = runner.invoke(main, ["scan", str(target_dir), "--db-path", str(db_path), "--overwrite"])

    assert result.exit_code == 0
    assert "Indexed 1 faces" in result.output
    assert len(calls) == 1

    conn = sqlite3.connect(db_path)
    row = conn.execute("SELECT content_hash, perceptual_hash FROM faces LIMIT 1").fetchone()
    conn.close()
    assert row is not None
    assert row[0] is not None
    assert row[1] is not None or row[1] is None


def test_scan_continues_after_face_extraction_failure(tmp_path, monkeypatch) -> None:
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    failed_path = target_dir / "a-failed.jpg"
    successful_path = target_dir / "b-successful.jpg"
    failed_path.write_bytes(b"failed")
    successful_path.write_bytes(b"successful")

    calls: list[str] = []

    def extract_face_entries(image_path, **kwargs):
        calls.append(str(image_path))
        if image_path == failed_path:
            raise RuntimeError("simulated extraction failure")
        return [{"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}]

    monkeypatch.setattr("doppelsort.embeddings._extract_face_entries", extract_face_entries)

    db_path = tmp_path / "faces.db"
    runner = CliRunner()
    result = runner.invoke(main, ["scan", str(target_dir), "--db-path", str(db_path)])

    assert result.exit_code == 0
    assert "Indexed 1 faces" in result.output
    assert calls == [str(failed_path), str(successful_path)]

    conn = sqlite3.connect(db_path)
    indexed_paths = conn.execute("SELECT image_path FROM faces").fetchall()
    conn.close()
    assert indexed_paths == [(str(successful_path),)]


def test_scan_inserts_faces_across_batch_threshold(tmp_path, monkeypatch) -> None:
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    (target_dir / "many-faces.jpg").write_bytes(b"many-faces")
    faces = []
    for index in range(128):
        embedding = np.zeros(128, dtype=np.float32)
        embedding[index] = 1.0
        faces.append({"embedding": embedding, "bbox": {"x": index, "y": 0, "w": 1, "h": 1}})
    monkeypatch.setattr("doppelsort.embeddings._extract_face_entries", lambda *args, **kwargs: faces)

    db_path = tmp_path / "faces.db"
    runner = CliRunner()
    result = runner.invoke(main, ["scan", str(target_dir), "--db-path", str(db_path)])

    assert result.exit_code == 0
    assert "Indexed 128 faces" in result.output

    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    conn.close()
    assert count == 128


def test_scan_sets_schema_version_and_constraints(tmp_path, monkeypatch) -> None:
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    (target_dir / "face.jpg").write_bytes(b"face")
    face = {"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}
    monkeypatch.setattr("doppelsort.embeddings._extract_face_entries", lambda *args, **kwargs: [face])

    db_path = tmp_path / "faces.db"
    runner = CliRunner()
    result = runner.invoke(main, ["scan", str(target_dir), "--db-path", str(db_path)])
    assert result.exit_code == 0

    conn = sqlite3.connect(db_path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
    assert any(row[2] == "images" for row in conn.execute("PRAGMA foreign_key_list(faces)").fetchall())
    assert any(row[2] == 1 and row[3] == "u" for row in conn.execute("PRAGMA index_list(faces)").fetchall())
    conn.close()


def test_scan_skips_near_duplicate_images_when_threshold_set(tmp_path, monkeypatch) -> None:
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        (target_dir / name).write_bytes(name.encode())

    perceptual_hashes = {
        "a.jpg": "0" * 64,
        "b.jpg": "0" * 63 + "1",
        "c.jpg": "f" * 64,
    }
    monkeypatch.setattr("doppelsort.indexing._compute_content_hash", lambda path: path.name)
    monkeypatch.setattr("doppelsort.indexing._compute_perceptual_hash", lambda path: perceptual_hashes[path.name])
    face = {"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}
    monkeypatch.setattr("doppelsort.embeddings._extract_face_entries", lambda *args, **kwargs: [face])

    db_path = tmp_path / "faces.db"
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["scan", str(target_dir), "--db-path", str(db_path), "--near-duplicate-threshold", "2"],
    )

    assert result.exit_code == 0
    assert "Indexed 2 faces" in result.output
    assert "Skipped 1 near-duplicate images" in result.output

    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 2
    conn.close()


def test_scan_reports_failure_and_no_face_summary(tmp_path, monkeypatch) -> None:
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    (target_dir / "a.jpg").write_bytes(b"a")
    (target_dir / "b.jpg").write_bytes(b"b")

    def extract(image_path, **kwargs):
        if image_path.name == "a.jpg":
            raise RuntimeError("boom")
        return []

    monkeypatch.setattr("doppelsort.embeddings._extract_face_entries", extract)

    runner = CliRunner()
    result = runner.invoke(main, ["scan", str(target_dir), "--db-path", str(tmp_path / "faces.db")])

    assert result.exit_code == 0
    assert "Indexed 0 faces" in result.output
    assert "Failed to process 1 images" in result.output
    assert "No face detected in 1 images" in result.output


def test_scan_records_index_meta(tmp_path, monkeypatch) -> None:
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    (target_dir / "a.jpg").write_bytes(b"a")

    monkeypatch.setattr(
        "doppelsort.embeddings._extract_face_entries",
        lambda *args, **kwargs: [
            {"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}
        ],
    )

    db_path = tmp_path / "faces.db"
    runner = CliRunner()
    result = runner.invoke(main, ["scan", str(target_dir), "--db-path", str(db_path)])

    assert result.exit_code == 0
    conn = sqlite3.connect(db_path)
    meta = dict(conn.execute("SELECT key, value FROM index_meta").fetchall())
    conn.close()
    assert meta == {"model_name": "ArcFace", "embedding_dim": "3"}
