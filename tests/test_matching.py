"""Matching and comparison tests."""

import json
import sqlite3

import numpy as np
import tensorflow as tf
from click.testing import CliRunner
from support import create_faces_table, insert_face, patch_single_face

from doppelsort.cli import compare_images, main, match_source_to_db


def test_compare_command_outputs_like_match(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    target_path = tmp_path / "target.jpg"
    source_path.write_bytes(b"source")
    target_path.write_bytes(b"target")

    patch_single_face(monkeypatch, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    runner = CliRunner()
    result = runner.invoke(main, ["compare", str(source_path), str(target_path), "--by-distance"])

    assert result.exit_code == 0
    assert "target.jpg" in result.output
    assert "distance=" in result.output
    assert "similarity=" in result.output


def test_compare_command_emits_json(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    target_path = tmp_path / "target.jpg"
    source_path.write_bytes(b"source")
    target_path.write_bytes(b"target")

    monkeypatch.setattr(tf.config, "list_physical_devices", lambda device_type: [object()])
    patch_single_face(monkeypatch, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    runner = CliRunner()
    result = runner.invoke(main, ["compare", str(source_path), str(target_path), "--json"])

    assert result.exit_code == 0
    results = json.loads(result.stdout)
    assert len(results) == 1
    assert results[0]["path"] == str(target_path)
    assert {"distance", "similarity"} <= results[0].keys()


def test_compare_and_database_match_use_the_same_embedding_scores(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    target_path = tmp_path / "target.jpg"
    source_path.write_bytes(b"source")
    target_path.write_bytes(b"target")
    source_embedding = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    target_embedding = np.array([0.8, 0.6, 0.0], dtype=np.float32)

    def represent(*, img_path, **kwargs):
        embedding = source_embedding if img_path == str(source_path) else target_embedding
        return [{"embedding": embedding}]

    monkeypatch.setattr("doppelsort.embeddings.DeepFace.represent", represent)

    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn)
    insert_face(
        conn,
        target_path,
        target_embedding,
        bbox="{}",
        norm=float(np.linalg.norm(target_embedding)),
        timestamp=1,
    )
    conn.commit()
    conn.close()

    compared = compare_images(source_path, target_path)[0]
    matched = match_source_to_db(source_path, db_path)[0]

    assert compared["distance"] == matched["distance"]
    assert compared["similarity"] == matched["similarity"]


def test_compare_uses_cosine_similarity_and_is_magnitude_invariant(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    target_path = tmp_path / "target.jpg"
    source_path.write_bytes(b"source")
    target_path.write_bytes(b"target")
    embeddings = {
        str(source_path): np.array([1.0, 0.0, 0.0], dtype=np.float32),
        str(target_path): np.array([10.0, 0.0, 0.0], dtype=np.float32),
    }
    monkeypatch.setattr(
        "doppelsort.embeddings.DeepFace.represent",
        lambda *, img_path, **kwargs: [{"embedding": embeddings[str(img_path)]}],
    )

    results = compare_images(source_path, target_path)

    assert results[0]["similarity"] == 100.0
    assert results[0]["distance"] == 0.0
    assert results[0]["is_match"] is True


def test_compare_threshold_controls_match_decision(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    target_path = tmp_path / "target.jpg"
    source_path.write_bytes(b"source")
    target_path.write_bytes(b"target")
    embeddings = {
        str(source_path): np.array([1.0, 0.0, 0.0], dtype=np.float32),
        str(target_path): np.array([0.0, 1.0, 0.0], dtype=np.float32),
    }
    monkeypatch.setattr(tf.config, "list_physical_devices", lambda device_type: [object()])
    monkeypatch.setattr(
        "doppelsort.embeddings.DeepFace.represent",
        lambda *, img_path, **kwargs: [{"embedding": embeddings[str(img_path)]}],
    )

    runner = CliRunner()
    strict = runner.invoke(main, ["compare", str(source_path), str(target_path), "--threshold", "0.5", "--json"])
    lenient = runner.invoke(main, ["compare", str(source_path), str(target_path), "--threshold", "1.5", "--json"])

    assert strict.exit_code == 0
    assert lenient.exit_code == 0
    assert json.loads(strict.stdout)[0]["is_match"] is False
    assert json.loads(lenient.stdout)[0]["is_match"] is True


def test_compare_uses_largest_face_for_multi_face_images(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    target_path = tmp_path / "target.jpg"
    source_path.write_bytes(b"source")
    target_path.write_bytes(b"target")
    source_faces = [
        {"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 10, "h": 10}},
        {"embedding": np.array([0.0, 1.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 100, "h": 100}},
    ]
    target_faces = [
        {"embedding": np.array([0.0, 1.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 50, "h": 50}},
    ]

    def represent(*, img_path, **kwargs):
        return source_faces if str(img_path) == str(source_path) else target_faces

    monkeypatch.setattr("doppelsort.embeddings.DeepFace.represent", represent)

    results = compare_images(source_path, target_path)

    assert results[0]["similarity"] == 100.0
    assert results[0]["is_match"] is True


def test_match_supports_distance_sorting(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    source_path.write_bytes(b"source")

    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn)
    insert_face(conn, tmp_path / "a.jpg", np.array([1.0, 0.0, 0.0], dtype=np.float32))
    conn.commit()
    conn.close()

    patch_single_face(monkeypatch, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    runner = CliRunner()
    result = runner.invoke(main, ["match", str(source_path), "--db-path", str(db_path), "--by-distance"])

    assert result.exit_code == 0
    assert "a.jpg" in result.output


def test_match_sort_by_distance_prefers_lower_score(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    source_path.write_bytes(b"source")

    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn)
    insert_face(conn, tmp_path / "close.jpg", np.array([1.0, 0.0, 0.0], dtype=np.float32), timestamp=123)
    insert_face(conn, tmp_path / "far.jpg", np.array([0.0, 1.0, 0.0], dtype=np.float32), timestamp=456)
    conn.commit()
    conn.close()

    patch_single_face(monkeypatch, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    runner = CliRunner()
    result = runner.invoke(
        main, ["match", str(source_path), "--db-path", str(db_path), "--by-distance", "--top-n", "2"]
    )

    assert result.exit_code == 0
    assert result.output.index("close.jpg") < result.output.index("far.jpg")


def test_match_uses_sqlite_database(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    source_path.write_bytes(b"source")

    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn)
    insert_face(conn, tmp_path / "a.jpg", np.array([1.0, 0.0, 0.0], dtype=np.float32), timestamp=123)
    insert_face(conn, tmp_path / "b.jpg", np.array([0.9, 0.0, 0.0], dtype=np.float32), timestamp=456)
    insert_face(conn, tmp_path / "c.jpg", np.array([0.0, 1.0, 0.0], dtype=np.float32), timestamp=789)
    conn.commit()
    conn.close()

    patch_single_face(monkeypatch, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    runner = CliRunner()
    result = runner.invoke(main, ["match", str(source_path), "--db-path", str(db_path), "--top-n", "2"])

    assert result.exit_code == 0
    assert "a.jpg" in result.output
    assert "b.jpg" in result.output
    assert "c.jpg" not in result.output
    assert "%" in result.output
    assert "similarity=" in result.output


def test_match_command_emits_json(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    source_path.write_bytes(b"source")

    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn)
    insert_face(conn, tmp_path / "candidate.jpg", np.array([1.0, 0.0, 0.0], dtype=np.float32))
    conn.commit()
    conn.close()

    monkeypatch.setattr(tf.config, "list_physical_devices", lambda device_type: [object()])
    patch_single_face(monkeypatch, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    runner = CliRunner()
    result = runner.invoke(main, ["match", str(source_path), "--db-path", str(db_path), "--json"])

    assert result.exit_code == 0
    results = json.loads(result.stdout)
    assert len(results) == 1
    assert results[0]["path"] == str(tmp_path / "candidate.jpg")
    assert {"id", "bbox", "distance", "similarity"} <= results[0].keys()


def test_match_reports_missing_source_face(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    source_path.write_bytes(b"source")
    db_path = tmp_path / "faces.db"
    sqlite3.connect(db_path).close()
    monkeypatch.setattr(tf.config, "list_physical_devices", lambda device_type: [object()])
    monkeypatch.setattr("doppelsort.embeddings.DeepFace.represent", lambda **kwargs: [])

    runner = CliRunner()
    result = runner.invoke(main, ["match", str(source_path), "--db-path", str(db_path)])

    assert result.exit_code == 1
    assert "No valid face was detected in the source image" in result.output


def test_match_reports_empty_face_index(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    source_path.write_bytes(b"source")
    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn)
    conn.commit()
    conn.close()
    monkeypatch.setattr(tf.config, "list_physical_devices", lambda device_type: [object()])
    patch_single_face(monkeypatch, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    runner = CliRunner()
    result = runner.invoke(main, ["match", str(source_path), "--db-path", str(db_path)])

    assert result.exit_code == 1
    assert "No face embeddings were found in the SQLite database" in result.output


def test_match_rejects_index_built_with_different_model(tmp_path, monkeypatch) -> None:
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    (target_dir / "a.jpg").write_bytes(b"a")
    source_path = tmp_path / "source.jpg"
    source_path.write_bytes(b"source")

    monkeypatch.setattr(
        "doppelsort.embeddings._extract_face_entries",
        lambda *args, **kwargs: [
            {"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}
        ],
    )

    db_path = tmp_path / "faces.db"
    runner = CliRunner()
    scan_result = runner.invoke(main, ["scan", str(target_dir), "--db-path", str(db_path)])
    assert scan_result.exit_code == 0

    result = runner.invoke(
        main,
        ["match", str(source_path), "--db-path", str(db_path), "--model-name", "Facenet"],
    )

    assert result.exit_code != 0
    assert "built with model 'ArcFace'" in result.output


def test_match_rejects_mismatched_embedding_dimension(tmp_path, monkeypatch) -> None:
    source_path = tmp_path / "source.jpg"
    source_path.write_bytes(b"source")
    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn)
    insert_face(conn, tmp_path / "a.jpg", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    conn.execute("CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.executemany(
        "INSERT INTO index_meta (key, value) VALUES (?, ?)",
        [("model_name", "ArcFace"), ("embedding_dim", "4")],
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr(
        "doppelsort.embeddings._extract_face_entries",
        lambda *args, **kwargs: [
            {"embedding": np.array([1.0, 0.0, 0.0], dtype=np.float32), "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}
        ],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["match", str(source_path), "--db-path", str(db_path)])

    assert result.exit_code != 0
    assert "dimension 4" in result.output
