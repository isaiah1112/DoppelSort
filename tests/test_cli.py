"""Top-level CLI behavior tests."""

import sqlite3

import numpy as np
import tensorflow as tf
from click.testing import CliRunner
from support import create_faces_table, insert_face, patch_single_face

from doppelsort.cli import main


def test_cli_help_renders() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])

    assert result.exit_code == 0
    assert "scan" in result.output.lower()
    assert "match" in result.output.lower()


def test_scan_command_help_renders() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["scan", "--help"])

    assert result.exit_code == 0
    assert "TARGET_DIR" in result.output
    assert "--db-path" in result.output


def test_warns_when_tensorflow_is_cpu_only(monkeypatch, tmp_path) -> None:
    source_path = tmp_path / "source.jpg"
    source_path.write_bytes(b"source")

    db_path = tmp_path / "faces.db"
    conn = sqlite3.connect(db_path)
    create_faces_table(conn)
    insert_face(conn, tmp_path / "a.jpg", np.array([1.0, 0.0, 0.0], dtype=np.float32))
    conn.commit()
    conn.close()

    monkeypatch.setattr(tf.config, "list_physical_devices", lambda device_type: [])
    patch_single_face(monkeypatch, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    runner = CliRunner()
    result = runner.invoke(main, ["match", str(source_path), "--db-path", str(db_path)])

    assert result.exit_code == 0
    assert "Warning" in result.output
    assert "CPU" in result.output
    assert "GPU" in result.output
