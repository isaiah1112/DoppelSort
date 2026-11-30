# Project Guidelines

## Project design

- DoppelSort is a Python 3.12 CLI. The `doppelsort` command is registered in `pyproject.toml`; `src/doppelsort/__main__.py` also supports `uv run python -m doppelsort`.
- `src/doppelsort/cli.py` is the thin Click command layer. Supporting logic lives in `models.py` (constants and `ScanStats`), `hashing.py`, `embeddings.py` (DeepFace extraction and embedding helpers), `db.py` (schema, metadata, summaries, optimization), `indexing.py` (scan orchestration), and `matching.py` (scoring and ranking). Keep CLI changes consistent across command help, output, and the underlying functions.
- Tests may import public helpers from `doppelsort.cli`, but monkeypatch DeepFace through `doppelsort.embeddings` so module-level lookups in `indexing.py` and `matching.py` see the patch.
- The SQLite index stores L2-normalized `float32` face embeddings as BLOBs, with image and face metadata. Scanning computes a SHA-256 content hash and skips exact duplicate images before DeepFace extraction; multi-directory scans commit after each directory.
- Schema changes go through `_migrate_schema`, which uses `PRAGMA user_version` and ordered migrations. Version 2 enables foreign keys, references `images(id)` from `faces.image_id`, and enforces `UNIQUE(image_id, embedding)`. Keep reads of legacy indexes working even when they predate the migration.
- Matching uses cosine similarity and a per-model cosine-distance threshold (see `MODEL_COSINE_DISTANCE_THRESHOLDS`). Single-subject commands (`compare`, `match`) use the largest detected face; `scan` indexes every detected face.
- `scan` returns a `ScanStats` object counting indexed faces, skipped exact and near duplicates, images without a detected face, and extraction failures. Near-duplicate skipping is opt-in via `--near-duplicate-threshold` and compares 64-bit perceptual hashes by Hamming distance.
- `scan` appends by default; clearing the index requires an explicit `--overwrite`. Do not restore overwrite as an implicit default.
- `_list_candidate_images` walks with `os.walk(followlinks=False)` and ignores hidden names so scans do not loop through symlinks or descend into hidden state. Perceptual hashing applies EXIF orientation before resizing; zero-byte files count as failures before DeepFace is called.
- Hashing and `stat` calls are precomputed through `_precompute_hashes` with `--workers` threads; DeepFace inference stays serial in candidate order so model reuse and progress reporting remain deterministic. Log per-image failures at `WARNING` and report aggregate counts in the CLI, keeping the existing `Indexed N faces` line stable.
- The root group supports `-v/--verbose` and `-q/--quiet`, configuring the standard logging module on stderr. `scan --json` writes one JSON object to stdout with counts and `ScanStats.errors`; keep human output out of stdout in that mode.
- `db info` and `db optimize` share `_dedupe_key_expression`. Keep `duplicate_groups` (group count) and `duplicate_rows` (excess rows) distinct and consistent with the rows `optimize_db` removes. Rows with a `NULL` content hash group by `image_path`.
- `scan` records `model_name` and `embedding_dim` in the `index_meta` table. `match` must reject an index built with a different model or embedding dimension, while still reading legacy indexes that have no `index_meta` table.
- `match` loads embeddings into a single `(N, D)` matrix and scores them with `_cosine_similarities`, then selects the top rows with a stable lexicographic sort. `compare` uses the same helper; do not reintroduce a per-face Python scoring loop or a second scoring formula. Benchmark changes with `benchmarks/benchmark_match.py`.

## Environment and dependencies

- Use the repository-local `.venv` through `uv`; do not use system Python, another virtual environment, or bare `pip`.
- Python is constrained to `>=3.12,<3.13` to match the current DeepFace/TensorFlow dependencies.
- Sync the project and development dependencies with `uv sync --dev`.
- Add or remove dependencies with `uv add`, `uv add --dev`, or `uv remove`; update `pyproject.toml` rather than editing `uv.lock` by hand.

## Build and test

Run commands from the repository root:

```bash
uv sync --dev
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -q
uv run doppelsort --help
uv run zensical build --clean --strict
```

Ruff targets Python 3.12 with a 120-character line length. Mypy checks `src`;
DeepFace and TensorFlow imports are exempt from missing-stub errors. Pytest
fails below 85% total coverage (configured in `pyproject.toml`).

Tests are split by concern into `test_db.py`, `test_matching.py`, `test_scan.py`, `test_evaluation.py`, and `test_cli.py`, with shared SQLite and fake-embedding builders in `tests/support.py`. Threshold evaluation lives in `doppelsort/evaluation.py` and `benchmarks/evaluate_pairs.py`; keep the metric definitions tested. Use pytest and Click's `CliRunner` for CLI behavior; use temporary SQLite databases and monkeypatched DeepFace calls (via `doppelsort.embeddings`) so tests do not depend on model downloads or face-recognition inference.

Documentation uses Zensical with the classic theme variant. Sources live in
`docs/` with navigation and theme settings in `zensical.toml`; preview with
`uv run zensical serve` and verify with
`uv run zensical build --clean --strict`. The `Docs` workflow deploys the site to
GitHub Pages on pushes to `main`; keep `.github/workflows/docs.yml`, the Pages
settings notes in `docs/development.md`, and the README link aligned.

## Conventions

- Keep implementation in the existing `src/doppelsort/` package and follow its type annotations and `Path`-based file handling.
- Releases use Release Please with Conventional Commit PR titles and squash merges. Do not bump `pyproject.toml` or edit release sections in `CHANGELOG.md` by hand; Release Please updates the version, `uv.lock`, manifest, changelog, tag, and GitHub Release. Keep `release-please-config.json`, `.release-please-manifest.json`, and `.github/workflows/release-please.yml` aligned.
- Pre-commit runs Ruff, trailing-whitespace, end-of-file, and YAML/TOML checks; keep `.pre-commit-config.yaml` aligned with the tooling documented in the README and the Ruff version in `pyproject.toml`.
- Package metadata declares the MIT license from `LICENSE`, a 3.12-only Python requirement, and project URLs; keep it consistent with the repository remote and release notes.
- Preserve SQLite compatibility with existing index files when changing schemas or queries.
- Keep command options, defaults, and output aligned with the docs site, README, and Click help.
- Keep documentation pages in `docs/` and update `zensical.toml` navigation when adding a page.
