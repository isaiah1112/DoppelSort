# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.5](https://github.com/isaiah1112/DoppelSort/compare/v0.2.4...v0.2.5) (2026-12-25)


### Dependencies

* update uv-build requirement from &lt;0.14.0,&gt;=0.12.16 to &gt;=0.12.16,&lt;0.15.0 ([#26](https://github.com/isaiah1112/DoppelSort/issues/26)) ([409ec87](https://github.com/isaiah1112/DoppelSort/commit/409ec873ee1ce0a4132319d7d07422cc83976fc6))

## [0.2.4](https://github.com/isaiah1112/DoppelSort/compare/v0.2.3...v0.2.4) (2026-12-10)


### Documentation

* Add architecture diagram badge to README ([#18](https://github.com/isaiah1112/DoppelSort/issues/18)) ([4342461](https://github.com/isaiah1112/DoppelSort/commit/4342461728ba3a3e93424348ae9802d9cc37dfd2))

## [0.2.3](https://github.com/isaiah1112/DoppelSort/compare/v0.2.2...v0.2.3) (2026-12-08)


### Dependencies

* bump zensical from 0.1.4 to 0.1.5 ([#16](https://github.com/isaiah1112/DoppelSort/issues/16)) ([4fc5794](https://github.com/isaiah1112/DoppelSort/commit/4fc57943dfc5779c7380840095b5e20aa76b58df))

## [0.2.2](https://github.com/isaiah1112/DoppelSort/compare/v0.2.1...v0.2.2) (2026-12-04)


### Dependencies

* bump deepface from 0.0.103 to 0.0.105 ([#11](https://github.com/isaiah1112/DoppelSort/issues/11)) ([928cce1](https://github.com/isaiah1112/DoppelSort/commit/928cce19ddc758191a1e760da7beb65817bf3e9e))

## [0.2.1](https://github.com/isaiah1112/DoppelSort/compare/v0.2.0...v0.2.1) (2026-11-30)


### Documentation

* migrate documentation site to Zensical ([#9](https://github.com/isaiah1112/DoppelSort/issues/9)) ([b5f9a44](https://github.com/isaiah1112/DoppelSort/commit/b5f9a442e7eb79317beb08b50f46e7bf9bb968f0))

## [0.2.0]

### Added

- Cosine-similarity scoring with L2-normalized `float32` embeddings and a
  shared scoring helper for `compare` and `match`.
- Per-model cosine-distance thresholds and a `--threshold` override for the
  match decision.
- `--near-duplicate-threshold` to skip images whose perceptual hash is within a
  Hamming distance of an already indexed image.
- `--workers` for concurrent hashing and file metadata collection before the
  serial DeepFace pass.
- `-v/--verbose`, `-q/--quiet`, and `scan --json` reporting with per-file error
  messages.
- `index_meta` records the embedding model and dimension so `match` rejects an
  incompatible index.
- `benchmarks/benchmark_match.py` for synthetic vectorized matching benchmarks.
- `benchmarks/evaluate_pairs.py` and `doppelsort.evaluation` for accuracy, FAR,
  FRR, and threshold sweeps on labeled image pairs.
- MkDocs Material documentation site with a GitHub Actions workflow that
  publishes it to GitHub Pages, plus MkDocs Material in the dev dependencies.
- `CHANGELOG.md`, pre-commit configuration, and expanded package metadata.
- Ruff lint/format and mypy checks in CI, plus an 85% coverage gate.

### Changed

- `scan` now appends by default; clearing the index requires `--overwrite`.
- Scans skip hidden paths and symlinked directories, apply EXIF orientation
  before perceptual hashing, and report zero-byte files as failures.
- The SQLite schema is versioned with `PRAGMA user_version`, foreign keys, and a
  unique `(image_id, embedding)` face constraint.
- Matching loads embeddings into one NumPy matrix and ranks them with a
  vectorized cosine calculation.
- The package is split into `models`, `hashing`, `embeddings`, `db`, `indexing`,
  and `matching` modules behind the Click CLI layer.
- The test suite is split into `test_db.py`, `test_matching.py`, `test_scan.py`,
  and `test_cli.py`, with shared SQLite and fake-embedding builders in
  `tests/support.py`.

### Fixed

- `db info` and `db optimize` now agree on duplicate groups and removed rows.
- Extraction failures are logged and counted instead of being silently skipped.
- Perceptual hashes use packed bytes and honor EXIF orientation.

### Removed

- The unused `find_top_matches` directory helper and its inconsistent
  `DeepFace.verify` scoring path.
- The redundant `deepface[tensorflow]` extra, replaced by explicit TensorFlow,
  `tf-keras`, and `mtcnn` runtime dependencies.

## [0.1.1]

- Initial public CLI: recursive portrait scanning, SQLite face index,
  direct image comparison, and index maintenance commands.
