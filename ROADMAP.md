# DoppelSort Roadmap

Status: **v0.2.0 scope complete**. The remaining work is optional scale,
storage, input-format, and backend support before a 1.0 stability commitment.

Current baseline:
- 41 tests passing at 87.98% coverage (85% gate).
- Ruff lint/format and mypy clean in CI and pre-commit.
- Matching uses L2-normalized embeddings, cosine similarity, and per-model
  thresholds. The index schema is versioned and enforces model/dimension.
- Measurement harness: `benchmarks/benchmark_match.py`,
  `benchmarks/evaluate_pairs.py`, and `doppelsort.evaluation`.

---

## Shipped in 0.2.0

### Correctness and ML soundness
- L2-normalized `float32` embeddings scored with cosine similarity; shared
  helper for `compare` and `match`.
- Single largest-face selection for single-subject commands.
- Per-model cosine-distance thresholds and `--threshold`.
- Extraction failures logged, counted, and summarized; scan totals distinguish
  indexed, duplicate, no-face, and failed images.
- `db info` / `db optimize` share one dedupe definition and report both group
  and removed-row counts.
- `index_meta` records model and dimension; `match` rejects incompatible
  indexes.

### Performance and architecture
- Vectorized NumPy matching with a synthetic benchmark.
- Package split into `models`, `hashing`, `embeddings`, `db`, `indexing`,
  `matching`, and `evaluation` behind a thin Click CLI.
- Schema v2 via `PRAGMA user_version`, foreign keys, and unique
  `(image_id, embedding)` rows, with legacy index support.
- Perceptual hashing now drives opt-in near-duplicate skipping
  (`--near-duplicate-threshold`).
- `--workers` parallelizes hashing and metadata collection around the serial
  inference pass.

### Reliability and UX
- `scan` appends by default; clearing the index requires `--overwrite`.
- Hidden paths and symlinked directories are skipped; EXIF orientation is
  applied before hashing; zero-byte files are reported as failures instead of
  generic exceptions.
- `-v/--verbose`, `-q/--quiet`, and `scan --json` with per-file errors.
- Removed the unused `find_top_matches` path and its inconsistent scoring.

### Tooling and packaging
- Ruff, mypy, and coverage gates in CI and pre-commit.
- Explicit TensorFlow, `tf-keras`, and `mtcnn` dependencies replacing the
  redundant `deepface[tensorflow]` extra.
- Expanded package metadata, MIT license declaration, project URLs, keywords,
  classifiers, `CHANGELOG.md`, and `.gitignore` hygiene.
- Test suite split into `test_db.py`, `test_matching.py`, `test_scan.py`,
  `test_evaluation.py`, and `test_cli.py` with shared builders.
- Labeled-pair evaluation harness for accuracy/FAR/FRR and threshold sweeps.

---

## Open work

### 1. Scale beyond exact search — P1-12 (optional)
**Goal:** Keep exact NumPy search as the default and ground truth, and add an
opt-in ANN backend for large indexes.

- Candidate backends: `faiss`, `hnswlib`, or `sqlite-vec`.
- Trigger behind a flag or extra, with a documented size/latency trade-off.
- Acceptance: exact and ANN results agree on recall targets for a benchmark
  index; ANN is never used silently; tests cover fallback when unavailable.

### 2. Smaller stored embeddings — P1-13 (optional)
**Goal:** Reduce index size without breaking existing stores.

- Evaluate `float16` or int8 quantization with measured accuracy loss.
- Store dimension explicitly and provide a migration path for `float32` blobs.
- Acceptance: labeled-pair metrics stay within an agreed tolerance; existing
  indexes keep working.

### 3. Complete image-format coverage — P2-15 (partial, optional)
**Goal:** Accept common phone formats.

- Add optional HEIC input via `pillow-heif` (requires a `uv lock` refresh).
- Keep clear failure reasons for unsupported or corrupt files.
- Acceptance: HEIC fixtures scan and compare in CI when the extra is installed;
  behavior without the extra is documented and fails clearly.

### 4. Alternate inference backend — P3-20 (deferred)
**Goal:** Let CPU-only users avoid the TensorFlow stack.

- Make the backend selectable (for example `onnxruntime` or `insightface`).
- Revisit `>=3.12,<3.13` once DeepFace/TF (or the chosen backend) supports 3.13.
- Acceptance: the same embedding contract and thresholds apply; evaluation
  harness runs per backend; default install behavior is documented.

### 5. Product features — P4 (after the above)
Potential additions once the scoring contract is stable:
- `match --directory` batch matching against the index.
- `scan --prune` for rows whose files no longer exist.
- Portable index export/import.
- Near-duplicate cluster reporting.
- A results table (for example Rich) with thumbnails, or a lightweight
  web/desktop front-end.

---

## Guardrails for future work

- Preserve SQLite compatibility with existing indexes and keep migrations
  ordered and versioned.
- Keep `compare` and `match` on one scoring formula; do not reintroduce
  per-face Python scoring loops.
- Benchmark matching changes with `benchmarks/benchmark_match.py` and validate
  threshold changes with `benchmarks/evaluate_pairs.py`.
- Update `README.md`, `AGENTS.md`, and `docs/` with every user-facing change,
  and keep CLI help, defaults, and docs aligned. Use Conventional Commit PR
  titles; Release Please writes `CHANGELOG.md` and version bumps.
- Do not claim GPU or backend speedups without benchmark evidence.
