# DoppelSort Roadmap

Reviewed: `src/doppelsort/cli.py` (879 lines), `tests/test_cli.py`, `pyproject.toml`,
CI/release workflows, README, AGENTS.md.

This list is ordered by **impact on correctness and ML quality first**, then
performance/architecture, reliability, and finally tooling. Each item names the
concrete problem, the code location, and the intended change.

---

## P0 — Correctness and ML soundness (do first)

### 1. Normalize embeddings and use cosine similarity
**Where:** `_score_embeddings` (`cli.py:393`), `_serialize_embedding`,
`_index_target_directory_into_conn`, `match_source_to_db` (`cli.py:411`).

**Problem:** ArcFace embeddings are designed to be compared with cosine
similarity on L2-normalized vectors. The code stores raw `float32` vectors and
scores with raw Euclidean distance. Magnitude differences (lighting, crop,
detector) leak into the score and degrade ranking.

**Change:** L2-normalize embeddings once at extraction/serialization time; store
normalized vectors (and optionally keep `embedding_norm` for diagnostics). Score
with cosine similarity (`dot` on normalized vectors). Recompute the displayed
percentage from cosine, not from raw Euclidean distance.

**Acceptance:** `compare` and `match` produce identical scores for identical
embeddings; unit test with vectors of differing magnitude but identical
direction ranks them as a perfect match.

### 2. Stop averaging embeddings across faces
**Where:** `match_source_to_db`, `compare_images`.

**Problem:** Mean of multiple face embeddings is not a valid identity
representation; averaging two different faces yields a vector that matches
neither. For portrait use-cases, a source image usually has one subject.

**Change:** Select a single face per image (largest bbox / highest detector
confidence) by default, and make multi-face behavior explicit (`--face-index` or
"best per face" ranking). Document the policy.

### 3. Replace the ad-hoc percentage with a model-calibrated score
**Where:** `_to_similarity_percent`, `_to_distance_percent`, `_score_embeddings`.

**Problem:** `similarity = 1/(1+d)` is an arbitrary monotone mapping, not a
probability or identity confidence. Users will read `87%` as a confidence.

**Change:** Report raw cosine similarity + a `match: true/false` decision using a
per-model threshold (e.g. ArcFace cosine ~0.68). Keep the percentage only as an
explicitly labeled normalized score, or drop it. Add `--threshold`.

**Acceptance:** README documents the metric and threshold semantics; tests cover
the threshold decision boundary (just above / just below).

### 4. Do not silently swallow extraction failures
**Where:** `except Exception: continue` at `cli.py:259` (scan) and
`cli.py:490` (find_top_matches).

**Problem:** Failed detections vanish with no log, count, or exit signal. A scan
that indexes 3 of 10,000 images looks successful ("Indexed 3 faces").

**Change:** Log failures with image path and exception at `WARNING`, count them,
and print a scan summary (`indexed`, `skipped_duplicate`, `no_face`,
`failed`). Add `--verbose`/`--fail-fast`. Consider non-zero exit when the
failure rate is high.

### 5. Fix `db optimize` / `db info` duplicate semantics
**Where:** `optimize_db` (`cli.py:616`), `get_db_summary` (`cli.py:563`), README.

**Problem:**
- `duplicate_rows` in `get_db_summary` groups by `(image_path, embedding)`,
  while `optimize_db` groups by `(content_hash, embedding)` — they disagree.
- `optimize_db` computes `duplicate_rows` as *excess rows*, but the README says
  it reports *groups*. One of them is wrong.
- `NOT IN (SELECT MIN(id) ... GROUP BY blob, embedding)` is a full-table scan
  over BLOBs and scales poorly.

**Change:** Use a single dedupe key definition shared by both commands. Use a
window function (`ROW_NUMBER() OVER (PARTITION BY key, embedding ORDER BY id)`)
or `DELETE ... USING` an explicit temp id set. Return both group count and
removed-row count so output is unambiguous.

### 6. Guard against mixing embedding models in one index
**Where:** `faces` schema, `scan`, `match`.

**Problem:** Nothing records `model_name`/embedding dimension. Matching an index
built with `Facenet` using `ArcFace` silently produces garbage scores; dimension
mismatch raises an opaque numpy error.

**Change:** Store `model_name` and `embedding_dim` (in an `index_meta` table or
per-row). On `match`, verify the requested model matches the index and fail with
a clear message otherwise.

---

## P1 — Performance and architecture

### 7. Vectorize matching (remove the Python per-face loop)
**Where:** `match_source_to_db` (`cli.py:411`), `_load_db_faces`.

**Problem:** Every face is deserialized into a Python dict and scored in a loop,
then sorted in Python. For 100k+ faces this is slow and memory-heavy.

**Change:** Load embeddings into a single `(N, D)` `np.ndarray`, compute cosine
scores in one vectorized operation, use `np.argpartition` for top-N. Only hydrate
path/bbox metadata for the selected rows. Lazily read BLOBs with
`sqlite3.Row`/arrays as needed.

**Acceptance:** A benchmark script. Existing ranking behavior preserved.

### 8. Split `cli.py` into focused modules
**Where:** entire file.

**Problem:** CLI, schema/migrations, hashing, DeepFace calls, scoring, and
maintenance commands live in one 879-line module. Tests import internals from
`doppelsort.cli`, coupling everything to the Click entrypoint.

**Change:** Proposed layout with `cli.py` kept as a thin façade for
compatibility:
```
doppelsort/
  cli.py          # Click commands only
  db.py           # connection, schema, migrations, summaries, optimize
  embeddings.py   # DeepFace wrapper, serialization, normalization
  hashing.py      # content + perceptual hashing
  matching.py     # scoring, ranking, top-N
  models.py       # dataclasses / TypedDicts for records
```
Update tests to import from the new modules.

### 9. Introduce real schema versioning/migrations
**Where:** `_ensure_image_schema`, `_ensure_face_schema`, `_create_face_index_db`.

**Problem:** Ad-hoc `ALTER TABLE` checks on every open; no version marker; no
`FOREIGN KEY (image_id) REFERENCES images(id)` enforcement; face rows duplicate
`content_hash`/`perceptual_hash` from `images`.

**Change:** Use `PRAGMA user_version` plus an ordered migration list. Add
`PRAGMA foreign_keys=ON`, a proper FK, and `UNIQUE(image_id, embedding)` (or a
content-addressed face key) so duplicates cannot be inserted in the first place.
Keep backward compatibility with older index files per AGENTS.md.

### 10. Actually use (or stop computing) perceptual hashes
**Where:** `_compute_perceptual_hash` (`cli.py:107`), scan flow.

**Problem:** The pHash is computed for every image (extra decode) but never used
to skip or group near-duplicates. It is pure overhead today.

**Change:** Either (a) implement near-duplicate skipping via Hamming distance
with a tunable threshold and a `--near-duplicate-threshold`, or (b) remove the
computation from the hot path. Also fix the hash computation (current
`int("".join(...), 2)` builds a giant string; use `np.packbits`).

### 11. Add batching / concurrency and model reuse
**Where:** `_extract_face_entries`, scan loop.

**Problem:** One `DeepFace.represent` call per image; models may be reloaded or
re-warmed; no parallelism for hashing/I/O.

**Change:** Confirm DeepFace model caching and warm the model once per run.
Precompute hashes concurrently (thread pool) while GPU inference stays serial.
Add `--workers` for hashing/preprocessing. Avoid recomputing stat/sha twice.

### 12. Scale path for large indexes
**Where:** `match_source_to_db`.

**Change (optional, behind a flag/extra):** Support an ANN backend
(`faiss`/`hnswlib`) or `sqlite-vec` for indexes above a configurable size.
Keep exact numpy search as the default for small DBs and as the ground truth in
tests.

### 13. Reduce stored embedding size
**Where:** `_serialize_embedding` / `_deserialize_embedding`.

**Change:** Consider `float16` or int8 quantization for storage (with a
documented accuracy trade-off) and store dimension explicitly. Keep a
migration path for existing `float32` blobs.

---

## P2 — Reliability and UX

### 14. Make destructive `scan` explicit
**Where:** `scan` `--overwrite/--append` (defaults to overwrite).

**Problem:** Defaulting to overwrite can wipe an index unintentionally.

**Change:** Require an explicit `--overwrite` or prompt before clearing
(`click.confirm`, skip in non-TTY). Consider defaulting to append.

### 15. Validate images and handle orientation/metadata
**Where:** `_compute_perceptual_hash`, extraction path.

- Apply EXIF orientation before hashing/detection (many phone portraits are
  rotated).
- Support `heic` via optional `pillow-heif` extra.
- Skip zero-byte/corrupt files with a clear reason instead of a generic
  exception.
- Resolve symlink loops / skip hidden directories in `_list_candidate_images`.

### 16. Structured logging and run reporting
**Where:** whole package.

**Change:** Replace `click.echo` diagnostics with `logging` (stderr), add
`--verbose`/`--quiet`, and emit a machine-readable scan report (`--json`) with
counts and per-file errors. Keep human output stable for existing tests.

### 17. Remove dead/duplicative code paths
**Where:** `find_top_matches` (`cli.py:461`) is not wired to any command and
duplicates the comparison logic with different score semantics
(`DeepFace.verify` distance vs. Euclidean-derived). `_deserialize_embedding`
copy may be unnecessary when scoring immediately.

**Change:** Delete `find_top_matches` or expose it as a documented `--directory`
mode with consistent scoring. Remove redundant `.copy()` where safe.

### 18. Consistent scoring across `compare` and `match`
Already partially handled by `test_compare_and_database_match_use_the_same_embedding_scores`,
but keep it enforced after the cosine/P0 changes; add a shared scoring helper
used by all commands.

---

## P3 — Tooling, CI, and packaging

### 19. Add linting, formatting, and type checking to CI
**Where:** `pyproject.toml`, `.github/workflows/ci.yml`. `.gitignore` already
mentions Ruff, but there is no Ruff config or CI step.

**Change:** Add `ruff` (lint + format check), a type checker (`mypy` or `ty`),
and a coverage gate (`--cov-fail-under`). Run all in CI before build.

### 20. Slim the dependency footprint / optional backends
**Where:** `pyproject.toml`.

**Problem:** `deepface[tensorflow]`, `tensorflow==2.19.1`, and `tf-keras` are all
declared together (redundant), and the TensorFlow stack is heavy. On Linux CI
the Metal extra is correctly excluded.

**Change:** Depend on `deepface` plus an optional `[tensorflow]` extra; make the
backend selectable (e.g. `onnxruntime`/`insightface`) so CPU-only users do not
pull TensorFlow. Evaluate relaxing `>=3.12,<3.13` once DeepFace/TF support 3.13.

### 21. Improve package metadata and release hygiene
**Where:** `pyproject.toml`, `.github/workflows/release-draft.yml`.

- Add `license`, `classifiers`, `[project.urls]`, keywords.
- Add a `CHANGELOG.md` (release notes currently generated from labels only).
- Add a `pre-commit` config (ruff, end-of-file-fixer, trailing-whitespace).
- Add `.DS_Store` to `.gitignore` (currently untracked in the repo root).

### 22. Test suite structure and coverage gaps
**Where:** `tests/test_cli.py` (892 lines, heavy setup duplication).

**Change:** Extract fixtures/builders for DB creation and fake embeddings;
split into `test_db.py`, `test_matching.py`, `test_scan.py`, `test_cli.py`.
Add tests for: cosine normalization, threshold boundaries, model mismatch
rejection, scan failure summary, near-duplicate behavior, migration from a
legacy schema, and `db optimize` group/row counts.

### 23. Reproducibility / evaluation harness
**Where:** new `benchmarks/` or `scripts/`.

**Change:** Add a small evaluation script using a labeled pair set (e.g. LFW
subset via DeepFace) to report accuracy/FAR/FRR per model and detector, justify
the chosen default (`ArcFace` + `retinaface`), and tune the decision threshold.
This turns model/threshold choices into measured decisions instead of defaults.

---

## P4 — Feature ideas (after the above)

- `match --directory` / batch matching of a source against a folder using the
  index (currently `compare` handles one pair at a time).
- `scan --prune` to drop DB rows for files that no longer exist.
- `export`/`import` of an index (portable JSON/parquet + embeddings).
- Duplicate-report command that lists near-duplicate image clusters.
- Web/desktop front-end or a simple results table (e.g. Rich) with thumbnails.

---

## Suggested sequencing

1. **P0 items 1–6** — correctness and ML quality; add focused tests with each.
2. **P1 items 7–9** — vectorized matching, module split, schema migrations.
3. **P2 items 14–17** — UX/reliability; safe destructive defaults.
4. **P3 items 19–23** — CI quality gates, packaging, evaluation harness.
5. **P4** — only after the core scoring contract is stable and benchmarked.

## Quick wins (low effort, high value)

- L2-normalize + cosine scoring (item 1).
- Log and summarize extraction failures (item 4).
- Require explicit `--overwrite` (item 14).
- Add Ruff + type checking + coverage gate to CI (item 19).
- Ignore `.DS_Store` and add license/classifiers (item 21).
