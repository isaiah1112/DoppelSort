# DoppelSort

<p align="center">
  <img src="logo.png" alt="DoppelSort logo" />
</p>

DoppelSort is a Python CLI for scanning portrait directories, storing face embeddings in SQLite, and comparing faces by similarity or distance.

## Installation

Requires Python 3.12. Use uv to create the project environment and install the
declared runtime dependencies, including DeepFace with its TensorFlow backend:

```bash
uv sync --dev
uv run doppelsort --help
```

You can also invoke the CLI as a Python module:

```bash
uv run python -m doppelsort --help
```

The project pins TensorFlow to the version used by its current DeepFace stack;
use `uv sync` rather than installing DeepFace or TensorFlow separately.
On Apple Silicon macOS, uv also installs the optional TensorFlow Metal
acceleration package. It is not installed on Linux or other architectures.

The project is currently tested in GitHub Actions on Linux. TensorFlow Metal
acceleration is available on Apple Silicon macOS; other OS and architecture
combinations are not currently part of the project's tested support matrix.

## Tests and coverage

Install the development dependencies and run the unit tests with coverage:

```bash
uv sync --dev
uv run pytest -q
```

Pytest reports line and branch coverage for `doppelsort` in the terminal,
including lines and branches not exercised by the tests. Tests are grouped into
database, matching, scan, and CLI modules with shared builders in
`tests/support.py`. To create a browsable HTML report in `htmlcov/`, run:

```bash
uv run pytest --cov-report=html
```

## Contributing and releases

Install the pre-commit hooks before submitting a change:

```bash
pre-commit install
```

The hooks run Ruff formatting and lint fixes, trim trailing whitespace, and
validate YAML and TOML files. Run the same checks and the type checker directly
with:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```

CI runs these checks before the tests. Pytest enforces a minimum of 85% total
coverage. Record user-facing changes in `CHANGELOG.md` under `Unreleased`;
released entries use semantic version headings.

Changes are made on short-lived branches and merged into `main` through pull
requests after the GitHub Actions checks pass. Dependency changes should update
both `pyproject.toml` and `uv.lock`; CI checks that the lockfile remains current.
Configure a repository ruleset for `main` to require pull requests and the
`Test (Python 3.12, Ubuntu)` status check, and to block force pushes and branch
deletion.

Releases use semantic versions and tags in the form `vMAJOR.MINOR.PATCH`.
Update the project version in `pyproject.toml` and regenerate `uv.lock` in the
release pull request. After that change is merged, create the matching tag on
the resulting `main` commit. A GitHub Actions workflow checks the tag against
the project version, builds the distributions, and opens a draft GitHub
Release with generated release notes. Review the draft before publishing.

## CLI overview

```bash
uv run doppelsort --help
```

Global options: `-v/--verbose` enables debug logging and `-q/--quiet` limits
logging to errors. Log output goes to stderr so it does not mix with command
results.

Available commands:

- `scan`: scan one or more directories and build or extend a SQLite face index while skipping exact duplicate images before DeepFace runs
- `compare`: compare two portrait images directly and print similarity and distance scores
- `match`: compare a source image against a SQLite face index and rank the closest matches
- `db info`: print database summary statistics including hash-based duplicate counts
- `db optimize`: remove duplicate face rows, keeping the lowest-ID row for each embedding per image content hash (or image path in older indexes)

## Build a face index

```bash
uv run doppelsort scan ./targets --db-path ./faces.db --overwrite
uv run doppelsort scan ./targets_a ./targets_b --db-path ./faces.db --append
```

Arguments:

- `target_dirs`: one or more directories containing images to index

Options:

- `--db-path`: destination SQLite database path (default: `faces.db`)
- `--model-name`: DeepFace embedding model (default: `ArcFace`)
- `--detector-backend`: face detection backend (default: `retinaface`; choices: `retinaface`, `mtcnn`, `opencv`, `ssd`, `dlib`, `mediapipe`)
- `--append / --overwrite`: append to the existing index (default) or explicitly clear it before scanning
- `--near-duplicate-threshold`: skip images whose 64-bit perceptual hash is within N bits of an indexed image (default: `0`, disabled)
- `--workers`: threads used to hash images before serial DeepFace inference (default: `4`)
- `--json`: emit a machine-readable report with counts and per-file errors on stdout

The scan command indexes every detected face in each supported image (`.png`,
`.jpg`, `.jpeg`, `.bmp`, or `.webp`), searching each target directory
recursively while skipping hidden files/directories and symlinked directories.
Perceptual hashes honor EXIF orientation, and zero-byte files are reported as
failures without invoking DeepFace. It computes a SHA-256 `content_hash` and records a lightweight
perceptual hash when possible. Files with identical content hashes are skipped
before DeepFace extraction, including copies already present in the index when
using `--append`. Set `--near-duplicate-threshold` to a small Hamming distance
(for example `6`) to skip visually similar images as well; the perceptual hash
is only computed when this option is enabled. Hashing and file metadata are
precomputed with `--workers` threads while DeepFace inference remains serial;
DeepFace reuses its loaded model within the scan process.

After each run the scan command prints the number of indexed faces and, when
applicable, counts of skipped duplicate and near-duplicate images, images with
no detected face, and images that failed during extraction. `--json` replaces
the human summary with a JSON object containing the same counts plus an
`errors` array of per-file failure messages. Per-image extraction failures are also
logged at `WARNING`.

Scans append by default and preserve existing face and image rows. Pass
`--overwrite` explicitly to clear the index before scanning. When scanning
multiple directories, each directory is committed after it completes, so
earlier directories remain saved if a later one fails.

The index stores compact `float32` embeddings as SQLite `BLOB` data, with
image and face metadata.

## SQLite schema and duplicate tracking

The database records both image metadata and face metadata.

Current image metadata includes:

- `image_path`
- `content_hash`
- `perceptual_hash`
- `timestamp`
- `file_size`
- `mtime`

Current face metadata includes:

- `id`
- `image_path`
- `bbox`
- `embedding`
- `embedding_norm`
- `timestamp`
- `content_hash`
- `perceptual_hash`
- `image_id`

The metadata supports:

- exact duplicate files (`content_hash` match)
- perceptual similarity metadata (`perceptual_hash`), which can be used for
  later near-duplicate workflows
- image records and the face detections associated with them

## Compare two portraits directly

```bash
uv run doppelsort compare ./source.jpg ./target.jpg
uv run doppelsort compare ./source.jpg ./target.jpg --by-distance
uv run doppelsort compare ./source.jpg ./target.jpg --json
```

This command compares two images and prints the same text output style as `match`:

```text
1. /path/to/target.jpg | distance=12.34% | similarity=87.66% | match=yes
```

Both commands L2-normalize face embeddings and compare them with cosine
similarity. Displayed values are `similarity = cosine_similarity` and
`distance = 1 - similarity`, scaled to 0-100 for text output. This shared
scoring method keeps `compare` and SQLite-backed `match` results consistent
for the same pair of embeddings. The displayed values range from 0 to 100:

- `similarity`: higher is better
- `distance`: lower is better

For portrait images containing more than one detected face, `compare`, `match`,
and the indexing path use the largest detected face (by bounding-box area) as
the subject. Scan indexes every detected face so a gallery can contain multiple
people.

The `match` field is a decision based on a cosine-distance threshold. The
default threshold is chosen per model from DeepFace's published values (for
example `0.68` for `ArcFace`); override it with `--threshold`. These are
normalized scores and threshold decisions, not calibrated probabilities or
identity-confidence estimates.

`--by-similarity` is the default sort order; `--by-distance` sorts from lowest
distance upward. Add `--json` to either command for a JSON array of result
objects; JSON results include `is_match` as a boolean.

SQLite-backed `match` loads all embeddings into one NumPy matrix and scores
them with a single vectorized operation before selecting the top rows, so
ranking does not loop over faces in Python. A synthetic benchmark is available
at `benchmarks/benchmark_match.py`.

### Evaluate thresholds on labeled pairs

Create a CSV with paths relative to the CSV file and a truth label, then score
it with the default threshold or sweep all observed thresholds:

```csv
image_a,image_b,label
people/alice-1.jpg,people/alice-2.jpg,same
people/alice-1.jpg,people/bob-1.jpg,different
```

```bash
uv run python benchmarks/evaluate_pairs.py --pairs pairs.csv --sweep
uv run python benchmarks/evaluate_pairs.py --pairs pairs.csv --model-name Facenet --detector-backend mtcnn
```

The report includes accuracy, false-accept rate (FAR), false-reject rate (FRR),
and the per-threshold sweep. Use it to validate the default `ArcFace` and
`retinaface` choices against your own labeled data.

## Match a source portrait against the index

```bash
uv run doppelsort match ./source.jpg --db-path ./faces.db --top-n 10
uv run doppelsort match ./source.jpg --db-path ./faces.db --by-distance --json
```

This workflow extracts the source image's face embedding, loads indexed face
embeddings from SQLite, and returns at most `--top-n` candidates (default: 5).
The required `--db-path` must point to an existing index created with `scan`.

The sort behavior is:

- `--by-similarity`: highest similarity first
- `--by-distance`: lowest distance first

Text results contain the image path, distance, similarity, and match decision for
each indexed face. JSON results also include the face record's `id`, `bbox`, and
`is_match` boolean. Use `--threshold` to override the per-model cosine-distance
match threshold.

## Inspect and maintain the SQLite database

```bash
uv run doppelsort db info ./faces.db
uv run doppelsort db optimize ./faces.db
```

`db info` reports summary stats such as:

- `rows`: total face entries in the SQLite database
- `unique_images`: number of distinct image paths with face rows
- `unique_embeddings`: number of distinct embedding vectors
- `duplicate_groups`: number of content-hash-and-embedding groups containing
  repeated face rows (falls back to image path for legacy indexes without
  `content_hash`)
- `duplicate_rows`: number of excess rows across those duplicate groups, i.e.
  the rows `db optimize` would remove
- `model_name`: embedding model recorded when the index was created
- `embedding_dim`: embedding vector length recorded with the index
- `unique_content_hashes`: number of distinct image content hashes
- `duplicate_content_hashes`: number of content-hash groups appearing more
  than once
- `first_seen` / `last_seen`: earliest and latest face insertion timestamps
  (Unix timestamps)

`duplicate_groups` counts duplicate groups while `duplicate_rows` counts the
excess rows across them; both use the same grouping key as `db optimize`.
`unique_images` counts distinct image paths with indexed face rows, while
`unique_embeddings` counts distinct embedding vectors. One image can produce
multiple face embeddings.

`db optimize` removes duplicate face rows and keeps the row with the lowest ID
for each embedding grouped by `content_hash` when that column exists, or by
`image_path` for older databases. Rows with a `NULL` content hash fall back to
their `image_path`, so unrelated legacy rows are not merged. For current
indexes, identical image files with matching embeddings therefore share a
deduplication group even if their paths differ. The command reports both the
number of duplicate groups and the number of removed rows.

`scan` records the embedding `model_name` and `embedding_dim` in an
`index_meta` table. `match` refuses an index built with a different model or
embedding dimension instead of silently comparing incompatible vectors.
Legacy indexes without `index_meta` remain readable.

## Notes

- Scan, compare, and match print a CPU warning when TensorFlow reports no GPU.
- The database uses SQLite WAL mode and adds missing image/hash metadata columns
  when opening an older index for scanning, preserving compatibility with
  earlier face tables.

## License

DoppelSort is released under the MIT License. See `LICENSE` for the full text.
