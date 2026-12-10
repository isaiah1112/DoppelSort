# DoppelSort

<p align="center">
  <img src="logo.png" alt="DoppelSort logo" />
</p>

DoppelSort is a Python CLI for scanning portrait directories, storing face
embeddings in SQLite, and comparing faces by cosine similarity. Use it to find
a doppelgänger in a local photo collection, compare two portraits directly, or
build a reusable face index.

**Documentation:** <https://isaiah1112.github.io/DoppelSort/>

[![Architecture diagram](https://gitdiagram.com/diagram-badge.svg)](https://gitdiagram.com/isaiah1112/doppelsort?utm_source=readme&utm_medium=badge)

## Features

- Recursive portrait scanning with exact and optional near-duplicate skipping.
- L2-normalized embeddings scored with cosine similarity and per-model
  thresholds.
- Vectorized NumPy matching with a model/dimension check on the index.
- Direct pair comparison, ranked gallery matches, JSON output, and scan
  summaries.
- SQLite index maintenance with duplicate reporting and cleanup.
- Labeled-pair evaluation for accuracy, FAR, FRR, and threshold sweeps.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --dev
uv run doppelsort scan ./portraits --db-path ./faces.db
uv run doppelsort match ./me.jpg --db-path ./faces.db --top-n 10
uv run doppelsort compare ./me.jpg ./candidate.jpg
```

Scans append by default; pass `--overwrite` to clear an existing index. Use
`-v/--verbose` or `-q/--quiet` to control logging.

On Apple Silicon macOS, uv also installs TensorFlow Metal acceleration. CI tests
Linux; other OS and architecture combinations are not part of the tested support
matrix. TensorFlow may print `No supported GPU was found.` on CPU-only machines.

## Documentation

- [Installation](https://isaiah1112.github.io/DoppelSort/installation/)
- [Usage](https://isaiah1112.github.io/DoppelSort/usage/)
- [CLI reference](https://isaiah1112.github.io/DoppelSort/cli-reference/)
- [Evaluating thresholds](https://isaiah1112.github.io/DoppelSort/evaluation/)
- [Database schema](https://isaiah1112.github.io/DoppelSort/schema/)
- [Development](https://isaiah1112.github.io/DoppelSort/development/)
- [Roadmap](ROADMAP.md) and [Changelog](CHANGELOG.md)

## Development

```bash
uv sync --dev
pre-commit install
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -q
uv run zensical build --clean --strict
```

Pytest enforces a minimum of 85% total coverage. Preview the documentation site
with `uv run zensical serve`. See the [development guide](https://isaiah1112.github.io/DoppelSort/development/)
for the release process, branch rules, and documentation deployment.

## License

DoppelSort is released under the MIT License. See [LICENSE](LICENSE) for the
full text.
