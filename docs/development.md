# Development

## Setup

```bash
uv sync --dev
pre-commit install
```

The environment includes Ruff, mypy, pytest with coverage, and MkDocs Material.
Do not install DeepFace or TensorFlow separately.

## Checks

Run the same checks as CI before pushing:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -q
uv run doppelsort --help
uv build
```

Ruff targets Python 3.12 with a 120-character line length. Pytest enforces a
minimum of 85% total coverage for `doppelsort`; the suite is split by concern
into `test_db.py`, `test_matching.py`, `test_scan.py`, `test_evaluation.py`, and
`test_cli.py`, with shared builders in `tests/support.py`.

Tests may import public helpers from `doppelsort.cli`, but monkeypatch DeepFace
through `doppelsort.embeddings` so module-level lookups in `indexing.py` and
`matching.py` see the patch.

## Documentation

Preview the site locally:

```bash
uv run mkdocs serve
```

Build it exactly as CI does, treating warnings as errors:

```bash
uv run mkdocs build --strict
```

Documentation sources live in `docs/`, with navigation and theme settings in
`mkdocs.yml`. Update the relevant page when CLI options, defaults, output, or
schema behavior change. Record user-facing changes in `CHANGELOG.md` under
`Unreleased` using Keep a Changelog categories.

## Publishing docs

The `Docs` GitHub Actions workflow builds the site and deploys it to GitHub
Pages on every push to `main`. It enables Pages with **GitHub Actions** as the
source on its first run. If organization policy blocks that, set **Pages > Build
and deployment > Source** to **GitHub Actions** manually. The published site is
<https://isaiah1112.github.io/DoppelSort/>.

## Branches and releases

Make changes on short-lived branches and merge into `main` through pull requests
after the GitHub Actions checks pass. Dependency changes should update both
`pyproject.toml` and `uv.lock`; CI verifies the lockfile is current. Configure a
repository ruleset for `main` to require pull requests and the
`Test (Python 3.12, Ubuntu)` status check, and to block force pushes and branch
deletion.

Releases use semantic versions and tags in the form `vMAJOR.MINOR.PATCH`.
Update the version in `pyproject.toml`, regenerate `uv.lock`, and merge the
release pull request. Create the matching tag on the resulting `main` commit. A
workflow checks the tag against the project version, builds the distributions,
and opens a draft GitHub Release with generated notes. Review the draft before
publishing.
