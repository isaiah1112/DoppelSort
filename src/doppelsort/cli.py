from __future__ import annotations

import json as json_module
import logging
from pathlib import Path

import click

from .db import get_db_summary, optimize_db
from .indexing import index_target_directories
from .matching import (
    _format_result_line,
    compare_images,
    find_top_matches,
    match_source_to_db,
)


def _warn_if_cpu_only() -> None:
    try:
        import tensorflow as tf
    except Exception:
        return

    try:
        gpus = tf.config.list_physical_devices("GPU")
    except (AttributeError, RuntimeError, ValueError):
        gpus = []

    if not gpus:
        click.echo(
            "Warning: TensorFlow is running on CPU because no GPU device was detected. Performance may be slower.",
            err=True,
        )


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Match a source portrait against indexed candidate faces or build a face index from a target directory.",
)
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging.")
@click.option("-q", "--quiet", is_flag=True, help="Only log errors.")
def main(verbose: bool, quiet: bool) -> None:
    """CLI entry point for indexing and matching portraits."""
    if verbose and quiet:
        raise click.UsageError("--verbose and --quiet are mutually exclusive.")
    level = logging.DEBUG if verbose else logging.ERROR if quiet else logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


@main.group("db")
def db() -> None:
    """Inspect or maintain the SQLite face index."""
    return


@db.command("info")
@click.argument("db_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def db_info(db_path: Path) -> None:
    """Print summary information about the face database."""
    try:
        summary = get_db_summary(db_path)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Database: {db_path}")
    click.echo(f"rows: {summary['rows']}")
    click.echo(f"unique_images: {summary['unique_images']}")
    click.echo(f"unique_embeddings: {summary['unique_embeddings']}")
    click.echo(f"duplicate_groups: {summary['duplicate_groups']}")
    click.echo(f"duplicate_rows: {summary['duplicate_rows']}")
    click.echo(f"model_name: {summary['model_name']}")
    click.echo(f"embedding_dim: {summary['embedding_dim']}")
    if summary["unique_content_hashes"] is not None:
        click.echo(f"unique_content_hashes: {summary['unique_content_hashes']}")
    if summary["duplicate_content_hashes"] is not None:
        click.echo(f"duplicate_content_hashes: {summary['duplicate_content_hashes']}")
    if summary["first_seen"] is not None:
        click.echo(f"first_seen: {summary['first_seen']}")
    if summary["last_seen"] is not None:
        click.echo(f"last_seen: {summary['last_seen']}")


@db.command("optimize")
@click.argument("db_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def db_optimize(db_path: Path) -> None:
    """Remove duplicate face rows while keeping the earliest record for each image + embedding."""
    try:
        result = optimize_db(db_path)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Removed {result['removed_rows']} duplicate rows from {db_path}")
    click.echo(f"Duplicate groups: {result['duplicate_groups']}")
    click.echo(f"Rows after optimization: {result['rows_after']}")


@main.command("scan")
@click.argument("target_dirs", nargs=-1, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--db-path",
    default="faces.db",
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Destination SQLite database path for the face index.",
)
@click.option(
    "--model-name",
    default="ArcFace",
    show_default=True,
    help="DeepFace embedding model to use while indexing target portraits.",
)
@click.option(
    "--detector-backend",
    default="retinaface",
    show_default=True,
    type=click.Choice(["retinaface", "mtcnn", "opencv", "ssd", "dlib", "mediapipe"], case_sensitive=False),
    help="Detector backend used to find faces in the target image set.",
)
@click.option(
    "--overwrite/--append",
    default=False,
    show_default=True,
    help="Clear the existing index before scanning (explicit --overwrite) or append new faces to the database.",
)
@click.option(
    "--near-duplicate-threshold",
    default=0,
    show_default=True,
    type=click.IntRange(0, 64),
    help="Skip images whose perceptual hash is within N bits of an indexed image. 0 disables the check.",
)
@click.option(
    "--workers",
    default=4,
    show_default=True,
    type=click.IntRange(1, 32),
    help="Number of threads used to hash images before inference.",
)
@click.option("--json", "as_json", is_flag=True, help="Print a machine-readable scan report and suppress human output.")
def scan(
    target_dirs: tuple[Path, ...],
    db_path: Path,
    model_name: str,
    detector_backend: str,
    overwrite: bool,
    near_duplicate_threshold: int,
    workers: int,
    as_json: bool,
) -> None:
    """Scan one or more directories of portraits and create or extend a SQLite face index."""
    _warn_if_cpu_only()
    if not target_dirs:
        raise click.UsageError("At least one target directory is required.")

    try:
        stats = index_target_directories(
            target_dirs=list(target_dirs),
            db_path=db_path,
            model_name=model_name,
            detector_backend=detector_backend,
            overwrite=overwrite,
            near_duplicate_threshold=near_duplicate_threshold,
            workers=workers,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if as_json:
        click.echo(
            json_module.dumps(
                {
                    "db_path": str(db_path),
                    "model_name": model_name,
                    "indexed": stats.indexed,
                    "skipped_duplicate": stats.skipped_duplicate,
                    "skipped_near_duplicate": stats.skipped_near_duplicate,
                    "no_face": stats.no_face,
                    "failed": stats.failed,
                    "errors": stats.errors,
                },
                sort_keys=True,
            )
        )
        return

    click.echo(f"Indexed {stats.indexed} faces into {db_path}")
    if stats.skipped_duplicate:
        click.echo(f"Skipped {stats.skipped_duplicate} duplicate images")
    if stats.skipped_near_duplicate:
        click.echo(f"Skipped {stats.skipped_near_duplicate} near-duplicate images")
    if stats.no_face:
        click.echo(f"No face detected in {stats.no_face} images", err=True)
    if stats.failed:
        click.echo(f"Failed to process {stats.failed} images", err=True)


@main.command("compare")
@click.argument("source_image", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("target_image", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--model-name",
    default="ArcFace",
    show_default=True,
    help="DeepFace embedding model to use for the comparison.",
)
@click.option(
    "--detector-backend",
    default="retinaface",
    show_default=True,
    type=click.Choice(["retinaface", "mtcnn", "opencv", "ssd", "dlib", "mediapipe"], case_sensitive=False),
    help="Detector backend used to find faces in the source and target images.",
)
@click.option(
    "--by-similarity/--by-distance",
    default=True,
    help="Rank the comparison by the highest similarity score or the lowest distance value (lower distance is better).",
)
@click.option(
    "--threshold",
    default=None,
    type=click.FloatRange(0.0, 2.0),
    help="Cosine-distance threshold for the match decision (default: per-model threshold).",
)
@click.option(
    "--json",
    is_flag=True,
    default=False,
    help="Emit the result as JSON instead of a text row.",
)
def compare(
    source_image: Path,
    target_image: Path,
    model_name: str,
    detector_backend: str,
    by_similarity: bool,
    threshold: float | None,
    json: bool,
) -> None:
    """Compare two portraits and report their similarity and distance scores."""
    _warn_if_cpu_only()
    sort_by = "similarity" if by_similarity else "distance"
    try:
        results = compare_images(
            source_image=source_image,
            target_image=target_image,
            model_name=model_name,
            detector_backend=detector_backend,
            sort_by=sort_by,
            threshold=threshold,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if json:
        click.echo(json_module.dumps(results, indent=2))
        return

    for idx, result in enumerate(results, start=1):
        click.echo(_format_result_line(idx, result))


@main.command("match")
@click.argument("source_image", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--db-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="SQLite face index created by the scan command.",
)
@click.option(
    "--top-n",
    default=5,
    show_default=True,
    type=click.IntRange(1),
    help="Return the N closest matches from the SQLite database.",
)
@click.option(
    "--model-name",
    default="ArcFace",
    show_default=True,
    help="DeepFace embedding model to use for the source image comparison.",
)
@click.option(
    "--detector-backend",
    default="retinaface",
    show_default=True,
    type=click.Choice(["retinaface", "mtcnn", "opencv", "ssd", "dlib", "mediapipe"], case_sensitive=False),
    help="Detector backend used to find the face in the source image.",
)
@click.option(
    "--by-similarity/--by-distance",
    default=True,
    help="Rank matches by the highest similarity score or the lowest distance value (lower distance is better).",
)
@click.option(
    "--threshold",
    default=None,
    type=click.FloatRange(0.0, 2.0),
    help="Cosine-distance threshold for the match decision (default: per-model threshold).",
)
@click.option(
    "--json",
    is_flag=True,
    default=False,
    help="Emit the results as JSON instead of a text table.",
)
def match(
    source_image: Path,
    db_path: Path,
    top_n: int,
    model_name: str,
    detector_backend: str,
    by_similarity: bool,
    threshold: float | None,
    json: bool,
) -> None:
    """Match a source portrait against faces already indexed in SQLite."""
    _warn_if_cpu_only()
    sort_by = "similarity" if by_similarity else "distance"
    try:
        results = match_source_to_db(
            source_image=source_image,
            db_path=db_path,
            top_n=top_n,
            model_name=model_name,
            detector_backend=detector_backend,
            sort_by=sort_by,
            threshold=threshold,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if json:
        click.echo(json_module.dumps(results, indent=2))
        return

    for idx, result in enumerate(results, start=1):
        click.echo(_format_result_line(idx, result))


if __name__ == "__main__":
    main()
