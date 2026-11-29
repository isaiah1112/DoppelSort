"""Evaluate model/detector thresholds on a labeled pair set.

CSV format (paths are resolved relative to the CSV directory):

    image_a,image_b,label
    people/alice-1.jpg,people/alice-2.jpg,same
    people/alice-1.jpg,people/bob-1.jpg,different

Run from the repository root:

    .venv/bin/python benchmarks/evaluate_pairs.py --pairs pairs.csv
    .venv/bin/python benchmarks/evaluate_pairs.py --pairs pairs.csv --sweep
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from doppelsort.embeddings import _extract_face_entries, _select_primary_face
from doppelsort.evaluation import (
    Metrics,
    ScoredPair,
    best_threshold,
    evaluate,
    load_labeled_pairs,
    threshold_candidates,
)
from doppelsort.models import DEFAULT_MATCH_THRESHOLD, MODEL_COSINE_DISTANCE_THRESHOLDS


def embedding_for(path: Path, model_name: str, detector_backend: str, cache: dict[Path, np.ndarray]) -> np.ndarray:
    if path not in cache:
        faces = _extract_face_entries(path, model_name, detector_backend)
        cache[path] = _select_primary_face(faces)["embedding"]
    return cache[path]


def score_pairs(
    pairs,
    model_name: str,
    detector_backend: str,
) -> list[ScoredPair]:
    cache: dict[Path, np.ndarray] = {}
    scored: list[ScoredPair] = []
    for index, pair in enumerate(pairs, start=1):
        try:
            left = embedding_for(pair.image_a, model_name, detector_backend, cache)
            right = embedding_for(pair.image_b, model_name, detector_backend, cache)
        except ValueError as exc:
            raise ValueError(f"pair {index} ({pair.image_a} vs {pair.image_b}): {exc}") from exc
        scored.append(ScoredPair(same=pair.same, distance=1.0 - float(np.dot(left, right))))
        print(f"[{index}/{len(pairs)}] distance={scored[-1].distance:.4f} label={'same' if pair.same else 'different'}")
    return scored


def format_metrics(label: str, metrics: Metrics) -> str:
    return (
        f"{label}: threshold={metrics.threshold:.4f} pairs={metrics.pairs} "
        f"accuracy={metrics.accuracy:.2%} FAR={metrics.far:.2%} FRR={metrics.frr:.2%} "
        f"TP={metrics.true_positives} FP={metrics.false_positives} "
        f"TN={metrics.true_negatives} FN={metrics.false_negatives}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True, help="CSV with image_a,image_b,label columns")
    parser.add_argument("--model-name", default="ArcFace")
    parser.add_argument("--detector-backend", default="retinaface")
    parser.add_argument("--threshold", type=float, default=None, help="Override the configured model threshold")
    parser.add_argument("--sweep", action="store_true", help="Print accuracy/FAR/FRR across candidate thresholds")
    args = parser.parse_args()

    pairs = load_labeled_pairs(args.pairs)
    scored = score_pairs(pairs, args.model_name, args.detector_backend)

    threshold = args.threshold
    if threshold is None:
        threshold = MODEL_COSINE_DISTANCE_THRESHOLDS.get(args.model_name, DEFAULT_MATCH_THRESHOLD)

    print()
    print(format_metrics(f"configured {args.model_name} / {args.detector_backend}", evaluate(scored, threshold)))
    print(format_metrics("best observed", best_threshold(scored)))

    if args.sweep:
        print()
        print("threshold,accuracy,far,frr")
        for candidate in threshold_candidates(scored):
            metrics = evaluate(scored, candidate)
            print(f"{candidate:.4f},{metrics.accuracy:.4f},{metrics.far:.4f},{metrics.frr:.4f}")


if __name__ == "__main__":
    main()
