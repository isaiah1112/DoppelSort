from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

LABELS = {"1", "true", "yes", "same", "match"}
NEGATIVE_LABELS = {"0", "false", "no", "different", "nonmatch"}


@dataclass(frozen=True)
class LabeledPair:
    image_a: Path
    image_b: Path
    same: bool


@dataclass(frozen=True)
class ScoredPair:
    same: bool
    distance: float


@dataclass(frozen=True)
class Metrics:
    threshold: float
    pairs: int
    accuracy: float
    far: float
    frr: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int


def load_labeled_pairs(path: Path) -> list[LabeledPair]:
    """Read ``image_a,image_b,label`` rows, resolving paths next to the CSV."""
    base = path.parent
    pairs: list[LabeledPair] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"image_a", "image_b", "label"}
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError(f"{path} must contain columns: image_a, image_b, label")
        for line_number, row in enumerate(reader, start=2):
            raw_label = (row.get("label") or "").strip().lower()
            if raw_label in LABELS:
                same = True
            elif raw_label in NEGATIVE_LABELS:
                same = False
            else:
                raise ValueError(f"{path}:{line_number}: unsupported label {raw_label!r}")

            image_a = (row.get("image_a") or "").strip()
            image_b = (row.get("image_b") or "").strip()
            if not image_a or not image_b:
                raise ValueError(f"{path}:{line_number}: image paths must not be empty")
            pairs.append(
                LabeledPair(
                    image_a=Path(image_a) if Path(image_a).is_absolute() else base / image_a,
                    image_b=Path(image_b) if Path(image_b).is_absolute() else base / image_b,
                    same=same,
                )
            )
    if not pairs:
        raise ValueError(f"{path} does not contain any labeled pairs")
    return pairs


def evaluate(scored_pairs: list[ScoredPair], threshold: float) -> Metrics:
    """Measure accuracy, false-accept rate, and false-reject rate."""
    true_positives = false_positives = true_negatives = false_negatives = 0
    for pair in scored_pairs:
        predicted = pair.distance <= threshold
        if pair.same and predicted:
            true_positives += 1
        elif pair.same:
            false_negatives += 1
        elif predicted:
            false_positives += 1
        else:
            true_negatives += 1

    total = len(scored_pairs)
    positives = true_positives + false_negatives
    negatives = true_negatives + false_positives
    correct = true_positives + true_negatives
    return Metrics(
        threshold=threshold,
        pairs=total,
        accuracy=correct / total if total else 0.0,
        far=false_positives / negatives if negatives else 0.0,
        frr=false_negatives / positives if positives else 0.0,
        true_positives=true_positives,
        false_positives=false_positives,
        true_negatives=true_negatives,
        false_negatives=false_negatives,
    )


def threshold_candidates(scored_pairs: list[ScoredPair]) -> list[float]:
    """Return observed distances and midpoints as threshold candidates."""
    distances = sorted({pair.distance for pair in scored_pairs})
    candidates = set(distances)
    candidates.update((left + right) / 2.0 for left, right in zip(distances, distances[1:], strict=False))
    return sorted(candidates)


def best_threshold(scored_pairs: list[ScoredPair]) -> Metrics:
    """Choose the threshold with the highest accuracy, preferring low FAR."""
    if not scored_pairs:
        raise ValueError("At least one scored pair is required")
    results = [evaluate(scored_pairs, threshold) for threshold in threshold_candidates(scored_pairs)]
    return max(results, key=lambda item: (item.accuracy, -item.far, -item.frr, -item.threshold))
