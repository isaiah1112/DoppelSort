"""Tests for the labeled-pair evaluation metrics."""

from pathlib import Path

import pytest

from doppelsort.evaluation import (
    ScoredPair,
    best_threshold,
    evaluate,
    load_labeled_pairs,
    threshold_candidates,
)


def test_evaluate_reports_accuracy_far_and_frr() -> None:
    scored = [
        ScoredPair(same=True, distance=0.10),
        ScoredPair(same=True, distance=0.40),
        ScoredPair(same=False, distance=0.50),
        ScoredPair(same=False, distance=0.70),
    ]

    strict = evaluate(scored, 0.35)
    assert strict.true_positives == 1
    assert strict.false_negatives == 1
    assert strict.true_negatives == 2
    assert strict.false_positives == 0
    assert strict.accuracy == 0.75
    assert strict.far == 0.0
    assert strict.frr == 0.5

    lenient = evaluate(scored, 0.50)
    assert lenient.false_positives == 1
    assert lenient.far == 0.5
    assert lenient.frr == 0.0


def test_best_threshold_maximizes_accuracy_without_false_accepts() -> None:
    scored = [
        ScoredPair(same=True, distance=0.10),
        ScoredPair(same=True, distance=0.40),
        ScoredPair(same=False, distance=0.50),
        ScoredPair(same=False, distance=0.70),
    ]

    best = best_threshold(scored)

    assert best.threshold == 0.40
    assert best.accuracy == 1.0
    assert best.far == 0.0
    assert best.frr == 0.0


def test_threshold_candidates_include_distances_and_midpoints() -> None:
    scored = [
        ScoredPair(same=True, distance=0.2),
        ScoredPair(same=False, distance=0.4),
        ScoredPair(same=True, distance=0.4),
    ]

    assert threshold_candidates(scored) == [0.2, 0.30000000000000004, 0.4]


def test_load_labeled_pairs_resolves_relative_paths(tmp_path) -> None:
    csv_path = tmp_path / "pairs.csv"
    csv_path.write_text(
        "image_a,image_b,label\na.jpg,b.jpg,same\n/absolute/c.jpg,d.jpg,0\n",
        encoding="utf-8",
    )

    pairs = load_labeled_pairs(csv_path)

    assert pairs[0].image_a == tmp_path / "a.jpg"
    assert pairs[0].image_b == tmp_path / "b.jpg"
    assert pairs[0].same is True
    assert pairs[1].image_a == Path("/absolute/c.jpg")
    assert pairs[1].image_b == tmp_path / "d.jpg"
    assert pairs[1].same is False


def test_load_labeled_pairs_rejects_bad_input(tmp_path) -> None:
    no_header = tmp_path / "no_header.csv"
    no_header.write_text("a,b,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain columns"):
        load_labeled_pairs(no_header)

    bad_label = tmp_path / "bad_label.csv"
    bad_label.write_text("image_a,image_b,label\na.jpg,b.jpg,maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported label"):
        load_labeled_pairs(bad_label)

    empty = tmp_path / "empty.csv"
    empty.write_text("image_a,image_b,label\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not contain any labeled pairs"):
        load_labeled_pairs(empty)
