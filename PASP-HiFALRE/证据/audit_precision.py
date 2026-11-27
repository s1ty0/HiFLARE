"""Recount the frozen TY-A 48-step validation predictions at precision floors."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "TY-A" / "results"
PILOT = RESULTS / "tau-forecast-pilot-v1" / "run-20261118-220848" / "final"
RATIO = RESULTS / "tau-forecast-ratio-v1" / "run-20261119-122556-lLdcLB" / "final"
FILES = {
    "control": PILOT / "control" / "selected_predictions.npz",
    "auxiliary": PILOT / "auxiliary" / "selected_predictions.npz",
    "global_tau": PILOT / "global_tau" / "selected_predictions.npz",
    "relative_tau": RATIO / "relative_tau" / "selected_predictions.npz",
}
FLOORS = {
    "archived_auxiliary_precision": Fraction(944, 944 + 1176),
    "round_45_percent": Fraction(45, 100),
}
PAIR_KEYS = ("rows", "blocks", "y48", "eligible48")


def score_curve(y, scores):
    order = np.argsort(scores)[::-1]
    ordered_scores = scores[order]
    ends = np.flatnonzero(np.r_[ordered_scores[1:] != ordered_scores[:-1], True])
    true_hits = np.cumsum(y[order], dtype=np.int64)[ends]
    return ordered_scores[ends], true_hits, ends + 1 - true_hits


def audit_threshold(y, scores, threshold):
    alarms = scores >= threshold if threshold is not None else np.zeros_like(y, dtype=bool)
    tp = int(y[alarms].sum())
    fp = int(alarms.sum()) - tp
    return {
        "threshold_inclusive": threshold,
        "tp": tp,
        "fp": fp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / int(y.sum()),
    }


def choose_threshold(y, scores, curve, feasible):
    thresholds, tp, fp = curve
    feasible_indices = np.flatnonzero(feasible)
    if not feasible_indices.size:
        return audit_threshold(y, scores, None)
    # Alarms are nested. For the same hit count use the earliest feasible cutoff.
    idx = feasible_indices[np.argmax(tp[feasible_indices])]
    result = audit_threshold(y, scores, float(thresholds[idx]))
    assert (result["tp"], result["fp"]) == (int(tp[idx]), int(fp[idx]))
    return result


def main():
    with np.load(FILES["auxiliary"], allow_pickle=False) as data:
        reference = {key: data[key] for key in PAIR_KEYS}
    masks = [(reference["blocks"] == k) & reference["eligible48"] for k in range(2)]
    labels = [reference["y48"][mask] for mask in masks]
    assert all(np.isin(y, (0, 1)).all() for y in labels)
    assert len(reference["rows"]) == len(np.unique(reference["rows"])) == 261_313
    assert (int(labels[1].sum()), int((labels[1] == 0).sum())) == (7551, 117_739)
    report = {
        "scope": "Frozen predictions, validation only, 48-step activity labels",
        "counts": {name: {"positive": int(y.sum()), "negative": int((y == 0).sum())}
                   for name, y in zip(("front", "rear"), labels)},
        "precision_floors": {name: str(floor) for name, floor in FLOORS.items()},
        "models": {},
    }
    expected_rear_at_fpr_one = {
        "control": (937, 1171), "auxiliary": (944, 1176),
        "global_tau": (940, 1162), "relative_tau": (944, 1155),
    }
    for name, path in FILES.items():
        with np.load(path, allow_pickle=False) as data:
            assert all(np.array_equal(data[k], reference[k]) for k in PAIR_KEYS), name
            scores = [data["p48"][mask] for mask in masks]
        assert all(np.isfinite(score).all() for score in scores), name
        curves = [score_curve(y, score) for y, score in zip(labels, scores)]
        rear = curves[1]
        fpr_check = choose_threshold(labels[1], scores[1], rear, rear[2] * 100 <= 117_739)
        assert (fpr_check["tp"], fpr_check["fp"]) == expected_rear_at_fpr_one[name]
        model = {"source": path.relative_to(ROOT).as_posix(), "rear_fpr_at_most_1pct": fpr_check}
        for floor_name, floor in FLOORS.items():
            selected = [choose_threshold(y, score, curve,
                        curve[1] * floor.denominator >= (curve[1] + curve[2]) * floor.numerator)
                        for y, score, curve in zip(labels, scores, curves)]
            model[floor_name] = {
                "front": selected[0],
                "rear_at_front_threshold": audit_threshold(labels[1], scores[1],
                                                           selected[0]["threshold_inclusive"]),
                "rear_descriptive": selected[1],
            }
        report["models"][name] = model
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
