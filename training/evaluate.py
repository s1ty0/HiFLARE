"""Evaluate the matched FLARE and HiFLARE checkpoint-selection protocol."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_config import ARCHIVE, ARMS, CAP, HORIZONS, SEED, SELECTION, add_archived_helpers, development_inputs
from fetch_inputs import TRAINING, file_digest, read_json

add_archived_helpers()
from verify import ap_reference
from verify_author_draws import bootstrap
from verify_full_rise import equal_false_alarms, operating_point
from verify_pair import event_ids
from verify_strong_onset_replay import rematched_bootstrap


def checked_scores(path, design, horizons):
    with np.load(path, allow_pickle=False) as source:
        np.testing.assert_array_equal(source["rows"], design["rows"])
        np.testing.assert_array_equal(source["y48"], design["y48"])
        data = {key: source[key] for h in horizons for key in (f"y{h}", f"p{h}")}
    for h in horizons:
        score = data[f"p{h}"]
        if score.shape != design["rows"].shape or not ((0.0 <= score) & (score <= 1.0)).all():
            raise ValueError(f"Invalid {h}-cadence score array in {path}")
    if 480 in horizons:
        labels = data["y480"].astype("<i8", copy=False)
        digest = hashlib.sha256(labels.tobytes()).hexdigest()
        if digest != read_json(TRAINING / "kepler-array-sha256.json")["val"]["y480.npy"]:
            raise ValueError(f"The 480-cadence labels in {path} differ from the paper")
    return data


def select_trained(runs, arm, fraction, seed, design, selecting):
    path = runs / f"{arm}-{fraction}-s{seed}"
    report = read_json(path / "run.json")
    identity = report["identity"]
    if (identity["arm"], identity["fraction"], identity["seed"]) != (arm, fraction, seed):
        raise ValueError(f"Wrong run identity in {path}")
    if identity["smoke"] or report["test_opened"] or report["epochs_done"] < CAP:
        raise ValueError(f"{path} must supply at least {CAP} full development-only epochs")
    best = {}
    for epoch, entry in enumerate(report["validation"][:CAP], 1):
        file = path / f"validation_{epoch * identity['steps_per_epoch']}.npz"
        if entry["epoch"] != epoch or file.name != entry["file"] or file_digest(file) != entry["sha256"]:
            raise ValueError(f"Incomplete or modified epoch {epoch} in {path}")
        scores = checked_scores(file, design, HORIZONS[arm])
        for side, mask in selecting.items():
            ap = ap_reference(design["y48"][mask], scores["p48"][mask])
            if side not in best or ap > best[side][1]:
                best[side] = (epoch, ap, scores)
    for side, (epoch, ap, _) in best.items():
        recorded = report["selected"][side]
        if epoch != recorded["epoch"] or abs(ap - recorded["early_ap48"]) > 1e-12:
            raise ValueError(f"Early checkpoint choice does not reproduce for {arm}, {side}")
    return best


def select_archived(fraction, design, selecting):
    recorded = read_json(SELECTION / "selection.json")
    path = SELECTION / "selected-original-scores.npz"
    if file_digest(path) != recorded["scores_sha256"]:
        raise ValueError("Archived selected scores differ from their recorded SHA-256")
    result = {arm: {} for arm in ARMS}
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["rows"], design["rows"])
        for side, mask in selecting.items():
            for arm in ARMS:
                key = f"{fraction}_{arm}"
                run = recorded["runs"][key]
                curve = run["early_activity_ap"][side]["raw"]
                epoch = max(curve, key=lambda candidate: (curve[candidate], -int(candidate)))
                scores = {"p48": saved[f"{key}_{epoch}"]}
                if arm == "hiflare" and fraction == 100:
                    if epoch != "15":
                        raise ValueError("Expected full-training HiFLARE epoch 15 in the published archive")
                    full = ARCHIVE / "hiflare-full-epoch15.npz"
                    scores = checked_scores(full, design, HORIZONS[arm])
                    np.testing.assert_array_equal(scores["p48"], saved[f"{key}_{epoch}"])
                ap = ap_reference(design["y48"][mask], scores["p48"][mask])
                if epoch != run["selected_epochs"][side]["raw"] or abs(ap - curve[epoch]) > 1e-12:
                    raise ValueError(f"Frozen checkpoint choice does not reproduce for {arm}, {side}")
                result[arm][side] = (int(epoch), ap, scores)
    return result


def activity_metrics(mask, predictions, design, geometry):
    y = design["y48"][mask]
    rate = design["activity_rate"][mask, 0]
    metrics = {"windows": int(mask.sum()), "positive": int(y.sum()), "positive_prevalence": float(y.mean()),
               "persistence_ap48": ap_reference(y, geometry["active_origin"][mask].astype(float)),
               "history_rate_ap48": ap_reference(y, rate),
               "ap48": {arm: ap_reference(y, pred["p48"][mask]) for arm, pred in predictions.items()}}
    if "p480" in predictions["hiflare"]:
        hi = predictions["hiflare"]
        labels = hi["y480"][mask]
        metrics["ap480"] = {"hiflare": ap_reference(labels, hi["p480"][mask]),
                            "history_rate": ap_reference(labels, rate), "positive_prevalence": float(labels.mean())}
    return metrics


def evaluate(selection, design, geometry, selecting, folds):
    stars, quarter, y = (design[key] for key in ("stars", "quarter", "y48"))
    eligible = geometry["quiet_origin"] & (geometry["observed_prefix"] >= 48)
    events = geometry["event"]
    onset = (events >= 1) & (events <= 48)
    np.testing.assert_array_equal(onset[eligible], y[eligible])
    positives = eligible & onset
    if positives.sum() != 7062 or len(np.unique(event_ids(geometry, positives), axis=0)) != 7062:
        raise ValueError("Expected 7,062 unique covered development onsets")
    report = {}
    for side, selection_mask in selecting.items():
        held = np.isin(stars, folds[side]["evaluate"])
        picks = {arm: selection[arm][side] for arm in ARMS}
        predictions = {arm: picks[arm][2] for arm in ARMS}
        p = {arm: pred["p48"] for arm, pred in predictions.items()}
        periods = {}
        for lo, hi in ((7, 12), (13, 17)):
            mask = held & (quarter >= lo) & (quarter <= hi)
            covered = eligible & mask
            truth = onset[covered]
            reduced = {arm: score[covered] for arm, score in p.items()}
            matched_count, matched = equal_false_alarms(truth, reduced)
            activity_ci = bootstrap(y[mask], {arm: score[mask] for arm, score in p.items()}, stars[mask])["flare_matched"]
            alert_ci = rematched_bootstrap([(reduced[ARMS[0]], reduced[ARMS[1]])], stars[covered], truth, {"onsets": truth})
            transfer = {arm: operating_point(onset, score, mask.astype(np.int8), eligible & (selection_mask | mask))
                        for arm, score in p.items()}
            for arm, point in transfer.items():
                late = point["evaluation"]
                cut = late["threshold_inclusive"]
                hits = events[covered & onset & (p[arm] >= cut)] if cut is not None else []
                late["median_lead_hours"] = float(np.median(hits) * 29.4244 / 60) if len(hits) else None
                late["alerts_per_1000_origins"] = 1000 * (late["tp"] + late["fp"]) / int(covered.sum())
            periods[f"Q{lo}-Q{hi}"] = {
                "all_origins": activity_metrics(mask, predictions, design, geometry),
                "excluding_known_active_origins": activity_metrics(mask & ~geometry["active_origin"], predictions, design, geometry),
                "paired_ap48_gain_ci95": activity_ci, "threshold_transfer": transfer,
                "matched_false_alarms": matched_count, "matched_operating_points": matched,
                "paired_matched_recall_gain_ci95": alert_ci["individual_minus_ordinary_recall_ci95"]["onsets"],
            }
        report[side] = {"epochs": {arm: picks[arm][0] for arm in ARMS}, "periods": periods}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="directory of new training runs; omit to replay archived scores")
    parser.add_argument("--fraction", type=int, choices=(25, 50, 75, 100), default=100)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.runs and args.seed != SEED:
        parser.error("The archived PASP main comparison uses seed 42")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    design, geometry, selecting, folds = development_inputs()
    with threadpool_limits(limits=2):
        if args.runs:
            selection = {arm: select_trained(args.runs, arm, args.fraction, args.seed, design, selecting) for arm in ARMS}
        else:
            selection = select_archived(args.fraction, design, selecting)
        results = evaluate(selection, design, geometry, selecting, folds)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump({"source": "trained" if args.runs else "archived", "fraction": args.fraction, "seed": args.seed,
                   "test_opened": False, "candidate_epochs": [1, CAP], "directions": results}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.out)
