"""Recount paired validation scores, including de-duplicated confirmed onsets."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "PASP-HiFALRE" / "\u8bc1\u636e"))
sys.path.insert(0, str(ROOT / "TY-A/code/lead-time-audit-v1"))
from audit_precision import audit_threshold, choose_threshold, score_curve
from audit_scores import event_ids, rate_interval


ARMS = ("auxiliary", "relative_tau")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def summarize(y, p, cut):
    result = audit_threshold(y, p, cut)
    _, tp, fp = score_curve(y, p)
    positives, negatives = int(y.sum()), int((y == 0).sum())
    result.update(positives=positives, negatives=negatives, fpr=result["fp"] / negatives,
                  ap=float(np.diff(np.r_[0, tp]) @ (tp / (tp + fp)) / positives))
    return result


def paired_thresholds(y, scores, blocks):
    results = {}
    for arm, p in scores.items():
        result = {}
        for label, b in (("front", 0), ("rear", 1)):
            within = blocks == b
            actual, score = y[within], p[within]
            curve = score_curve(actual, score)
            _, tp, fp = curve
            chosen = {
                "fpr_cap_1pct": choose_threshold(actual, score, curve, 100 * fp <= (actual == 0).sum()),
                "precision_floor_45pct": choose_threshold(actual, score, curve, 100 * tp >= 45 * (tp + fp)),
            }
            result[label] = {key: summarize(actual, score, value["threshold_inclusive"])
                             for key, value in chosen.items()}
        back = blocks == 1
        result["rear_at_frozen_front_thresholds"] = {
            key: summarize(y[back], p[back], value["threshold_inclusive"])
            for key, value in result["front"].items()
        }
        results[arm] = result
    budget = min(r["rear"]["fpr_cap_1pct"]["fp"] for r in results.values())
    baseline = results[ARMS[0]]["front"]["fpr_cap_1pct"]
    correct, alarms = baseline["tp"], baseline["tp"] + baseline["fp"]
    front, back = blocks == 0, blocks == 1
    for arm, p in scores.items():
        curve = score_curve(y[back], p[back])
        cut = choose_threshold(y[back], p[back], curve, curve[2] <= budget)["threshold_inclusive"]
        results[arm]["rear_at_shared_fp_cap"] = summarize(y[back], p[back], cut)
        curve = score_curve(y[front], p[front])
        _, tp, fp = curve
        if correct:
            cut = choose_threshold(y[front], p[front], curve,
                                   alarms * tp >= correct * (tp + fp))["threshold_inclusive"]
        else:
            cut = None
        key = "ordinary_front_precision"
        results[arm]["front"][key] = summarize(y[front], p[front], cut)
        results[arm]["rear_at_frozen_front_thresholds"][key] = summarize(y[back], p[back], cut)
    return results


def onset_events(geometry, cohort, scores, thresholds, horizon):
    result = {}
    for lo, hi in ((1, 12), (13, 48), (1, 48), (1, 480)):
        if hi > horizon or (horizon == 480 and lo == 1 and hi == 48):
            continue
        keep = cohort & (geometry["block"] == 1) & (geometry["event"] >= lo) & (geometry["event"] <= hi)
        keys, first, inverse = np.unique(event_ids(geometry, keep), axis=0, return_index=True, return_inverse=True)
        stars = geometry["star"][keep][first]
        assert len(keys) and np.array_equal(stars[inverse], geometry["star"][keep])
        all_events = np.ones(len(keys), dtype=bool)
        by_budget = {}
        for rule in ("fpr_cap_1pct", "precision_floor_45pct", "ordinary_front_precision", "shared_rear_fp_cap"):
            hits, hit_rows = {}, {}
            for arm, p in scores.items():
                lookup = thresholds[arm]
                metric = (lookup["rear_at_shared_fp_cap"] if rule == "shared_rear_fp_cap"
                          else lookup["rear_at_frozen_front_thresholds"][rule])
                cut = metric["threshold_inclusive"]
                alarm = p[keep].astype(np.float64) >= cut if cut is not None else np.zeros(keep.sum(), bool)
                hits[arm] = np.bincount(inverse[alarm], minlength=len(keys)) > 0
                hit_rows[arm] = int(alarm.sum())
            ci = rate_interval(stars, hits[ARMS[0]], all_events, hits[ARMS[1]], all_events)
            by_budget[rule] = {"hits_by_event": {name: int(hit.sum()) for name, hit in hits.items()},
                               "hits_by_window": hit_rows, "relative_tau_minus_auxiliary_event_recall_ci95": ci}
        result[f"{lo}-{hi}"] = {"windows": int(keep.sum()), "events": len(keys), "rules": by_budget}
    return result


def verify(evidence, geometry_path):
    assert (evidence / "pair_exit.txt").read_text().strip() == "0"
    prep, preflight = (read(evidence / name) for name in ("protocol.json", "preflight.json"))
    assert prep["status"] == preflight["status"] == "PASS" and not preflight["test_opened"]
    seed = preflight.get("seed", 42)
    if seed != 42:
        frozen = read(evidence / "reference_weights.json")
        assert digest(evidence / "reference_weights.json") == preflight["coefficient_reference_sha256"]
        for name in ("alpha_auxiliary", "relative_tau_weight"):
            assert preflight[name] == frozen[name]
    for name, expected in prep["sidecar_sha256"].items():
        assert digest(evidence / name) == expected
    assert digest(evidence / "protocol.json") == preflight["prep_sha256"]
    assert digest(evidence / "train_schedule.npz") == preflight["training_schedule_sha256"]
    with np.load(evidence / "train_schedule.npz", allow_pickle=False) as planned:
        with np.load(evidence / "full.npz", allow_pickle=False) as full:
            ids = full["event_ids"][np.add.reduceat(full["links"][:, 5], full["indptr"][:-1]) > 0]
            np.testing.assert_array_equal(np.sort(planned["event_ids"]), ids)
        assert len(np.unique(planned["classification"])) == preflight["classification_windows"] == 76800
    with np.load(geometry_path, allow_pickle=False) as file:
        geometry = dict(file)
    proof = read(geometry_path.parent / "export.json")
    assert proof["status"] == "PASS" and proof["split"] == "val" and not proof["test_opened"]
    assert digest(geometry_path) == proof["window_time_sha256"]
    ids, predictions = {}, {}
    for arm in ARMS:
        state = read(evidence / arm / "run.json")
        path = evidence / arm / "predictions.npz"
        assert state["status"] == "COMPLETE" and not state["test_opened"]
        assert state["seed"] == seed
        assert state["updates"] == state["target_updates"] == preflight["updates"] == 1200
        assert state["train_schedule_sha256"] == preflight["training_schedule_sha256"]
        for key in ("initial_state_sha256", "alpha_auxiliary"):
            assert state[key] == preflight[key]
        assert state["lambda_tau"] == (0 if arm == "auxiliary" else preflight["relative_tau_weight"])
        assert digest(path) == state["scores_sha256"]
        with np.load(path, allow_pickle=False) as file:
            predictions[arm] = {h: file[f"p{h}"] for h in (48, 480)}
            for k in ("rows", "blocks", "y48", "y480", "eligible48", "eligible480"):
                np.testing.assert_array_equal(file[k], ids.setdefault(k, file[k]))
        assert all(np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)) for p in predictions[arm].values())
    np.testing.assert_array_equal(ids["rows"], geometry["rows"])
    np.testing.assert_array_equal(ids["blocks"], geometry["block"])
    assert len(ids["rows"]) == 261313
    result = {}
    for h in (48, 480):
        y, eligible = ids[f"y{h}"], ids[f"eligible{h}"].astype(bool)
        assert np.isin(y[eligible], (0, 1)).all()
        scores = {name: p[h] for name, p in predictions.items()}
        activity = paired_thresholds(y[eligible], {a: p[eligible] for a, p in scores.items()}, ids["blocks"][eligible])
        confirmed = (geometry["event"] >= 1) & (geometry["event"] <= h)
        quiet_negative = ((geometry["event"] > h) | (geometry["censor"] >= h)) & (y == 0)
        quiet = eligible & geometry["quiet_origin"]
        positive = quiet & confirmed & (y == 1)
        negative = quiet & quiet_negative
        counts = [int((negative & (ids["blocks"] == b)).sum()) for b in (0, 1)]
        onset_metrics = None
        if min(counts) > 0:
            new = positive | negative
            onset_metrics = paired_thresholds(y[new], {a: p[new] for a, p in scores.items()}, ids["blocks"][new])
        result[str(h)] = {
            "activity": activity, "confirmed_new": onset_metrics,
            "confirmed_quiet_negatives_by_block": counts,
            "new_event_threshold_source": "quiet_onset_cohort" if onset_metrics else "activity",
            "new_event_counts": onset_events(geometry, positive, scores, onset_metrics or activity, h),
        }
    return {"status": "PASS", "test_opened": False, "single_seed_development_pair": True, "seed": seed,
            "validation_rows": len(ids["rows"]), "results": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--geometry", type=Path, default=ROOT / "TY-A/results/lead-time-audit-v1/run-20261119-lead-audit-v1/window-time.npz")
    options = parser.parse_args()
    print(json.dumps(verify(options.evidence, options.geometry), indent=2, allow_nan=False))
