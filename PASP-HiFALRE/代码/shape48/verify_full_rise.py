"""Recalculate the full-data rise ablation with locked quiet-origin thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np

from verify_pair import (
    choose_threshold, digest, event_ids, rate_interval, read, score_curve, summarize,
)


ARMS = ("classification_only", "rise_auxiliary", "rise_physics")


def load_onset_geometry(annotations):
    guide = read(annotations / "mapping.json")
    assert guide["status"] == "PASS" and not guide["test_opened"]
    native = guide.get("split") == "validation"
    path = annotations / ("native_validation_onsets.npz" if native else "mapped_validation_onsets.npz")
    assert digest(path) == guide["sidecar_sha256"]
    with np.load(path, allow_pickle=False) as source:
        rows = dict(source)
    expected = guide["validation_rows"] if native else guide["matched_rows"]
    assert len(rows["formal_rows"]) == expected
    if native:
        np.testing.assert_array_equal(rows["formal_rows"], np.arange(expected))
    return rows


def operating_point(y, p, blocks, eligible, precision_floor=None):
    front, rear = eligible & (blocks == 0), eligible & (blocks == 1)
    yy, pp = y[front], p[front]
    curve = score_curve(yy, pp)
    _, tp, fp = curve
    allowed = 100 * fp <= int((yy == 0).sum())
    if precision_floor is not None:
        numerator, denominator = precision_floor
        allowed &= denominator * tp >= numerator * (tp + fp)
    cut = choose_threshold(yy, pp, curve, allowed)["threshold_inclusive"]
    return {"calibration": summarize(yy, pp, cut), "evaluation": summarize(y[rear], p[rear], cut)}


def event_hits(geometry, positions, blocks, scores, cuts, horizon, physical_arm="rise_physics"):
    windows = ((1, 12), (13, 48), (1, 48)) if horizon == 48 else ((1, 480),)
    summary = {}
    for lo, hi in windows:
        keep = (blocks[positions] == 1) & geometry["quiet_origin"]
        keep &= (lo <= geometry["event"]) & (geometry["event"] <= hi)
        keys, first, inverse = np.unique(event_ids(geometry, keep), axis=0, return_index=True, return_inverse=True)
        stars = geometry["star"][keep][first]
        assert len(keys) and np.array_equal(stars[inverse], geometry["star"][keep])
        flags, hits = {}, {}
        for arm, score in scores.items():
            cut = cuts[arm]
            mask = score[positions][keep] >= cut if cut is not None else np.zeros(int(keep.sum()), bool)
            hit = np.bincount(inverse[mask], minlength=len(keys)) > 0
            flags[arm], hits[arm] = hit, int(hit.sum())
        entry = {"event_count": len(keys), "windows": int(keep.sum()), "hits_by_event": hits}
        if physical_arm in flags and len(flags) > 1:
            all_events = np.ones(len(keys), bool)
            entry["physics_minus_control_recall_ci95_by_star"] = {
                arm: rate_interval(stars, flags[arm], all_events, flags[physical_arm], all_events)
                for arm in flags if arm != physical_arm
            }
        summary[f"{lo}-{hi}"] = entry
    return summary


def equal_false_alarms(y, scores):
    curves = {arm: score_curve(y, p) for arm, p in scores.items()}
    limit = int((y == 0).sum()) // 100
    common = np.arange(limit + 1)
    for curve in curves.values():
        common = np.intersect1d(common, np.r_[0, curve[2]])
    budget = int(common[-1])
    results = {}
    for arm, p in scores.items():
        curve = curves[arm]
        cut = choose_threshold(y, p, curve, curve[2] == budget)["threshold_inclusive"]
        results[arm] = summarize(y, p, cut)
        assert results[arm]["fp"] == budget
    return budget, results


def compare_scores(kids, geometry, labels, scores, physical_arm="rise_physics", exact_budget=False,
                   activity_precision_reference=None, report_quiet_fpr_at_calibration=False):
    positions = geometry["formal_rows"]
    assert len(positions) == len(np.unique(positions)) and len(positions) > 0
    assert 0 <= positions.min() <= positions.max() < len(kids)
    assert np.array_equal(kids[positions], geometry["star"])
    assert set(scores) == set(labels) and 48 in labels
    stars = np.random.default_rng(42).permutation(np.unique(kids))
    blocks = np.isin(kids, stars[len(stars)//2:]).astype(np.int8)
    activity, onset = {}, {}
    for h in sorted(labels):
        y, p = labels[h], scores[h]
        eligible = np.ones(len(y), bool)
        act = {arm: operating_point(y, score, blocks, eligible) for arm, score in p.items()}
        cut = {arm: point["calibration"]["threshold_inclusive"] for arm, point in act.items()}
        activity[str(h)] = {"full_validation_ap": {arm: summarize(y, score, None)["ap"] for arm, score in p.items()},
                            "frozen_activity_fpr_1pct": act,
                            "confirmed_onsets_at_activity_cut": event_hits(geometry, positions, blocks, p, cut, h, physical_arm)}
        if exact_budget:
            rear_rows = blocks == 1
            budget, exact = equal_false_alarms(y[rear_rows], {arm: score[rear_rows] for arm, score in p.items()})
            same = {arm: point["threshold_inclusive"] for arm, point in exact.items()}
            activity[str(h)].update(retrospective_exact_false_alarms=budget, retrospective_exact_activity=exact,
                                    retrospective_exact_onsets=event_hits(geometry, positions, blocks, p, same, h, physical_arm))
        if h == 480 and activity_precision_reference is not None:
            reference = act[activity_precision_reference]["calibration"]
            floor = (reference["tp"], reference["tp"] + reference["fp"])
            assert floor[0] > 0
            matched = {arm: operating_point(y, score, blocks, eligible, floor) for arm, score in p.items()}
            same = {arm: point["calibration"]["threshold_inclusive"] for arm, point in matched.items()}
            activity[str(h)].update(calibration_precision_reference=activity_precision_reference,
                                    calibration_precision_floor=floor[0] / floor[1],
                                    frozen_at_reference_precision=matched,
                                    confirmed_onsets_at_reference_precision=event_hits(
                                        geometry, positions, blocks, p, same, h, physical_arm))
        confirmed = geometry["quiet_origin"] & (geometry["event"] >= 1) & (geometry["event"] <= h)
        assert (y[positions][confirmed] == 1).all()
        active = geometry["active_origin"] & (y[positions] == 1)
        assert not (active & confirmed).any()
        rear = blocks[positions] == 1
        groups = {}
        for name, condition in (("quiet_then_confirmed_onset", confirmed), ("already_active_then_activity", active)):
            keep = positions[rear & condition]
            groups[name] = {
                "windows": len(keep),
                "window_hits_at_activity_cut": {
                    arm: int((score[keep] >= cut[arm]).sum()) if cut[arm] is not None else 0
                    for arm, score in p.items()
                },
                "median_score": {arm: float(np.median(score[keep])) if len(keep) else None
                                 for arm, score in p.items()},
            }
        activity[str(h)]["by_observed_origin_on_matched_rows"] = groups
    y = labels[48][positions]
    positive = geometry["quiet_origin"] & (geometry["event"] >= 1) & (geometry["event"] <= 48)
    negative = geometry["quiet_origin"] & (y == 0) & ((geometry["event"] > 48) | (geometry["censor"] >= 48))
    local = {arm: score[positions] for arm, score in scores[48].items()}
    eligible = positive | negative
    points = {arm: operating_point(y, p, blocks[positions], eligible, (45, 100)) for arm, p in local.items()}
    cuts = {arm: point["calibration"]["threshold_inclusive"] for arm, point in points.items()}
    rear = eligible & (blocks[positions] == 1)
    yy = y[rear]
    rear_points = {}
    for arm, score in local.items():
        pp = score[rear]
        curve = score_curve(yy, pp)
        target_budget = int((yy == 0).sum()) // 100
        cut = choose_threshold(yy, pp, curve, curve[2] <= target_budget)["threshold_inclusive"]
        rear_points[arm] = summarize(yy, pp, cut)
    rear_cuts = {arm: point["threshold_inclusive"] for arm, point in rear_points.items()}
    onset.update(frozen_quiet_onset_fpr_1pct_precision_45pct=points,
                 quiet_eligible_ap48={arm: summarize(y[eligible], p[eligible], None)["ap"] for arm, p in local.items()},
                 confirmed_onsets_at_quiet_cut=event_hits(geometry, positions, blocks, scores[48], cuts, 48, physical_arm),
                 retrospective_quiet_fpr_1pct=rear_points,
                 retrospective_onsets=event_hits(geometry, positions, blocks, scores[48], rear_cuts, 48, physical_arm))
    if report_quiet_fpr_at_calibration:
        at_cap = {arm: operating_point(y, p, blocks[positions], eligible) for arm, p in local.items()}
        fixed = {arm: point["calibration"]["threshold_inclusive"] for arm, point in at_cap.items()}
        onset.update(frozen_quiet_fpr_1pct=at_cap,
                     confirmed_onsets_at_frozen_quiet_fpr=event_hits(
                         geometry, positions, blocks, scores[48], fixed, 48, physical_arm))
    if exact_budget:
        budget, exact = equal_false_alarms(yy, {arm: p[rear] for arm, p in local.items()})
        cuts = {arm: point["threshold_inclusive"] for arm, point in exact.items()}
        onset.update(retrospective_exact_false_alarms=budget, retrospective_exact_quiet=exact,
                     retrospective_exact_onsets=event_hits(geometry, positions, blocks, scores[48], cuts, 48, physical_arm))
    return {"activity": activity, "quiet_origin_48": onset}


def verify(evidence, annotations):
    assert (evidence / "exit.txt").read_text().strip() == "0"
    start, schedule, cal = [read(evidence / f"{name}.json") for name in ("start", "schedule", "calibration")]
    assert start["source_epoch"] == 3 and schedule["rise_events"] == 1583 and schedule["plus_tail"] == 589
    assert cal["status"] == "PASS" and not any(d["test_opened"] for d in (start, schedule, cal))
    assert digest(evidence / "schedule.npz") == schedule["sha256"] == cal["schedule_sha256"]
    assert start["sha256"] == cal["checkpoint_sha256"]
    with np.load(evidence / "schedule.npz", allow_pickle=False) as rows:
        assert len(np.unique(rows["ids"])) == len(rows["ids"]) == 1583
        assert (rows["links"][:, 4] == 1).all() and rows["links"][:, 5].sum() == 589
        assert len(np.unique(rows["classification"])) == schedule["classification_windows"] == 76800
    geometry = load_onset_geometry(annotations)
    kids = np.load(evidence / "validation_kids.npy", allow_pickle=False)
    assert kids.shape == (210506,) and len(np.unique(kids)) == 342
    labels, scores = {}, {48: {}, 480: {}}
    for arm in ARMS:
        state = read(evidence / arm / "run.json")
        assert state["status"] == "COMPLETE" and state["updates"] == 1200 and not state["test_opened"]
        for key in ("seed", "initial_state_sha256", "checkpoint_sha256", "schedule_sha256", "data_contract_sha256"):
            assert state[key] == cal[key]
        assert state["calibration_sha256"] == digest(evidence / "calibration.json")
        assert state["alpha_auxiliary"] == (0. if arm == "classification_only" else cal["alpha_auxiliary"])
        assert state["lambda_rise"] == (cal["lambda_rise"] if arm == "rise_physics" else 0.)
        path = evidence / arm / "validation_1200.npz"
        assert digest(path) == state["scores_sha256"]
        with np.load(path, allow_pickle=False) as source:
            np.testing.assert_array_equal(source["rows"], np.arange(len(kids)))
            for h in (48, 480):
                y, p = source[f"y{h}"], source[f"p{h}"]
                np.testing.assert_array_equal(y, labels.setdefault(h, y))
                assert p.shape == y.shape == kids.shape and np.isin(y, [0, 1]).all()
                assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
                assert abs(summarize(y, p, None)["ap"] - state[f"AP{h}"]) < 1e-11
                scores[h][arm] = p
    source_path = evidence / f"source_validation_{start['step']}.npz"
    assert digest(source_path) == start["source_validation_sha256"]
    with np.load(source_path, allow_pickle=False) as source:
        np.testing.assert_array_equal(source["rows"], np.arange(len(kids)))
        for h in (48, 480):
            np.testing.assert_array_equal(source[f"y{h}"], labels[h])
            assert abs(summarize(labels[h], source[f"p{h}"], None)["ap"] - start[f"AP{h}"]) < 1e-11
    results = compare_scores(kids, geometry, labels, scores)
    return {"status": "PASS", "test_opened": False, "seed": cal["seed"], "source_epoch": start["source_epoch"],
            "validation_windows": len(kids), "starting_checkpoint_AP48": start["AP48"],
            "starting_checkpoint_AP480": start["AP480"], "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.evidence, args.annotations), indent=2, allow_nan=False))
