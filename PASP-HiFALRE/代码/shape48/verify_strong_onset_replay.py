"""Recount paired decay-ablation warnings for the training-defined bright-peak group."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from verify_full_rise import equal_false_alarms, load_onset_geometry, operating_point
from verify_pair import digest, read


SEEDS = (42, 43, 44)


def rank_groups(scores):
    order = np.argsort(-scores, kind="stable")
    ends = np.flatnonzero(np.r_[scores[order[:-1]] != scores[order[1:]], True])
    return order, ends


def contrast_archive(evidence):
    direct = evidence / "coverage-decay.UtFhNMx8/evidence"
    expanded = evidence / "past-tail-repeats.wwkseHE1"
    return {
        "future_tail_supervision": ({seed: direct / f"seed{seed}" for seed in SEEDS},
                                     ("classification_only", "curve_auxiliary", "fixed_decay", "individual_decay"),
                                     "initial_state_sha256", "schedule_sha256"),
        "earlier_tail_supervision": ({42: evidence / "past-tail-training.DE7IfW9d/evidence",
                                      **{seed: expanded / f"seed{seed}/evidence" for seed in SEEDS[1:]}},
                                      ("classification_only", "ordinary_tail", "fixed_tail", "individual_tail"),
                                      "model_initial_state_sha256", "classification_schedule_sha256"),
    }


def checked_scores(directory, arms, seed, indices, eligible, positive, contract, initial, schedule):
    scores = {}
    reference = None
    for arm in arms:
        folder = directory / arm
        r = read(folder / "run.json")
        assert r["status"] == "COMPLETE" and r["updates"] == 1200 and not r["test_opened"]
        assert r["symmetric_coverage"] and r["seed"] == seed and r["arm"] == arm
        assert r["data_contract_sha256"] == contract
        ids = tuple(r[key] for key in (initial, schedule, "checkpoint_sha256", "calibration_sha256"))
        if reference is None:
            reference = ids
        assert ids == reference
        path = folder / "validation_1200.npz"
        assert digest(path) == r["scores_sha256"]
        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["rows"], indices)
            np.testing.assert_array_equal(f["y48"][eligible], positive[eligible])
            p = f["p48"]
            assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            assert abs(average_precision_score(f["y48"], p) - r["AP48"]) < 1e-11
            scores[arm] = p
    return scores


def alarm_breakdown(score, cut, rows, groups):
    detected = (score[rows] >= cut) if cut is not None else np.zeros(int(rows.sum()), bool)
    return {a: int((detected & keep[rows]).sum()) for a, keep in groups.items()}


def rematched_bootstrap(scores, star, positive, groups, repeats=600):
    """Re-match false alarms for each replicated set of full-star records and each seed."""
    unique, inverse = np.unique(star, return_inverse=True)
    groups = {name: keep.astype(np.int64) for name, keep in groups.items()}
    matrices = np.column_stack(list(groups.values()))
    orders = []
    for ordinary, physical in scores:
        pair = []
        for p in (ordinary, physical):
            order, ends = rank_groups(p)
            pair.append((inverse[order], ~positive[order], matrices[order], ends))
        orders.append(pair)
    marginal = np.stack([np.bincount(inverse, weights=v, minlength=len(unique)) for v in groups.values()], axis=1)
    quiet_by_star = np.bincount(inverse, weights=~positive, minlength=len(unique))
    rng = np.random.default_rng(255792)
    draws = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=repeats)
    changes, minimum, maximum = [], np.inf, 0
    for draw in draws:
        cap = int(draw @ quiet_by_star) // 100
        difference = np.zeros(len(groups))
        for trials in orders:
            curves = []
            for stars, negative, target, ends in trials:
                w = draw[stars]
                fp = np.r_[0, np.cumsum(w * negative)[ends]]
                hits = np.vstack((np.zeros(len(groups), dtype=np.int64), (w[:, None] * target).cumsum(axis=0)[ends]))
                curves.append((fp, hits))
            common = np.intersect1d(curves[0][0], curves[1][0])
            count = int(common[common <= cap][-1])
            minimum, maximum = min(minimum, count), max(maximum, count)
            ordinary_hits, physical_hits = (hits[np.searchsorted(fp, count, side="right") - 1] for fp, hits in curves)
            difference += physical_hits - ordinary_hits
        counts = draw @ marginal
        assert (counts > 0).all()
        changes.append(difference / (len(orders) * counts))
    intervals = np.quantile(changes, [.025, .975], axis=0).T
    return {"draws": repeats, "false_alarm_count_range": [minimum, maximum],
            "individual_minus_ordinary_recall_ci95": dict(zip(groups, intervals.tolist()))}


def evaluate(evidence, prepared, annotation):
    report, lock = (read(prepared / f) for f in ("report.json", "strength-lock.json"))
    guide = read(annotation / "mapping.json")
    assert report["status"] == "PASS" and lock["status"] == "LOCKED_BEFORE_VAL"
    assert not any(x["test_opened"] for x in (guide, report, lock))
    assert digest(prepared / "strength-lock.json") == report["strength_lock_sha256"]
    assert digest(prepared / "protocol.json") == lock["protocol_sha256"]
    assert read(prepared / "protocol.json")["data_contract_sha256"] == guide["frozen_contract_sha256"]
    assert guide["sidecar_sha256"] == report["groups"]["val"]["geometry_sha256"]
    assert lock["training_geometry_sha256"] == report["groups"]["train"]["geometry_sha256"]
    cut = lock["peak_threshold_relative_flux"]
    geometry = load_onset_geometry(annotation)
    rows, star, lead = (geometry[f] for f in ("formal_rows", "star", "event"))
    eligible = geometry["quiet_origin"] & (geometry["observed_prefix"] >= 48)
    positive = eligible & (lead >= 1) & (lead <= 48)
    for split in ("train", "val"):
        path = prepared / f"{split}-strength.npz"
        assert digest(path) == report["groups"][split]["strength_sha256"]
    with np.load(prepared / "train-strength.npz", allow_pickle=False) as train:
        amplitude = train["amplitude"]
        assert cut == np.quantile(amplitude[np.isfinite(amplitude)], .75)
        assert not np.intersect1d(np.unique(train["star"]), np.unique(star)).size
    with np.load(prepared / "val-strength.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["row"], np.flatnonzero(positive))
        np.testing.assert_array_equal(f["source"], geometry["source"][positive])
        np.testing.assert_array_equal(f["onset"], geometry["start"][positive] + 511 + lead[positive])
        np.testing.assert_array_equal(f["star"], star[positive])
        assert len(np.unique(np.column_stack((f["source"], f["onset"])), axis=0)) == len(f["row"])
        valid, strong = np.zeros(len(rows), bool), np.zeros(len(rows), bool)
        valid[positive] = f["status"] == 0
        assert np.array_equal(f["status"] == 0, np.isfinite(f["amplitude"]))
        strong[positive] = (f["status"] == 0) & (f["amplitude"] >= cut)
    quiet = eligible & ~positive
    order = np.random.default_rng(42).permutation(np.unique(star))
    block = np.isin(star, order[len(order) // 2:]).astype(np.int8)
    held = block == 1
    rear = eligible & held
    strong_vs_quiet = held & (quiet | strong)
    groups = {"all_onsets": positive, "strong": strong, "other_measured": valid & ~strong,
              "unknown_peak": positive & ~valid}
    output = {"status": "PASS", "test_opened": False, "peak_threshold": cut,
              "stronger_peak_scope": "An additional subgroup of the original fully observed new-onset task. "
              "Cutoff fixed by the training 75th percentile; all onsets count as positives for alarms.",
              "validation_rows": len(rows), "quiet_on_evaluation_stars": int((quiet & held).sum()),
              "event_counts": {name: int((keep & rear).sum()) for name, keep in groups.items()},
              "strength_lock_sha256": digest(prepared / "strength-lock.json"), "studies": {}}
    for name, (versions, arms, initial, schedule) in contrast_archive(evidence).items():
        res, fit = {}, []
        for seed, folder in versions.items():
            scores = checked_scores(folder, arms, seed, rows, eligible, positive, guide["frozen_contract_sha256"], initial, schedule)
            budget, condition = equal_false_alarms(positive[rear], {name: p[rear] for name, p in scores.items()})
            res[str(seed)] = {"same_false_alarms": budget, "arms": {}}
            for a, p in scores.items():
                same = condition[a]["threshold_inclusive"]
                low = operating_point(positive, p, block, eligible)
                high = operating_point(positive, p, block, eligible, (45, 100))
                res[str(seed)]["arms"][a] = {"matched": alarm_breakdown(p, same, rear, groups),
                    "matched_strong_vs_quiet_ap": float(average_precision_score(strong[strong_vs_quiet], p[strong_vs_quiet])),
                    "matched_inclusive_threshold": same, "low_calibrated": low, "high_calibrated": high,
                    "low_hits": alarm_breakdown(p, low["calibration"]["threshold_inclusive"], rear, groups),
                    "high_hits": alarm_breakdown(p, high["calibration"]["threshold_inclusive"], rear, groups)}
            fit.append((scores[arms[1]][rear], scores[arms[-1]][rear]))
        output["studies"][name] = {"per_seed": res, "paired_uncertainty": rematched_bootstrap(
            fit, star[rear], positive[rear], {a: groups[a][rear] for a in ("all_onsets", "strong", "other_measured")})}
        print(f"Replayed {name} at matched and calibrated alarm cutoffs.", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "annotation", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evidence = Path(__file__).resolve().parents[2] / "\u8bc1\u636e"
    for path in (args.prepared, args.annotation, args.output):
        path.resolve().relative_to(evidence)
    value = evaluate(evidence, args.prepared, args.annotation)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
