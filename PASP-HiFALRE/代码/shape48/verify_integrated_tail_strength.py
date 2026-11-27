"""Verify a fixed fivefold change of the empirical and exponential tail-link weights."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from verify_full_rise import load_onset_geometry
from verify_integrated_tail_aux import ARMS, CADENCE_MINUTES, SEEDS, UPDATES, collect
from verify_onset_gradient_priority import long_alerts, short_alerts
from verify_pair import digest, event_ids, rate_interval, read
from verify_strong_onset_replay import rematched_bootstrap


VARIANTS = {
    "measured_only": (1., ARMS[1]),
    "empirical_original": (1., ARMS[2]),
    "exponential_original": (1., ARMS[3]),
    "empirical_fivefold": (5., ARMS[2]),
    "exponential_fivefold": (5., ARMS[3]),
}
CONTRASTS = (
    ("empirical_fivefold", "exponential_fivefold"),
    ("measured_only", "exponential_fivefold"),
    ("exponential_original", "exponential_fivefold"),
    ("empirical_original", "empirical_fivefold"),
)


def validate_training(run, original):
    protocol = read(run / "protocol.json")
    assert protocol["status"] == "STRENGTH_CONTRAST_LOCKED_BEFORE_FIT"
    assert not protocol["test_opened"]
    assert (protocol["seeds"], protocol["updates"], protocol["multiplier"]) == (list(SEEDS), UPDATES, 5.)
    assert protocol["arms"] == list(ARMS[2:])
    source_list = run / "sources.sha256"
    assert digest(source_list) == protocol["source_manifest_sha256"]
    for line in source_list.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (run / name).resolve(strict=True)
        path.relative_to(run.resolve(strict=True))
        assert digest(path) == expected
    assert digest(run / "code/train_integrated_tail_aux.py") == protocol["trainer_sha256"]
    schedule = read(run / "schedule.json")
    assert schedule == read(original / "schedule.json") and schedule["status"] == "PASS" and not schedule["test_opened"]
    assert schedule["stop_after_each_arm_updates"] == UPDATES and schedule["trials"] == list(SEEDS)
    assert schedule["starting_weights_sha256"] == protocol["starting_weights_sha256"]
    assert schedule["data_contract_sha256"] == protocol["train_and_validation_contract_sha256"]
    for name in ("schedule.npz", "prior.json"):
        key = f"{name.split('.')[0]}_sha256"
        assert digest(run / name) == protocol[key] == schedule[key] == digest(original / name)
    return protocol, schedule


def gradient_measurement(folder, record, protocol):
    assert record["link_weight_multiplier"] == 5. and "gradient_policy" not in record
    assert record["trainer_sha256"] == protocol["trainer_sha256"]
    path = folder / "link_strength.npz"
    assert digest(path) == record["link_strength_sha256"]
    with np.load(path, allow_pickle=False) as trace:
        assert tuple(trace["columns"]) == ("update", "joint_classification_norm", "onset_48_norm", "weighted_link_norm")
        steps, joint, onset, link = trace["trace"].T
    np.testing.assert_array_equal(steps, np.r_[1, np.arange(100, UPDATES + 1, 100)])
    assert np.isfinite([joint, onset, link]).all() and np.min([joint, onset, link]) > 0
    return {
        "measured_steps": len(steps), "initial_gradient_fraction_of_joint": float(link[0] / joint[0]),
        "p10_median_p90_fraction_of_joint": np.quantile(link / joint, [.1, .5, .9]).tolist(),
        "p10_median_p90_fraction_of_onset": np.quantile(link / onset, [.1, .5, .9]).tolist(),
    }


def check_archives(run, original, geometry, schedule, protocol):
    labels, scores, receipts, gradients = {}, {}, {}, {}
    for seed in SEEDS:
        path = Path(f"seed{seed}/calibration.json")
        assert digest(run / path) == protocol["calibration_sha256"][str(seed)] == digest(original / path)
        assert (run / path.parent / "exit.txt").read_text().strip() == "0"
        cal = read(run / path)
        scores[seed], receipts[seed], gradients[seed] = {}, {}, {}
        for name, (multiplier, arm) in VARIANTS.items():
            source = original if multiplier == 1. else run
            probabilities, strengths = collect(source, arm, seed, schedule, cal, geometry["formal_rows"], labels,
                                                link_weight_multiplier=multiplier)
            scores[seed][name] = {48: probabilities[48], 480: probabilities[480], "predicted_shape": strengths}
            folder = source / path.parent / arm
            record = read(folder / "run.json")
            receipts[seed][name] = {key: record[key] for key in ("scores_sha256", "strength_predictions_sha256",
                                                               "weight_sha256", "coefficients")}
            if multiplier != 1.:
                gradients[seed][name] = gradient_measurement(folder, record, protocol)
    return labels, scores, receipts, gradients


def interval_comparison(stats, rank, y, star, strong):
    output = {}
    for before, after in CONTRASTS:
        name = f"{after}_minus_{before}"
        a, b = stats["arms"][before], stats["arms"][after]
        same = rematched_bootstrap([(rank[before], rank[after])], star, y, {"all_onsets": y, "strong_onsets": strong})
        fixed = {}
        positive = np.ones(int(y.sum()), dtype=bool)
        for policy, entry in a["threshold_set_on_other_stars"].items():
            cuts = [p["evaluation"]["threshold_inclusive"] for p in (entry, b["threshold_set_on_other_stars"][policy])]
            hits = [rank[arm][y] >= cut if cut is not None else np.zeros_like(positive)
                    for arm, cut in zip((before, after), cuts, strict=True)]
            fixed[policy] = rate_interval(star[y], hits[0], positive, hits[1], positive)
        output[name] = {"rematched": same, "fixed_threshold_recall_ci95_by_star": fixed}
    return output


def verify(run, original, annotations, strength):
    protocol, schedule = validate_training(run, original)
    geometry = load_onset_geometry(annotations)
    guide, shape_report = read(annotations / "mapping.json"), read(strength / "report.json")
    assert guide["frozen_contract_sha256"] == schedule["data_contract_sha256"]
    assert shape_report["status"] == "PASS" and not shape_report["test_opened"]
    assert digest(strength / "strength-lock.json") == shape_report["strength_lock_sha256"]
    assert digest(strength / "val-strength.npz") == shape_report["groups"]["val"]["strength_sha256"]
    y_activity, scores, hashes, gradients = check_archives(run, original, geometry, schedule, protocol)
    rows, star, lead = (geometry[k] for k in ("formal_rows", "star", "event"))
    np.testing.assert_array_equal(rows, np.arange(210506))
    eligible = geometry["quiet_origin"] & (geometry["observed_prefix"] >= 48)
    new = eligible & (lead > 0) & (lead <= 48)
    assert int(new.sum()) == 7062 and len(np.unique(event_ids(geometry, new), axis=0)) == 7062
    np.testing.assert_array_equal(y_activity[48][eligible], new[eligible])
    order = np.random.default_rng(42).permutation(np.unique(star))
    assert len(order) == 342
    block = np.isin(star, order[171:]).astype(np.int8)
    with np.load(strength / "val-strength.npz", allow_pickle=False) as measurements:
        idx, amp, area, noise = (measurements[k] for k in ("row", "amplitude", "tail_equivalent_duration_minutes",
                                                           "relative_background_scale"))
        tail_length = measurements["end_exclusive"] - measurements["peak"] - 1
    np.testing.assert_array_equal(idx, np.flatnonzero(new))
    strong = np.zeros(len(rows), dtype=bool)
    strong[idx] = amp >= read(strength / "strength-lock.json")["peak_threshold_relative_flux"]
    prior = read(run / "prior.json")
    measured = np.isfinite(amp)
    tail = measured & (tail_length > 0) & (amp >= prior["minimum_observed_peak_to_noise"] * noise)
    observed_tail = np.maximum(0., area[tail]) / (CADENCE_MINUTES * tail_length[tail])
    mean = {arm: {field: np.mean([values[arm][field] for values in scores.values()], axis=0, dtype=np.float64)
                  for field in (48, 480, "predicted_shape")} for arm in VARIANTS}
    results = {}
    for trial, methods in {"three_seed_mean": mean, **scores}.items():
        is_mean = trial == "three_seed_mean"
        result = {"activity_ap": {h: {a: float(average_precision_score(y_activity[h], p[h])) for a, p in methods.items()}
                                  for h in (48, 480)}}
        for name, blocks in (("original", block), ("swapped", 1 - block)):
            ranked = {a: p[48] for a, p in methods.items()}
            short = short_alerts(new, eligible, blocks, star, lead, strong, ranked, intervals=False)
            if is_mean:
                take = eligible & (blocks == 1)
                short["paired_changes"] = interval_comparison(short, {a: p[take] for a, p in ranked.items()},
                                                               new[take], star[take], strong[take])
            peak_keep = measured & (blocks[idx] == 1)
            tail_keep = blocks[idx][tail] == 1
            errors = {}
            for arm, value in methods.items():
                predicted = np.expm1(value["predicted_shape"][idx]) * prior["amplitude_reference"]
                errors[arm] = {
                    "peak_mae_fraction_of_quiescent_flux": float(abs(predicted[peak_keep, 0] - amp[peak_keep]).mean()),
                    "tail_mae_per_cadence_fraction_of_quiescent_flux":
                        float(abs(predicted[tail, 1][tail_keep] - observed_tail[tail_keep]).mean()),
                }
            result[name] = {
                "short": short,
                "long": long_alerts(geometry, y_activity[480], blocks, {a: p[480] for a, p in methods.items()}),
                "shape": {"peak_count": int(peak_keep.sum()), "tail_count": int(tail_keep.sum()), "arms": errors},
            }
        results[trial] = result
    return {
        "status": "PASS", "test_opened": False, "scored_validation_windows": len(rows),
        "protocol_sha256": digest(run / "protocol.json"), "verification_code_sha256": digest(Path(__file__)),
        "score_checkpoint_shape_hashes": hashes, "weighted_gradient_trace": gradients, "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "original", "annotations", "strength", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    evidence = Path(__file__).resolve().parents[2] / "证据"
    for path in vars(args).values():
        path.resolve().relative_to(evidence)
    with threadpool_limits(limits=1):
        report = verify(args.run, args.original, args.annotations, args.strength)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print("Verified six complete runs and paired scores for original and swapped validation stars.", flush=True)
