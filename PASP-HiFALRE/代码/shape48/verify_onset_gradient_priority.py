"""Verify gradient traces and compare projected tail relations on validation stars."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from verify_full_rise import equal_false_alarms, load_onset_geometry, operating_point
from verify_integrated_tail_aux import ARMS, CADENCE_MINUTES, SEEDS, UPDATES, collect
from verify_pair import digest, event_ids, read
from verify_strong_onset_replay import rematched_bootstrap


VARIANTS = {
    "measured_only": (False, ARMS[1]),
    "empirical": (False, ARMS[2]),
    "exponential": (False, ARMS[3]),
    "empirical_protected": (True, ARMS[2]),
    "exponential_protected": (True, ARMS[3]),
}
CONTRASTS = (
    ("empirical_protected", "exponential_protected"),
    ("exponential", "exponential_protected"),
    ("empirical", "empirical_protected"),
    ("measured_only", "exponential_protected"),
)
TRACE_COLUMNS = ("onset_norm_squared", "link_norm_squared", "inner_product", "correction")


def gradient_summary(trace):
    first, extra, inner, correction = np.asarray(trace, dtype=np.float64).T
    assert np.isfinite(trace).all() and (first > 0.).all() and (extra > 0.).all()
    assert (np.abs(inner) <= np.sqrt(first * extra) * 1.00001).all()
    fraction = inner / first
    np.testing.assert_allclose(correction, np.maximum(0., -fraction), rtol=1e-6, atol=1e-12)
    return {
        "steps": int(len(trace)),
        "conflicting_steps": int((inner < 0.).sum()),
        "median_signed_fraction_of_onset_gradient": float(np.median(fraction)),
        "max_fraction_removed": float(correction.max()),
        "median_fraction_removed_in_conflicting_steps": float(np.median(correction[inner < 0.]))
        if np.any(inner < 0.) else 0.,
    }


def read_scores(run, original, geometry, schedule):
    labels, history, gradients, receipts = {}, {}, {}, {}
    for seed in SEEDS:
        new_cal = run / f"seed{seed}/calibration.json"
        old_cal = original / f"seed{seed}/calibration.json"
        assert digest(new_cal) == digest(old_cal)
        cal = read(old_cal)
        history[seed], gradients[seed], receipts[seed] = {}, {}, {}
        for name, (protected, arm) in VARIANTS.items():
            folder = run if protected else original
            result, shapes = collect(folder, arm, seed, schedule, cal, geometry["formal_rows"], labels)
            history[seed][name] = {"48": result[48], "480": result[480], "shapes": shapes}
            produced = folder / f"seed{seed}" / arm
            record = read(produced / "run.json")
            receipts[seed][name] = record["scores_sha256"]
            if protected:
                archive = produced / "gradient_trace.npz"
                assert record["gradient_policy"] == "protect_48_from_tail_link"
                assert digest(archive) == record["gradient_trace_sha256"]
                assert digest(run / "code/train_integrated_tail_aux.py") == record["trainer_sha256"]
                assert digest(run / "code/preserve_onset_gradient.py") == record["projection_sha256"]
                with np.load(archive, allow_pickle=False) as tables:
                    assert tuple(tables["columns"]) == TRACE_COLUMNS
                    trace = tables["trace"]
                assert trace.shape == (UPDATES, len(TRACE_COLUMNS))
                gradients[seed][name] = gradient_summary(trace)
                if seed == SEEDS[0]:
                    check = read(run / f"seed{seed}/projection-check-{arm}.json")
                    assert check["status"] == "PASS" and check["test_opened"] is False and check["arm"] == arm
                    assert tuple(check["columns"]) == TRACE_COLUMNS and len(check["traces"]) == 4
                    assert check["initial_model_sha256"] == cal["initial_model_sha256"]
                    gradients[seed][name]["preflight"] = gradient_summary(check["traces"])

    replay = read(run / "unprojected-replay/replay.json")
    assert replay["status"] == "PASS" and not replay["test_opened"]
    repeated, _ = collect(run / "unprojected-replay", ARMS[3], SEEDS[0], schedule,
                          read(original / "seed42/calibration.json"), geometry["formal_rows"], labels)
    for head in (48, 480):
        expected = history[SEEDS[0]]["exponential"][str(head)]
        difference = float(np.max(np.abs(expected - repeated[head])))
        assert difference == replay["max_abs_probability_difference"][f"p{head}"] and difference <= 2e-4
    return labels, history, gradients, receipts, replay


def short_alerts(y, eligible, blocks, stars, lead, strong, scores, intervals):
    evaluate = eligible & (blocks == 1)
    points = {name: score[evaluate] for name, score in scores.items()}
    budget, matched = equal_false_alarms(y[evaluate], points)
    base = operating_point(y, scores["measured_only"], blocks, eligible)["calibration"]
    rules = {"one_percent": None, "precision_45_percent": (45, 100)}
    if base["tp"] > 0:
        rules["ordinary_calibration_precision"] = (base["tp"], base["tp"] + base["fp"])
    fits = {}
    for name, probability in scores.items():
        point = matched[name]
        assert point["fp"] == budget
        cut = point["threshold_inclusive"]
        alerts = evaluate & (probability >= cut) if cut is not None else np.zeros(len(y), dtype=bool)
        assert int((alerts & y).sum()) == point["tp"]
        assert int((alerts & ~y).sum()) == budget
        predeclared = {rule: operating_point(y, probability, blocks, eligible, floor) for rule, floor in rules.items()}
        for estimates in predeclared.values():
            selected = estimates["calibration"]["threshold_inclusive"]
            classified = probability >= selected if selected is not None else np.zeros(len(y), dtype=bool)
            for group, mask in (("calibration", eligible & (blocks == 0)), ("evaluation", evaluate)):
                assert int((mask & classified & y).sum()) == estimates[group]["tp"]
                assert int((mask & classified & ~y).sum()) == estimates[group]["fp"]
        fits[name] = {
            "same_false_alarms": point,
            "same_budget_strong_hits": int((alerts & strong).sum()),
            "same_budget_lead_hits": {
                "1-12": int((alerts & y & (lead <= 12)).sum()),
                "13-48": int((alerts & y & (lead > 12)).sum()),
            },
            "threshold_set_on_other_stars": predeclared,
        }
    result = {"stars": int(len(np.unique(stars[evaluate]))), "confirmed_onsets": int(y[evaluate].sum()),
              "known_quiet": int((~y[evaluate]).sum()), "same_actual_false_alarms": budget, "arms": fits}
    if intervals:
        positives, kid = y[evaluate], stars[evaluate]
        subsets = {"all_onsets": positives, "strong_onsets": strong[evaluate]}
        result["matched_recall_intervals"] = {
            f"{new}_minus_{old}": rematched_bootstrap([(points[old], points[new])], kid, positives, subsets)
            for old, new in CONTRASTS
        }
    return result


def long_alerts(geometry, labels, blocks, scores):
    evaluate = blocks == 1
    quiet = evaluate & (labels == 0)
    onset = evaluate & geometry["quiet_origin"] & (geometry["event"] > 0) & (geometry["event"] <= 480)
    assert labels[onset].all()
    ids, inverse = np.unique(event_ids(geometry, onset), axis=0, return_inverse=True)
    units = {}
    for name, value in scores.items():
        maximum = np.full(len(ids), -np.inf)
        np.maximum.at(maximum, inverse, value[onset])
        assert np.isfinite(maximum).all()
        units[name] = np.r_[maximum, value[quiet]]
    y = np.arange(len(ids) + int(quiet.sum())) < len(ids)
    budget, points = equal_false_alarms(y, units)
    return {"confirmed_onsets": len(ids), "same_actual_false_activity_alarms": budget, "arms": points}


def verify(run, original, annotations, strength):
    protocol, schedule = (read(run / name) for name in ("protocol.json", "schedule.json"))
    assert protocol["status"] == "LOCKED_BEFORE_FIT" and schedule["status"] == "PASS"
    assert not protocol["test_opened"] and not schedule["test_opened"]
    assert protocol["projected_arms"] == list(ARMS[2:]) and protocol["training_seeds"] == list(SEEDS)
    assert digest(run / "schedule.npz") == protocol["schedule_sha256"] == schedule["schedule_sha256"]
    assert digest(run / "prior.json") == protocol["prior_sha256"] == schedule["prior_sha256"]
    assert digest(run / "sources.sha256") == protocol["source_manifest_sha256"]
    for line in (run / "sources.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        member = (run / name).resolve(strict=True)
        member.relative_to(run.resolve())
        assert digest(member) == expected
    assert (run / "exit.txt").read_text(encoding="utf-8").strip() == "0"
    guide, basis = read(annotations / "mapping.json"), read(strength / "report.json")
    assert guide["status"] == basis["status"] == "PASS" and not guide["test_opened"] and not basis["test_opened"]
    assert guide["frozen_contract_sha256"] == schedule["data_contract_sha256"] == protocol["data_contract_sha256"]
    assert digest(annotations / "native_validation_onsets.npz") == guide["sidecar_sha256"]
    assert digest(strength / "strength-lock.json") == basis["strength_lock_sha256"]
    geometry = load_onset_geometry(annotations)
    labels, history, gradients, receipts, replay = read_scores(run, original, geometry, schedule)
    rows, kid, lead = (geometry[k] for k in ("formal_rows", "star", "event"))
    np.testing.assert_array_equal(rows, np.arange(210506))
    order = np.random.default_rng(42).permutation(np.unique(kid))
    assert len(order) == 342
    blocks = np.isin(kid, order[171:]).astype(np.int8)
    eligible = geometry["quiet_origin"] & (geometry["observed_prefix"] >= 48)
    y = eligible & (lead > 0) & (lead <= 48)
    np.testing.assert_array_equal(y[eligible], labels[48][eligible])
    assert y.sum() == 7062

    actual = strength / "val-strength.npz"
    assert digest(actual) == basis["groups"]["val"]["strength_sha256"]
    with np.load(actual, allow_pickle=False) as measurements:
        index, amp, area, noise = (measurements[k] for k in (
            "row", "amplitude", "tail_equivalent_duration_minutes", "relative_background_scale"))
        length = measurements["end_exclusive"] - measurements["peak"] - 1
    np.testing.assert_array_equal(index, np.flatnonzero(y))
    strong = np.zeros(len(y), dtype=bool)
    strong[index] = amp >= read(strength / "strength-lock.json")["peak_threshold_relative_flux"]
    prior = read(run / "prior.json")
    evaluated = np.isfinite(amp)
    tails = evaluated & (length > 0) & (amp >= prior["minimum_observed_peak_to_noise"] * noise)
    observed_tail = np.maximum(0., area[tails]) / (length[tails] * CADENCE_MINUTES)
    mean = {name: {field: np.mean([record[name][field] for record in history.values()], axis=0, dtype=np.float64)
                   for field in ("48", "480", "shapes")} for name in VARIANTS}
    fits = {"three_seed_mean": mean, **{str(seed): value for seed, value in history.items()}}
    result = {}
    for trial, arms in fits.items():
        horizon = {h: {name: values[str(h)] for name, values in arms.items()} for h in (48, 480)}
        outcome = {"activity_AP": {str(h): {name: average_precision_score(labels[h], p) for name, p in scores.items()}
                                   for h, scores in horizon.items()}}
        for name, fold in (("original", blocks), ("swapped", 1 - blocks)):
            measure = fold[index] == 1
            tail_on_side = measure[tails]
            peak_eval = measure & evaluated
            shape = {}
            for arm, value in arms.items():
                p = np.expm1(value["shapes"][index]) * prior["amplitude_reference"]
                shape[arm] = {
                    "peak_mae_relative_flux": float(np.abs(p[peak_eval, 0] - amp[peak_eval]).mean()),
                    "tail_mae_per_cadence_relative_flux": float(np.abs(p[tails, 1][tail_on_side] -
                                                                     observed_tail[tail_on_side]).mean()),
                }
            outcome[name] = {
                "short": short_alerts(y, eligible, fold, kid, lead, strong, horizon[48], trial == "three_seed_mean"),
                "long": long_alerts(geometry, labels[480], fold, horizon[480]),
                "flux_errors": {"measured_peaks": int(peak_eval.sum()), "measured_tails": int(tail_on_side.sum()),
                                "arms": shape},
            }
        result[trial] = outcome
    return {"status": "VALIDATION_ONLY", "test_opened": False, "scored_validation_windows": len(rows),
            "score_sha256": {str(seed): hashes for seed, hashes in receipts.items()},
            "projection_trace_summaries": {str(seed): trace for seed, trace in gradients.items()},
            "unprojected_replay": replay,
            "protocol_sha256": digest(run / "protocol.json"), "validation_geometry_sha256": guide["sidecar_sha256"],
            "results": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "original", "annotations", "strength", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evidence = Path(__file__).resolve().parents[2] / "证据"
    for path in vars(args).values():
        path.resolve().relative_to(evidence)
    with threadpool_limits(limits=1):
        report = verify(args.run, args.original, args.annotations, args.strength)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
