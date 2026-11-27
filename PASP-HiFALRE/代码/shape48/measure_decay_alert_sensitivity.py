"""Measure how precisely the archived paired decay scores resolve extra warnings."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from check_integrated_tail_ensemble import CONTROLS, PHYSICAL, checked_averages
from fit_soft_flare_history import EVIDENCE
from prepare import sha, write_json
from verify_full_rise import equal_false_alarms, load_onset_geometry
from verify_kepler_precursors import rank_groups
from verify_pair import event_ids, read


DRAW_COUNT = 1200
GAINS = (.0025, .005, .01)
RUN = EVIDENCE / "integrated-tail-recovery.2zEFqpsf-final"
GEOMETRY = EVIDENCE / "native-onset.TSHSeBnJ/evidence/result"
STRENGTH = EVIDENCE / "onset-strength.QL8NfsHQ/evidence"


def case_rows(geometry, labels, horizon, held, scores, strong):
    lead = geometry["event"]
    begin_quiet = held & geometry["quiet_origin"]
    positive = begin_quiet & (lead > 0) & (lead <= horizon)
    if horizon == 48:
        complete = begin_quiet & (geometry["observed_prefix"] >= horizon)
        positive &= complete
        negative = complete & ~positive
    else:
        negative = held & ~labels.astype(bool)
    assert labels[positive].all() and not labels[negative].any()

    keys, first, inverse = np.unique(event_ids(geometry, positive), axis=0, return_index=True, return_inverse=True)
    event_stars = geometry["star"][positive][first]
    np.testing.assert_array_equal(geometry["star"][positive], event_stars[inverse])
    target = {"new_onsets": np.arange(len(keys) + int(negative.sum())) < len(keys)}
    if horizon == 48:
        assert len(keys) == int(positive.sum())
        target["strong_new_onsets"] = np.r_[strong[positive][first], np.zeros(negative.sum(), bool)]
    p = {}
    for arm, score in scores.items():
        highest = np.full(len(keys), -np.inf)
        np.maximum.at(highest, inverse, score[positive])
        assert np.isfinite(highest).all()
        p[arm] = np.r_[highest, score[negative]]
    members = np.unique(geometry["star"][held])
    codes = np.searchsorted(members, np.r_[event_stars, geometry["star"][negative]])
    negative = ~target["new_onsets"]
    return members, codes, negative, target, p


def rank_arrays(columns, codes, negative):
    arrays = {}
    for arm, p in columns.items():
        order, last = rank_groups(p)
        arrays[arm] = order, last, codes[order], negative[order]
    return arrays


def paired_counts(draw, control, rank, quiet_counts):
    choices = []
    for arm in (control, PHYSICAL):
        order, last, codes, negative = rank[arm]
        weights = draw[codes]
        fp = np.r_[0, np.cumsum(weights * negative)[last]]
        choices.append((order, last, fp))
    cap = int(draw @ quiet_counts) // 100
    common = np.intersect1d(choices[0][2], choices[1][2])
    actual = int(common[common <= cap][-1])
    cutoffs = []
    for order, last, fp in choices:
        count = np.searchsorted(fp, actual, side="right") - 1
        flag = np.zeros(len(order), dtype=bool)
        if count:
            flag[order[:last[count - 1] + 1]] = True
        cutoffs.append(flag)
    agree = cutoffs[0] & cutoffs[1]
    gain = cutoffs[1] & ~cutoffs[0]
    loss = cutoffs[0] & ~cutoffs[1]
    return actual, cutoffs, (agree, gain, loss)


def replay(members, codes, negative, targets, p, draws, baseline):
    matrix = np.column_stack(list(targets.values()))
    ranks = rank_arrays(p, codes, negative)
    nstar = len(members)
    quiet_counts = np.bincount(codes[negative], minlength=nstar)
    report, samples = {}, {}
    for control in CONTROLS:
        actual, flags, labels = paired_counts(np.ones(nstar, dtype=np.int64), control, ranks, quiet_counts)
        counts = np.stack([(matrix & flag[:, None]).sum(axis=0) for flag in labels], axis=0)
        population = matrix.sum(axis=0)
        archived = baseline["pairs"]["same_false_alarms"][control]["onsets"]
        assert actual == baseline["same_false_alarms"]
        assert tuple(counts[:, 0]) == (archived["shared"], archived["physical_only"]["count"], archived["control_only"]["count"])
        assert int(population[0]) == baseline["onsets"]
        assert all((f & negative).sum() == actual for f in flags)

        fixed_change = np.stack([np.bincount(codes, weights=g * (labels[1].astype(int) - labels[2]), minlength=nstar)
                                 for g in matrix.T], axis=1)
        report[control] = {"same_false_alarms": actual, "cases": {name: {"onsets": int(population[i]),
                                "both_hit": int(counts[0, i]), "physics_only": int(counts[1, i]),
                                "ordinary_only": int(counts[2, i]),
                                "stars_with_a_changed_hit": int(np.unique(codes[matrix[:, i] & (labels[1] | labels[2])]).size)}
                            for i, name in enumerate(targets)}}
        totals = np.column_stack([np.bincount(codes[g], minlength=nstar) for g in matrix.T])
        samples[control] = {"counts": draws @ totals, "fixed_net": draws @ fixed_change}
        rematched, budgets = [], []
        for index, draw in enumerate(draws):
            budget, alarms, changes = paired_counts(draw, control, ranks, quiet_counts)
            weights = draw[codes]
            delta = weights @ (matrix & changes[1][:, None]) - weights @ (matrix & changes[2][:, None])
            if index < 8:
                # Check weighted threshold search against actual repeated rows using the existing replay.
                rows = np.repeat(np.arange(len(codes)), weights)
                other_budget, points = equal_false_alarms(~negative[rows], {arm: p[arm][rows] for arm in (control, PHYSICAL)})
                assert budget == other_budget
                for arm, alarm in zip((control, PHYSICAL), alarms):
                    cut = points[arm]["threshold_inclusive"]
                    flag = p[arm][rows] >= cut if cut is not None else np.zeros(len(rows), bool)
                    assert int(negative[rows][flag].sum()) == budget
                    np.testing.assert_array_equal(matrix[rows][flag].sum(axis=0), weights @ (matrix & alarm[:, None]))
            rematched.append(delta)
            budgets.append(budget)
        samples[control].update(rematched_net=np.asarray(rematched), budgets=np.asarray(budgets))
    return report, samples


def combine(observed, samples, names, star_count):
    combined, arrays = {}, {}
    for control in CONTROLS:
        results = {}
        for index, name in enumerate(names):
            sides = [fold[control]["cases"][name] for fold in observed]
            n = sum(p["onsets"] for p in sides)
            gain, loss = (sum(p[k] for p in sides) for k in ("physics_only", "ordinary_only"))
            total = sum(s[control]["counts"][:, index] for s in samples)
            assert np.all(total > 0)
            fixed = sum(s[control]["fixed_net"][:, index] for s in samples) / total
            effects = sum(s[control]["rematched_net"][:, index] for s in samples) / total
            noise = effects - np.mean(effects)
            upper = float(np.quantile(noise, .975))
            sensitivity = upper - float(np.quantile(noise, .20))
            results[name] = {"onsets": n, "stars_available_for_resampling": star_count,
                             "both_hit": sum(p["both_hit"] for p in sides), "physics_only": gain, "ordinary_only": loss,
                             "observed_recall_delta": (gain - loss) / n,
                             "ci95_fixed_matched_cuts": np.quantile(fixed, [.025, .975]).tolist(),
                             "ci95_rematching_false_alarms_each_draw": np.quantile(effects, [.025, .975]).tolist(),
                             "detectable_gain_at_80pct_under_additive_shift": sensitivity,
                             "gain_scenarios": [{"assumed_true_recall_gain": x,
                                                 "estimated_detection_chance_at_current_sample": float(np.mean(noise + x > upper)),
                                                 "equivalent_stars_same_mix_under_inverse_root_scaling": int(np.ceil(star_count * (sensitivity / x) ** 2)),
                                                 "equivalent_onsets_under_same_scaling": int(np.ceil(n * (sensitivity / x) ** 2))}
                                                for x in GAINS]}
            arrays[f"{control}__{name}__fixed"] = fixed
            arrays[f"{control}__{name}__rematched"] = effects
        combined[control] = results
    return combined, arrays


def run(output):
    g = load_onset_geometry(GEOMETRY)
    y, scores, hashes = checked_averages(RUN, GEOMETRY, g["formal_rows"])
    archive = RUN / "physical-alert-changes.json"
    baseline = read(archive)
    assert baseline["status"] == "PHYSICAL_ALERT_CHANGES_RECOUNTED" and not baseline["test_opened"]
    assert sha(RUN / "three-seed-ensemble.json") == baseline["source_report_sha256"]
    assert hashes == read(RUN / "three-seed-ensemble.json")["score_sha256"]
    shape = read(STRENGTH / "report.json")
    strength_lock, strength_file = (STRENGTH / name for name in ("strength-lock.json", "val-strength.npz"))
    assert not shape["test_opened"] and sha(strength_file) == shape["groups"]["val"]["strength_sha256"]
    assert sha(strength_lock) == shape["strength_lock_sha256"]
    strong = np.zeros_like(g["quiet_origin"])
    with np.load(strength_file, allow_pickle=False) as strength:
        valid = g["quiet_origin"] & (g["observed_prefix"] >= 48) & (g["event"] > 0) & (g["event"] <= 48)
        np.testing.assert_array_equal(strength["row"], np.flatnonzero(valid))
        strong[strength["row"]] = strength["amplitude"] >= read(strength_lock)["peak_threshold_relative_flux"]

    protocol = output / "protocol.json"
    write_json(protocol, {"status": "VALIDATION_ALERT_SENSITIVITY_PROTOCOL", "test_opened": False,
                          "script_sha256": sha(Path(__file__)), "archived_overlap_sha256": sha(archive),
                          "scores_sha256": hashes, "strong_labels_sha256": sha(strength_file),
                          "targets": {"48": "Covered quiet-origin new onsets and covered quiet negatives; repeat for strong onsets.",
                                      "480": "Deduplicate confirmed quiet-origin onsets; count false alarms by the activity label."},
                          "bootstrap": "Resample entire stars separately in the two existing validation halves. "
                                       "Keep model scores fixed, rerank at the largest common false-alarm count at or below 1% in each "
                                       "resampled half, then pool hits and events across the two halves. Recheck the first eight weighted "
                                       "draws in each pair and half by expanding them to actual repeated records.",
                          "draws": DRAW_COUNT, "gains_to_plan_for": GAINS,
                          "design_model": "Center the empirical matched-difference draws. A hypothetical positive effect translates "
                                          "them by a fixed gain. Use the 97.5th percentile under zero as the positive rejection threshold. "
                                          "An 80% detection estimate is that percentile minus the 20th percentile. Sample-size scaling "
                                          "assumes independent new stars with similar events per star and variance decreasing as 1/n. "
                                          "This checks precision of the present comparison, without modelling new training or a different survey."})
    stars = np.random.default_rng(42).permutation(np.unique(g["star"]))
    assert len(stars) == 342
    original = np.isin(g["star"], stars[171:])
    rng = np.random.default_rng(7421)
    draws = [rng.multinomial(171, np.full(171, 1 / 171), size=DRAW_COUNT) for _ in range(2)]
    results, effects = {}, {}
    for horizon in (48, 480):
        scope, simulations = {}, []
        for side, held, weights in zip(("original", "swap_calibration_and_evaluation"), (original, ~original), draws):
            inputs = case_rows(g, y[horizon], horizon, held, scores[horizon], strong)
            scope[side], samples = replay(*inputs, weights, baseline["results"][side][str(horizon)])
            simulations.append(samples)
        names = inputs[3].keys()
        combined, arrays = combine(list(scope.values()), simulations, names, len(stars))
        effects.update({f"{horizon}__{name}": x for name, x in arrays.items()})
        results[str(horizon)] = {"each_half": scope, "both_halves": combined}
        for control, cases in combined.items():
            print(horizon, control, cases, flush=True)
    samples = output / "paired-bootstrap-recall.npz"
    with samples.open("xb") as f:
        np.savez_compressed(f, **effects)
    write_json(output / "report.json", {"status": "VALIDATION_ALERT_SENSITIVITY_COMPUTED", "test_opened": False,
                                       "protocol_sha256": sha(protocol), "bootstrap_recall_sha256": sha(samples),
                                       "resampled_curve_checks": 2 * 2 * len(CONTROLS) * 8,
                                       "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    target.relative_to(EVIDENCE)
    target.mkdir()
    with threadpool_limits(limits=1):
        run(target)
