"""Compare forecast decay slopes with references that use no event-specific inputs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from verify_full_rise import load_onset_geometry
from verify_pair import digest, read


SEEDS = (42, 43, 44)
MODELS = ("curve_auxiliary", "fixed_decay", "individual_decay")


def weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    accumulated = weights[order].cumsum()
    mid = accumulated[-1] * .5
    point = values[order[np.searchsorted(accumulated, mid)]]
    tolerance = 1e-12 * max(1., mid)
    assert weights[values < point].sum() <= mid + tolerance
    assert weights[values > point].sum() <= mid + tolerance
    return float(point)


def interval(stars, delta):
    _, groups = np.unique(stars, return_inverse=True)
    n = int(groups.max()) + 1
    ids = np.random.default_rng(42).integers(0, n, (2000, n))
    sums = np.bincount(groups, weights=delta, minlength=n)
    counts = np.bincount(groups, minlength=n)
    return np.quantile(sums[ids].sum(axis=1) / counts[ids].sum(axis=1), [.025, .975]).tolist()


def verify(source, measurements, annotations, protocol):
    settings = read(protocol)
    assert settings["status"] == "LOCKED_BEFORE_RECOUNT" and not settings["test_opened"]
    replay = source / "evidence/real-shape-replay.OlTUfTje"
    truth_path = measurements / "measured_tails.npz"
    header = read(measurements / "measured_tails.json")
    assert header["status"] == "PASS" and not header["test_opened"]
    truth_sha = digest(truth_path)
    assert truth_sha == header["measured_tails_sha256"]
    geometry = load_onset_geometry(annotations)
    assert header["onset_geometry_sha256"] == read(annotations / "mapping.json")["sidecar_sha256"]
    with np.load(truth_path, allow_pickle=False) as archive:
        rows = archive["rows"]
        keep = geometry["quiet_origin"][rows] & (geometry["observed_prefix"][rows] >= 48)
        truth = {key: archive[key][keep] for key in archive.files}
    np.testing.assert_array_equal(truth["stars"], geometry["star"][truth["rows"]])
    score_sha, predictions, old = {}, {}, {}
    for seed in SEEDS:
        directory = replay / f"seed{seed}"
        path = directory / "predicted_tails.npz"
        info = read(directory / "tail_verification.json")
        assert info["status"] == "PASS" and not info["test_opened"] and info["symmetric_coverage"]
        assert info["measurement_sha256"] == truth_sha
        assert not any(info["max_replayed_score_difference"].values())
        score_sha[str(seed)] = digest(path)
        assert score_sha[str(seed)] == info["predictions_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["rows"], truth["rows"])
            np.testing.assert_array_equal(archive["stars"], truth["stars"])
            held_stars = np.random.default_rng(42).permutation(np.unique(geometry["star"]))[171:]
            held = np.isin(truth["stars"], held_stars)
            np.testing.assert_array_equal(archive["evaluation"], held)
            predictions[seed] = {name: archive[name] for name in MODELS}
        old[seed] = read(source / f"tail-ratios-seed{seed}.json")["by_noise_floor_multiple"]
        schedule = read(source / f"evidence/seed{seed}/schedule.json")
        assert schedule["population_tau"] == settings["population_tau_cadences"] and not schedule["test_opened"]
    assert held.sum() == 649 and len(held) == 1469

    y, peak, stop = (truth[name] for name in ("observed", "peak", "stop"))
    ages = np.arange(y.shape[1] - 1)[None, :] - peak[:, None]
    valid = (ages >= 2) & (ages + peak[:, None] + 1 < stop[:, None])
    floor = y[np.arange(len(y)), peak][:, None] * 1e-7
    expected = np.diff(np.log(np.maximum(y, floor)), axis=1)
    p = {seed: {arm: np.diff(np.log(np.maximum(p, floor)), axis=1) for arm, p in arrays.items()}
         for seed, arrays in predictions.items()}
    tau_ratio = -1. / settings["population_tau_cadences"]
    groups = np.digitize(ages, settings["lag_bin_edges_cadences"])
    report = {}
    for multiple in settings["noise_multiples"]:
        noise = multiple * truth["sigma"][:, None]
        pairs = valid & (y[:, :-1] >= noise) & (y[:, 1:] >= noise)
        count = pairs.sum(axis=1)
        weight = pairs / np.maximum(count[:, None], 1)
        evaluate = held & (count > 0)
        fit = (~held[:, None]) & pairs
        stars = truth["stars"][evaluate]
        median = weighted_median(expected[fit], weight[fit])
        lag_medians = []
        for index in range(len(settings["lag_bin_edges_cadences"]) + 1):
            use = fit & (groups == index)
            lag_medians.append(weighted_median(expected[use], weight[use]))
        def error(estimate):
            return (abs(expected - estimate) * weight).sum(axis=1)[evaluate]
        controls = {"population_formula": error(tau_ratio), "single_calibrated_ratio": error(median),
                    "calibrated_ratio_by_lag": error(np.asarray(lag_medians)[groups])}
        seed_result = {}
        for seed, fits in p.items():
            arm_results = {}
            for arm, forecast in fits.items():
                real = error(forecast)
                recorded = old[seed][str(multiple)]["mean_abs_log_ratio_error"][arm]
                np.testing.assert_allclose(real.mean(), recorded, atol=2e-7, rtol=0)
                typical_prediction = []
                for index in range(len(lag_medians)):
                    use = fit & (groups == index)
                    typical_prediction.append(weighted_median(forecast[use], weight[use]))
                no_event_features = error(np.asarray(typical_prediction)[groups])
                arm_results[arm] = {
                    "mean_abs_error": float(real.mean()), "network_lag_template_error": float(no_event_features.mean()),
                    "network_lag_template_ratios": typical_prediction,
                    "paired_error_differences_ci95_by_star": {
                        name: interval(stars, real - reference) for name, reference in
                        {**controls, "network_lag_template": no_event_features}.items()},
                }
            seed_result[str(seed)] = arm_results
        report[str(multiple)] = {"held_events": int(evaluate.sum()), "held_stars": int(len(np.unique(stars))),
                                 "calibration_events": int((~held & (count > 0)).sum()),
                                 "held_pairs": int(pairs[held].sum()), "calibrated_log_ratio": median,
                                 "calibrated_log_ratios_by_lag": lag_medians,
                                 "ref_errors": {name: float(v.mean()) for name, v in controls.items()},
                                 "fits": seed_result}
    return {"status": "PASS", "test_opened": False, "protocol_sha256": digest(protocol),
            "source_sha256": digest(Path(__file__)), "measured_tails_sha256": truth_sha,
            "predictions_sha256": score_sha, "ratios": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("source", "measurements", "annotations", "protocol", "output"):
        parser.add_argument(label, type=Path)
    args = parser.parse_args()
    result = verify(args.source, args.measurements, args.annotations, args.protocol)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
