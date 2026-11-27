"""Test a fixed physical tail anchored at the forecast peak, with an equal-light control."""

import argparse
import json
from pathlib import Path

import numpy as np

from verify_full_rise import load_onset_geometry
from verify_pair import digest, read
from verify_tail_reference import SEEDS, interval
from verify_tail_ratios import calibrated_amplitude


def project(prediction, tau):
    peak = prediction.argmax(axis=1)
    peak_flux = prediction[np.arange(len(prediction)), peak]
    lag = np.arange(prediction.shape[1]) - peak[:, None]
    tail = lag > 0
    factors = np.exp(-np.maximum(lag, 0) / tau)
    exponential = np.where(tail, peak_flux[:, None] * factors, prediction)
    remaining = tail.sum(axis=1)
    flat_factor = (factors * tail).sum(axis=1) / np.maximum(remaining, 1)
    flat = np.where(tail, peak_flux[:, None] * flat_factor[:, None], prediction)
    for shape in (flat, exponential):
        np.testing.assert_array_equal(shape[~tail], prediction[~tail])
        np.testing.assert_array_equal(shape.argmax(axis=1), peak)
        np.testing.assert_allclose(shape.max(axis=1), peak_flux, rtol=0, atol=0)
    np.testing.assert_allclose((flat * tail).sum(axis=1), (exponential * tail).sum(axis=1), atol=1e-12, rtol=1e-10)
    return {"curve_auxiliary": prediction, "equal_light_flat": flat, "exponential": exponential}


def verify(archive, measurements, annotations, protocol):
    rules = read(protocol)
    assert rules["status"] == "LOCKED_BEFORE_RECOUNT" and not rules["test_opened"]
    truth_meta = read(measurements / "measured_tails.json")
    geometry = load_onset_geometry(annotations)
    assert truth_meta["onset_geometry_sha256"] == read(annotations / "mapping.json")["sidecar_sha256"]
    truth_file = measurements / "measured_tails.npz"
    truth_id = digest(truth_file)
    assert truth_meta["status"] == "PASS" and not truth_meta["test_opened"] and truth_meta["measured_tails_sha256"] == truth_id
    with np.load(truth_file, allow_pickle=False) as data:
        used = data["rows"]
        picked = geometry["quiet_origin"][used] & (geometry["observed_prefix"][used] >= 48)
        rows, stars, y, peak, stop, sigma = (data[k][picked] for k in ("rows", "stars", "observed", "peak", "stop", "sigma"))
    np.testing.assert_array_equal(stars, geometry["star"][rows])
    held_stars = np.random.default_rng(42).permutation(np.unique(geometry["star"]))[171:]
    held = np.isin(stars, held_stars)
    assert held.sum() == 649 and len(rows) == 1469
    absolute_peak = y[np.arange(len(y)), peak]
    assert np.isfinite(absolute_peak).all() and (absolute_peak > 0).all()
    time = np.arange(y.shape[1])
    mask = (time >= peak[:, None] + 3) & (time < stop[:, None])
    assert np.all(mask.sum(axis=1) > 0)
    result = {}
    for seed in SEEDS:
        base = archive / f"evidence/real-shape-replay.OlTUfTje/seed{seed}"
        file = base / "predicted_tails.npz"
        record = read(base / "tail_verification.json")
        assert record["status"] == "PASS" and not record["test_opened"] and record["measurement_sha256"] == truth_id
        forecast_id = digest(file)
        assert record["predictions_sha256"] == forecast_id and record["symmetric_coverage"]
        schedule = read(archive / f"evidence/seed{seed}/schedule.json")
        assert schedule["population_tau"] == rules["population_tau_cadences"]
        with np.load(file, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["rows"], rows)
            np.testing.assert_array_equal(f["stars"], stars)
            np.testing.assert_array_equal(f["evaluation"], held)
            original = f["curve_auxiliary"].astype(float)
            trained_decay = f["individual_decay"].astype(float)
        assert np.isfinite(original).all() and (original >= 0).all()
        estimates = project(original, schedule["population_tau"])
        estimates["trained_individual_decay"] = trained_decay
        estimates["zero"] = np.zeros_like(original)
        absolute = {}
        for name, track in estimates.items():
            delta = abs(track - y) / absolute_peak[:, None]
            absolute[name] = {"peak": delta[np.arange(len(y)), peak][held],
                              "tail": ((delta * mask).sum(axis=1) / mask.sum(axis=1))[held]}
        reported = record["results"]["all_eligible_evaluation_stars"]["measurements"]
        for arm, reference in (("curve_auxiliary", "curve_auxiliary"), ("trained_individual_decay", "individual_decay")):
            for metric in ("peak", "tail"):
                np.testing.assert_allclose(absolute[arm][metric].mean(), reported[reference][f"{metric}_mae_over_observed_peak"], rtol=2e-7)
        contrasts = {}
        for name in ("curve_auxiliary", "equal_light_flat", "trained_individual_decay", "zero"):
            contrasts[name] = {metric: interval(stars[held], absolute["exponential"][metric] - absolute[name][metric])
                               for metric in ("peak", "tail")}
        nonzero = {k: p for k, p in estimates.items() if k != "zero"}
        scale = calibrated_amplitude(y, nonzero, peak, stop, stars, held, sigma, interval)
        timing_error = abs(original.argmax(axis=1) - peak)[held]
        result[str(seed)] = {"source_predictions_sha256": forecast_id, "median_peak_time_error": float(np.median(timing_error)),
                             "peak_within_two_cadences": int((timing_error <= 2).sum()),
                             "mean_absolute_error_over_observed_peak": {
                                 name: {k: float(v.mean()) for k, v in m.items()} for name, m in absolute.items()},
                             "paired_exponential_minus_control": contrasts,
                             "amplitude_calibrated_on_other_stars": scale}
    return {"status": "PASS", "test_opened": False, "protocol_sha256": digest(protocol),
            "source_sha256": digest(Path(__file__)), "measured_tails_sha256": truth_id,
            "evaluated_events": int(held.sum()), "evaluated_stars": len(np.unique(stars[held])), "seeds": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "measurements", "annotations", "protocol", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = verify(args.archive, args.measurements, args.annotations, args.protocol)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
