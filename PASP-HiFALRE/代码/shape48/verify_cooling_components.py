"""Independently recompute the Kepler scores and transfer the rules to TESS."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive(path):
    with np.load(path, allow_pickle=False) as stream:
        return dict(stream)


def star_average(star, values):
    ids, event_star, counts = np.unique(star, return_inverse=True, return_counts=True)
    mean = np.zeros((len(ids), *values.shape[1:]))
    weights = 1. / counts[event_star]
    np.add.at(mean, event_star, values * weights.reshape((-1,) + (1,) * (values.ndim - 1)))
    return mean


def interval(by_star):
    rows = np.random.default_rng(42).integers(len(by_star), size=(1600, len(by_star)))
    return np.quantile(by_star[rows].mean(axis=1), [.025, .975])


def two_exponential(first, second, mixture, contrast):
    ratio = second / first
    # The curve is convex in z, so Newton iteration from z=1 stays above the root.
    z = np.ones_like(ratio)
    for _ in range(16):
        residual = mixture * z ** contrast + (1. - mixture) * z - ratio
        slope = mixture * contrast * z ** (contrast - 1.) + (1. - mixture)
        z -= residual / slope
    np.testing.assert_allclose(mixture * z ** contrast + (1. - mixture) * z, ratio,
                               rtol=0., atol=2e-14)
    fast_share = first * mixture
    slow_share = first - fast_share
    return np.column_stack([fast_share * z ** (k * contrast) + slow_share * z ** k
                            for k in (2, 3)])


def predictions(signal, factors, contrast):
    first, second = signal[:, 1:3].T
    ratio = second / first
    own_rate = ratio ** factors["empirical"]
    slope = first - second
    return {
        "hold": np.column_stack((second, second)),
        "linear": np.maximum(0., np.column_stack((second - slope, second - 2 * slope))),
        "one_exponential": np.column_stack((second * ratio, second * ratio ** 2)),
        "empirical_rate_adjustment": np.column_stack((second * own_rate, second * own_rate ** 2)),
        "two_exponentials": two_exponential(first, second, factors["mixture"], contrast),
    }


def errors(signal, scores):
    return {name: np.abs(pred - signal[:, 3:]) / signal[:, :1] for name, pred in scores.items()}


def fit(star, signal, protocol):
    contrast = protocol["fast_slow_rate_ratio"]
    first, second = signal[:, 1:3].T
    ratio = second / first
    uniq, ids, counts = np.unique(star, return_inverse=True, return_counts=True)
    weights = 1. / (len(uniq) * counts[ids])

    def mean_error(point):
        event = np.abs(point - signal[:, 3:]).mean(axis=1) / signal[:, 0]
        return float(np.dot(event, weights))

    mix = min(protocol["training_mixture_grid"],
              key=lambda m: mean_error(two_exponential(first, second, m, contrast)))

    def empirical_error(rate):
        r = ratio ** rate
        return mean_error(np.column_stack((second * r, second * r ** 2)))

    coefficient = min(protocol["training_empirical_grid"], key=empirical_error)
    factors = {"mixture": mix, "empirical": coefficient}
    means = {arm: mean_error(value) for arm, value in predictions(signal, factors, contrast).items()}
    control = min((arm for arm in means if arm != "two_exponentials"), key=means.__getitem__)
    return factors, means, control


def source_check(evidence, split, sample, inventory):
    if split == "train":
        base = evidence / "public-kepler-training-v1"
        receipt = base / "training-source-check.json"
        curves = archive(base / "segments.npz")
        curves["flux"] = np.memmap(base / "flux.f32", dtype="float32", mode="r")
        curves["label"] = np.memmap(base / "activity.bool", dtype=bool, mode="r")
    else:
        base = evidence / "public-kepler-development-v1"
        receipt = base / "validation-source-check.json"
        curves = archive(base / "project-validation-curves.npz")
    assert not read(receipt)["test_opened"] and sha(receipt) == inventory["source_receipt_sha256"]
    segments = {(kid, source): row for row, (kid, source) in enumerate(zip(curves["kid"], curves["source"], strict=True))}
    assert len(segments) == len(curves["kid"])
    for row in range(0, len(sample["star"]), 97):
        i = segments[sample["star"][row], sample["source"][row]]
        start, end = curves["offsets"][i:i + 2]
        onset, peak = sample["onset"][row], sample["peak_index"][row]
        assert 8 <= onset <= peak and start + peak + 4 < end
        quiet = curves["flux"][start + onset - 8:start + onset].astype(float)
        quiet = quiet[np.isfinite(quiet)]
        base = np.median(quiet)
        noise = 1.4826 * np.median(np.abs(quiet - base))
        labels = curves["label"][start:start + peak + 5]
        assert len(quiet) >= 6 and noise == sample["noise"][row]
        assert not labels[onset - 8:onset].any() and labels[onset:peak + 1].all()
        reopens = np.flatnonzero(labels[onset + 1:] & ~labels[onset:-1])
        assert not len(reopens)
        signal = curves["flux"][start + onset:start + peak + 5].astype(float) - base
        expected = sample["measured_excess"][row]
        np.testing.assert_array_equal(signal[-5:], expected)
        for k in range(peak - onset):
            a, b, c = signal[k:k + 3]
            assert not (np.isfinite(a) and a >= 5 * noise and a >= b > c >= 2 * noise)
    return set(curves["kid"].tolist()), len(range(0, len(sample["star"]), 97))


def describe(star, differences, control):
    means = {name: star_average(star, value) for name, value in differences.items()}
    paired = (means["two_exponentials"] - means[control]).mean(axis=1)
    return {"events": len(star), "stars": len(paired),
            "equal_star_mean_error": {n: float(v.mean()) for n, v in means.items()},
            "first_cadence_error": {n: float(v[:, 0].mean()) for n, v in means.items()},
            "second_cadence_error": {n: float(v[:, 1].mean()) for n, v in means.items()},
            "two_exponentials_minus_selected_control_error_ci95": interval(paired).tolist()}


def tess_transfer(evidence, protocol, kepler_fit, control):
    directory = evidence / "tess20-observed-decay-coverage-v1"
    receipt = read(directory / "report.json")
    path = directory / "scores.npz"
    assert not receipt["test_opened"] and sha(path) == receipt["scores_sha256"]
    data = archive(path)
    raw = data["post_peak_raw_excess"].reshape(-1, 5, 6)
    observed = np.nanmean(raw, axis=2)
    np.testing.assert_array_equal(observed, data["coarse_averaged_excess"])
    use = (data["peak_excess"] >= observed[:, 0]) & np.isfinite(observed[:, :4]).all(axis=1)
    signal = np.column_stack((data["peak_excess"], observed[:, :4]))[use]
    assert ((signal[:, 1] > signal[:, 2]) & (signal[:, 2] > 0)).all()
    star, calibration = data["tic"][use], data["calibration_star"][use]
    assert len(set(star[calibration]) & set(star[~calibration])) == 0
    local, _, local_control = fit(star[calibration], signal[calibration], protocol)
    complete = np.isfinite(raw[:, :4]).all(axis=(1, 2))[use]

    def compare(factors, ordinary, mask):
        points = signal[mask]
        both = predictions(points, factors, protocol["fast_slow_rate_ratio"])
        return describe(star[mask], errors(points, both), ordinary)

    return {"source_sha256": sha(path), "admitted": len(star), "kepler_fit": kepler_fit,
            "nominal_two_minute_steps": True, "error_divisor": "observed peak above background",
            "tess_calibration_events": int(calibration.sum()),
            "tess_calibration_stars": len(set(star[calibration])),
            "kepler_control": control, "tess_only_calibration": local, "tess_control": local_control,
            "fixed_kepler_on_tess": compare(kepler_fit, control, ~calibration),
            "fixed_kepler_on_complete_tess_bins": compare(kepler_fit, control, ~calibration & complete),
            "previous_tess_calibration_stars_refit": compare(local, local_control, ~calibration)}


def run(directory):
    protocol = read(directory / "protocol.json")
    reported_fit = read(directory / "training-fits.json")
    report = read(directory / "report.json")
    assert all(not artifact["test_opened"] for artifact in (protocol, reported_fit, report))
    assert reported_fit["protocol_sha256"] == sha(directory / "protocol.json")
    assert report["training_fits_sha256"] == sha(directory / "training-fits.json")
    assert report["validation_predictions_sha256"] == sha(directory / "validation-predictions.npz")
    samples, members, source_replays = {}, {}, {}
    for split in ("train", "validation"):
        path = directory / f"{split}-samples.npz"
        receipt = report["inventory"][split]
        assert sha(path) == receipt["sample_sha256"]
        samples[split] = archive(path)
        members[split], source_replays[split] = source_check(directory.parent, split, samples[split], receipt)
    assert not members["train"].intersection(members["validation"])
    train = samples["train"]
    fit_values, scores, control = fit(train["star"], train["measured_excess"], protocol)
    assert fit_values == reported_fit["factors"] and control == reported_fit["ordinary_control_selected"]
    for arm, score in scores.items():
        np.testing.assert_allclose(score, reported_fit["train_errors"][arm], rtol=0., atol=2e-12)

    val = samples["validation"]
    star, signal = val["star"], val["measured_excess"]
    scores = predictions(signal, fit_values, protocol["fast_slow_rate_ratio"])
    recorded = archive(directory / "validation-predictions.npz")
    for arm, point in scores.items():
        np.testing.assert_allclose(point, recorded[arm], rtol=1e-11, atol=1e-12)
    ids = np.random.default_rng(42).permutation(sorted(members["validation"]))
    left = np.isin(star, ids[:len(ids) // 2])
    partitions = {"all": np.ones(len(star), bool), "high_snr": signal[:, 2] >= 8 * val["noise"],
                  "first_star_half": left, "second_star_half": ~left}
    err = errors(signal, scores)
    checked = 0
    for partition, mask in partitions.items():
        derived = describe(star[mask], {arm: rms[mask] for arm, rms in err.items()}, control)
        saved = report["validation"][partition]
        for field, value in derived.items():
            if isinstance(value, dict):
                for arm, mean in value.items():
                    np.testing.assert_allclose(mean, saved[field][arm], rtol=0., atol=2e-12)
                    checked += 1
            else:
                np.testing.assert_allclose(value, saved[field], rtol=0., atol=2e-12)
                checked += np.size(value)
    transfer = tess_transfer(directory.parent, protocol, fit_values, control)
    outcome = {"status": "PASS", "test_opened": False, "report_sha256": sha(directory / "report.json"),
               "verifier_sha256": sha(Path(__file__)), "sample_source_replays": source_replays,
               "fitted_candidates_checked": len(protocol["training_mixture_grid"]) + len(protocol["training_empirical_grid"]),
               "kepler_prediction_values_checked": sum(v.size for v in scores.values()),
               "kepler_aggregate_values_checked": int(checked), "tess_transfer": transfer}
    with (directory / "verification.json").open("x", encoding="utf-8") as stream:
        json.dump(outcome, stream, indent=2)
        stream.write("\n")
    print(json.dumps(outcome, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory.resolve(strict=True))
