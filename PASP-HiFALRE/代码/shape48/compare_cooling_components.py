"""Forecast the next two measured tail cadences from an already observed decline."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "PASP-HiFALRE/证据"
sys.path.insert(0, str(ROOT / "B/code/pasp-scale-v1"))
from prepare import sha, write_json
from verify import read


BACKGROUND = 8
FAST_SLOW_RATE_RATIO = 1.600 / .2783
MIXTURE_WEIGHTS = np.linspace(0., .95, 39)
EMPIRICAL_RATE_FACTORS = np.linspace(0., 2., 81)
ARMS = ("hold", "linear", "one_exponential", "empirical_rate_adjustment", "two_exponentials")


def source(split):
    if split == "train":
        directory = EVIDENCE / "public-kepler-training-v1"
        receipt = directory / "training-source-check.json"
        source_record = read(receipt)
        paths = source_record["export_sha256"]
        for name in ("segments.npz", "flux.f32", "activity.bool"):
            assert sha(directory / name) == paths[name]
        with np.load(directory / "segments.npz", allow_pickle=False) as f:
            data = dict(f)
        data["flux"] = np.memmap(directory / "flux.f32", dtype=np.float32, mode="r")
        data["label"] = np.memmap(directory / "activity.bool", dtype=np.bool_, mode="r")
        assert source_record["training_segments"] == len(data["kid"])
    else:
        directory = EVIDENCE / "public-kepler-development-v1"
        receipt = directory / "validation-source-check.json"
        source_record = read(receipt)
        path = directory / "project-validation-curves.npz"
        assert sha(path) == source_record["export_sha256"]
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
        assert source_record["source_segments"] == len(data["kid"])
    assert source_record["status"] == "PASS" and not source_record["test_opened"]
    assert len(data["flux"]) == len(data["label"]) == int(data["offsets"][-1])
    return data, sha(receipt)


def first_decline(flux, begin, end, baseline, noise):
    last = min(end, len(flux) - 2)
    if last <= begin:
        return None
    available = flux[begin:last + 2].astype(float) - baseline
    peak, first, second = available[:-2], available[1:-1], available[2:]
    seen = np.flatnonzero(np.isfinite(peak) & (peak >= 5 * noise) & (peak >= first) &
                          (first > second) & (second >= 2 * noise))
    return begin + int(seen[0]) if len(seen) else None


def collect(data):
    events, failures = [], Counter()
    replay = 0
    for i, (start, stop) in enumerate(zip(data["offsets"][:-1], data["offsets"][1:], strict=True)):
        labels = data["label"][start:stop]
        flux = data["flux"][start:stop]
        edges = np.flatnonzero(np.diff(np.r_[False, labels != 0, False]))
        for index, (begin, end) in enumerate(edges.reshape(-1, 2)):
            if begin < BACKGROUND or labels[begin - BACKGROUND:begin].any():
                failures["quiet_background_unavailable"] += 1
                continue
            quiet = flux[begin - BACKGROUND:begin].astype(float)
            quiet = quiet[np.isfinite(quiet)]
            if len(quiet) < 6:
                failures["background_missing"] += 1
                continue
            baseline = np.median(quiet)
            noise = 1.4826 * np.median(abs(quiet - baseline))
            if not np.isfinite(noise) or noise <= 0:
                failures["zero_background_noise"] += 1
                continue
            # A distinct catalogue event ends the usable segment.
            next_begin = edges[2 * index + 2] if 2 * index + 2 < len(edges) else len(flux)
            prefix = flux[:next_begin]
            peak = first_decline(prefix, begin, end, baseline, noise)
            if peak is None:
                failures["no_observed_decline"] += 1
                continue
            if peak + 4 >= len(prefix) or not np.isfinite(prefix[peak:peak + 5]).all():
                failures["targets_not_observed"] += 1
                continue
            if len(events) % 19 == 0:
                assert first_decline(prefix[:peak + 3], begin, end, baseline, noise) == peak
                replay += 1
            signal = prefix[peak:peak + 5].astype(float) - baseline
            events.append((int(data["kid"][i]), int(data["source"][i]), int(begin), peak, noise, *signal))
    assert events
    columns = np.asarray(events)
    return {"star": columns[:, 0].astype(int), "source": columns[:, 1].astype(int), "onset": columns[:, 2].astype(int),
            "peak_index": columns[:, 3].astype(int), "noise": columns[:, 4], "measured_excess": columns[:, 5:]}, failures, replay


def two_components(fraction, weight, steps):
    lo, hi = np.zeros_like(fraction), np.ones_like(fraction)
    for _ in range(40):
        middle = (lo + hi) * .5
        smaller = weight * middle ** FAST_SLOW_RATE_RATIO + (1. - weight) * middle < fraction
        lo = np.where(smaller, middle, lo)
        hi = np.where(smaller, hi, middle)
    slow = ((lo + hi) * .5)[:, None] ** steps
    return (weight * slow ** FAST_SLOW_RATE_RATIO + (1 - weight) * slow) / fraction[:, None]


def inputs(data):
    peak, first, second, a, b = data["measured_excess"].T
    fraction = second / first
    assert ((peak >= first) & (first > second) & (second >= 2 * data["noise"])).all()
    return peak, first, second, fraction, np.column_stack((a, b))


def predictions(factors, data):
    _, first, second, fraction, _ = inputs(data)
    lag = np.arange(1, 3)[None, :]
    return {"hold": np.repeat(second[:, None], 2, axis=1),
            "linear": np.maximum(0., second[:, None] - lag * (first - second)[:, None]),
            "one_exponential": second[:, None] * fraction[:, None] ** lag,
            "empirical_rate_adjustment": second[:, None] * fraction[:, None] ** (factors["empirical"] * lag),
            "two_exponentials": second[:, None] * two_components(fraction, factors["mixture"], lag + 1)}


def star_means(star, values):
    _, labels, counts = np.unique(star, return_inverse=True, return_counts=True)
    return np.bincount(labels, weights=values) / counts


def fit(data):
    peak, _, second, fraction, target = inputs(data)
    lag = np.arange(1, 3)[None, :]

    def error(p):
        event = abs(p - target).mean(axis=1) / peak
        return float(star_means(data["star"], event).mean())

    mixture = min(MIXTURE_WEIGHTS, key=lambda w: error(second[:, None] * two_components(fraction, w, lag + 1)))
    empirical = min(EMPIRICAL_RATE_FACTORS, key=lambda w: error(second[:, None] * fraction[:, None] ** (w * lag)))
    factors = {"mixture": float(mixture), "empirical": float(empirical)}
    model = predictions(factors, data)
    return factors, {name: error(p) for name, p in model.items()}


def summarize(data, all_scores, chosen, mask):
    peak, _, _, _, target = inputs(data)
    stars = data["star"][mask]
    if not len(stars):
        return {"events": 0, "stars": 0}
    errors = {name: abs(value - target)[mask] / peak[mask, None] for name, value in all_scores.items()}
    paired = star_means(stars, (errors["two_exponentials"] - errors[chosen]).mean(axis=1))
    rng = np.random.default_rng(42)
    average = rng.choice(paired, size=(1600, len(paired)), replace=True).mean(axis=1)
    return {"events": len(stars), "stars": int(len(paired)),
            "equal_star_mean_error": {name: float(star_means(stars, err.mean(axis=1)).mean()) for name, err in errors.items()},
            "first_cadence_error": {name: float(star_means(stars, err[:, 0]).mean()) for name, err in errors.items()},
            "second_cadence_error": {name: float(star_means(stars, err[:, 1]).mean()) for name, err in errors.items()},
            "two_exponentials_minus_selected_control_error_ci95": np.quantile(average, [.025,.975]).tolist()}


def run(output):
    output.mkdir()
    check = output / "protocol.json"
    fixed_tau = np.array([.2, .4, .8])
    test = two_components(fixed_tau, 0., np.arange(2, 4)[None, :])
    np.testing.assert_allclose(test, fixed_tau[:, None] ** np.arange(1,3)[None, :], rtol=1e-10, atol=0.)
    joint = two_components(fixed_tau, .4, np.arange(1, 4)[None, :])
    np.testing.assert_allclose(joint[:, 0], 1., rtol=1e-10, atol=0.)
    assert (np.diff(joint, axis=1) < 0).all() and (joint[:, 1] >= fixed_tau).all()
    write_json(check, {"status": "RULES_FROZEN_BEFORE_REPLAY", "test_opened": False, "source_sha256": sha(Path(__file__)),
                       "scope": "Original train and development stars. Choose the first already visible, bright peak followed "
                                "by two decreasing excess values after the labelled event begins. Fit a pre-event median from "
                                "at least six of eight positions and a MAD-based noise scale. Both subsequent target points "
                                "must have observations, with no selection on their brightness.",
                       "models": "Each uses identical two tail observations. Keep the latest level, extend a linear drop, "
                                 "single exponential, one training-fitted multiplier of the recent rate, or a positive sum "
                                 "of two exponentials with one fitted fast fraction and a fixed rate contrast.",
                       "rate_ratio_source": "Davenport et al. 2014, equation 4, https://doi.org/10.1088/0004-637X/797/2/122",
                       "fast_slow_rate_ratio": FAST_SLOW_RATE_RATIO, "training_mixture_grid": MIXTURE_WEIGHTS.tolist(),
                       "training_empirical_grid": EMPIRICAL_RATE_FACTORS.tolist(),
                       "primary": "Use measured background-subtracted flux, including negative measurements. For both "
                                  "future exposures, average absolute error as a fraction of the observed peak, "
                                  "equal weight per star. Fit only on training stars and choose the ordinary control "
                                  "with lowest training error. Evaluate the same locked parameters on validation stars.",
                       "secondary": "Apply the same fits to high-SNR prefixes (second tail point >=8 background noise scales) "
                                    "and to two seeded halves of development stars."})
    prepared, records = {}, {}
    memberships = {}
    for kind in ("train", "validation"):
        data, receipt = source(kind)
        memberships[kind] = set(data["kid"].tolist())
        sample, skipped, checks = collect(data)
        file = output / f"{kind}-samples.npz"
        with file.open("xb") as f:
            np.savez_compressed(f, **sample)
        prepared[kind] = sample
        records[kind] = {"source_receipt_sha256": receipt, "sample_sha256": sha(file), "events": len(sample["star"]),
                         "rejection_reasons": dict(skipped), "past_only_replays": checks}
    assert not memberships["train"].intersection(memberships["validation"])
    factors, error = fit(prepared["train"])
    control = min((name for name in error if name != "two_exponentials"), key=error.__getitem__)
    write_json(output / "training-fits.json", {"test_opened": False, "factors": factors, "ordinary_control_selected": control,
                                              "train_errors": error, "protocol_sha256": sha(check)})
    val = prepared["validation"]
    archive = output / "validation-predictions.npz"
    preds = predictions(factors, val)
    with archive.open("xb") as f:
        np.savez_compressed(f, **preds)
    ids = np.random.default_rng(42).permutation(sorted(memberships["validation"]))
    left = np.isin(val["star"], ids[:len(ids)//2])
    subsets = {"all": np.ones(len(left), bool), "high_snr": val["measured_excess"][:,2] >= 8 * val["noise"],
               "first_star_half": left, "second_star_half": ~left}
    report = {"status": "REAL_TAIL_FORECAST_DEVELOPMENT_COMPARISON", "test_opened": False, "inventory": records,
              "training_fits_sha256": sha(output / "training-fits.json"), "validation_predictions_sha256": sha(archive),
              "validation": {kind: summarize(val, preds, control, use) for kind, use in subsets.items()}}
    write_json(output / "report.json", report)
    print(factors, control, report["inventory"], report["validation"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    path = args.output.resolve()
    path.relative_to(EVIDENCE)
    run(path)
