"""Recount low-false-alarm and tail diagnostics from the development archives."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import precision_recall_curve

from recount_reference_scores import read_json


MODELS = ("flare_matched", "hiflare")
FPR_LIMITS = (0.001, 0.005, 0.01, 0.05)
TOP_FRACTIONS = (0.01, 0.05)
CADENCE_MINUTES = 29.4244


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def activity_diagnostics(y, score, curve):
    _, hits, false_alarms = curve(y, score)
    positives = int(y.sum())
    negative = len(y) - positives
    result = {"recall_at_fpr": {}, "precision_at_top": {}}
    for limit in FPR_LIMITS:
        eligible = false_alarms <= int(negative * limit)
        result["recall_at_fpr"][str(limit)] = float(hits[eligible].max() / positives) if eligible.any() else 0.0
    order = np.argsort(-score, kind="stable")
    for share in TOP_FRACTIONS:
        top = int(np.ceil(share * len(y)))
        result["precision_at_top"][str(share)] = float(y[order[:top]].mean())
    return result


def transferred_alerts(end, geometry, scores):
    from verify_full_rise import operating_point
    from verify_pair import event_ids

    comparison = read_json(end / "100/matched-validation.json")["cases"]["seed42_1093960"]
    expected = comparison["matched_coverage_onsets"]["frozen_quiet_fpr_1pct"]
    stars = np.random.default_rng(42).permutation(np.unique(geometry["star"]))
    groups = np.isin(geometry["star"], stars[171:]).astype(int)
    eligible = geometry["quiet_origin"] & (geometry["observed_prefix"] >= 48)
    y = ((geometry["event"] >= 1) & (geometry["event"] <= 48)).astype(int)
    sample = eligible & (groups == 1)
    event = sample & (y == 1)
    quiet_windows = int((sample & (y == 0)).sum())
    event_keys = event_ids(geometry, event)
    total_events = len(np.unique(event_keys, axis=0))
    assert total_events == 3097 and quiet_windows == 47777

    counts = {}
    for model in MODELS:
        p = scores[model]
        rule = operating_point(y, p, groups, eligible)
        threshold = rule["calibration"]["threshold_inclusive"]
        assert threshold == expected[model]["calibration"]["threshold_inclusive"]
        positive = event & (p >= threshold)
        keys, group = np.unique(event_ids(geometry, positive), axis=0, return_inverse=True)
        leads = np.zeros(len(keys), dtype=float)
        np.maximum.at(leads, group, geometry["event"][positive])
        false_alarms = int((sample & (y == 0) & (p >= threshold)).sum())
        alerts = int((sample & (p >= threshold)).sum())
        assert len(keys) == expected[model]["evaluation"]["tp"]
        assert false_alarms == expected[model]["evaluation"]["fp"]
        counts[model] = {
            "threshold": threshold, "events": len(keys), "false_alarms": false_alarms,
            "precision": int(positive.sum()) / alerts, "event_recall": len(keys) / total_events,
            "realised_fpr": false_alarms / quiet_windows,
            "median_lead_hours": float(np.median(leads) * CADENCE_MINUTES / 60),
            "alerts_per_1000_eligible_origins": alerts * 1000 / int(sample.sum()),
        }
    return counts


def tail_summary(evidence):
    from verify_cooling_components import predictions, sha, star_average

    folder = evidence / "kepler-slowing-decay-20261125-v1"
    report = read_json(folder / "report.json")
    protocol = read_json(folder / "protocol.json")
    fit = read_json(folder / "training-fits.json")
    reference = fit["ordinary_control_selected"]
    assert not report["test_opened"]
    kepler_samples = folder / "validation-samples.npz"
    kepler_predictions = folder / "validation-predictions.npz"
    assert sha(kepler_samples) == report["inventory"]["validation"]["sample_sha256"]
    assert sha(kepler_predictions) == report["validation_predictions_sha256"]
    kepler = archive(kepler_samples)
    predicted = archive(kepler_predictions)
    tess = evidence / "tess20-observed-decay-coverage-v1"
    tess_scores = tess / "scores.npz"
    assert sha(tess_scores) == read_json(tess / "report.json")["scores_sha256"]
    t = archive(tess_scores)
    raw = t["post_peak_raw_excess"].reshape(-1, 5, 6)
    mean = t["coarse_averaged_excess"]
    good = (t["peak_excess"] >= mean[:, 0]) & np.isfinite(mean[:, :4]).all(axis=1)
    use = good & ~t["calibration_star"]
    complete = np.isfinite(raw[:, :4]).all(axis=(1, 2))[use]
    signal = np.column_stack((t["peak_excess"], mean[:, :4]))[use]
    tess_scores = predictions(signal, fit["factors"], protocol["fast_slow_rate_ratio"])
    assert len(signal) == 264 and complete.sum() == 81

    def describe(stars, signal, forecasts):
        normalised_residuals = {name: (forecasts[name] - signal[:, 3:]) / signal[:, :1]
                                for name in (reference, "two_exponentials")}
        errors = {name: abs(value).mean(axis=1) for name, value in normalised_residuals.items()}
        change = errors["two_exponentials"] - errors[reference]
        improved, worsened = change < -1e-12, change > 1e-12
        metrics = {"events": len(signal), "stars": len(np.unique(stars)),
                   "improved": int(improved.sum()), "worsened": int(worsened.sum()),
                   "ties": int((~(improved | worsened)).sum()),
                   "equal_star_improved_fraction": float(star_average(stars, improved.astype(float)).mean()),
                   "equal_star_worsened_fraction": float(star_average(stars, worsened.astype(float)).mean()),
                   "equal_star_mean_signed_residual": {
                       name: float(star_average(stars, value.mean(axis=1)).mean())
                       for name, value in normalised_residuals.items()},
                   "equal_star_mean_absolute_error": {
                       name: float(star_average(stars, value).mean()) for name, value in errors.items()}}
        return metrics

    result = {
        "kepler": describe(kepler["star"], kepler["measured_excess"], predicted),
        "tess": describe(t["tic"][use], signal, tess_scores),
    }
    result["kepler"]["missing_target_rejections"] = report["inventory"]["validation"]["rejection_reasons"]["targets_not_observed"]
    result["tess"]["complete_native_exposures"] = int(complete.sum())
    return result


def render_pr(destination, activity, cohorts, scores, fixed_operating_points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    styles = {
        "hiflare": ("#0072A8", "-", "HiFLARE"),
        "flare_matched": ("#454B54", "--", "FLARE"),
        "history_rate": ("#A65C16", "-.", "History rate"),
        "prevalence": ("#777777", ":", "Prevalence"),
    }
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.7,
                         "pdf.fonttype": 42, "axes.labelsize": 9, "mathtext.default": "regular"}):
        fig, axes = plt.subplots(2, 2, figsize=(7.05, 5.05), sharex=True, sharey=True)
        for i, horizon in enumerate((48, 480)):
            for j, (label, keep) in enumerate(cohorts.items()):
                ax = axes[i, j]
                tag = "abcd"[2 * i + j]
                ax.set_title(f"({tag}) {label} · {horizon} cadences", loc="left", fontsize=8.5, pad=4)
                y = activity[horizon][keep]
                for name, score in scores[horizon].items():
                    color, linestyle, _ = styles[name]
                    pp, rr, _ = precision_recall_curve(y, score[keep], drop_intermediate=True)
                    ax.step(rr, pp, where="post", color=color, linestyle=linestyle, linewidth=1.25)
                    if name != "history_rate":
                        op = fixed_operating_points[(horizon, label, name)]
                        ax.plot(*op, "o", markersize=3.5, color=color, markeredgecolor="white", markeredgewidth=0.4)
                ax.axhline(y.mean(), color=styles["prevalence"][0], linestyle=":", linewidth=1)
                ax.set(xlim=(0, 1), ylim=(0, 1.02))
                ax.xaxis.set_major_locator(MultipleLocator(0.2))
                ax.yaxis.set_major_locator(MultipleLocator(0.2))
                ax.tick_params(direction="in", length=3, top=True, right=True)
                if j == 0:
                    ax.set_ylabel("Precision")
                if i == 1:
                    ax.set_xlabel("Recall")
        handles = [Line2D([], [], color=color, linestyle=linestyle, label=label)
                   for color, linestyle, label in styles.values()]
        handles.append(Line2D([], [], color="#454B54", linestyle="none", marker="o",
                              markersize=4, label="1% false-alarm cap"))
        fig.legend(handles=handles, ncol=5, loc="upper center", frameon=False, fontsize=7.4,
                   bbox_to_anchor=(0.5, 0.995))
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.10, top=0.90, hspace=0.25, wspace=0.13)
        fig.savefig(destination, metadata={"Title": "Activity precision and recall at two horizons"})
        fig.savefig(destination.with_suffix(".png"), dpi=170)
        plt.close(fig)


def replay(root, figure):
    sys.path[:0] = [str(root / "B/code/pasp-scale-v1"), str(root / "PASP-HiFALRE/代码/shape48")]
    from verify import ap_reference
    from verify_full_rise import load_onset_geometry, score_curve

    incoming = root / "B/incoming/PASP-scale-v1"
    evidence = root / "PASP-HiFALRE/证据"
    geometry = load_onset_geometry(evidence / "native-onset.TSHSeBnJ/evidence/result")
    rows = geometry["formal_rows"]
    end = incoming / "nov26-main-epoch40-idlroido"
    controls = archive(incoming / "nov26-best-common34-v1/selection-inputs.npz")
    np.testing.assert_array_equal(controls["rows"], rows)
    probability = {model: archive(end / "100/evidence/curve" / (model + "-100-s42/validation_1093960.npz"))
                   for model in MODELS}
    for data in probability.values():
        np.testing.assert_array_equal(data["rows"], rows)
        np.testing.assert_array_equal(data["y48"], controls["y48"])

    activity = {h: probability["hiflare"][f"y{h}"] for h in (48, 480)}
    baseline = {"history_rate": controls["activity_rate"][:, 0]}
    scores = {
        48: {**{model: probability[model]["p48"] for model in MODELS}, **baseline},
        480: {"hiflare": probability["hiflare"]["p480"], **baseline},
    }
    cohorts = {"All origins": np.ones(len(rows), dtype=bool), "Excluding active origins": ~geometry["active_origin"]}
    output, operating_points = {}, {}
    for horizon in (48, 480):
        output[str(horizon)] = {}
        for label, keep in cohorts.items():
            y = activity[horizon][keep]
            output[str(horizon)][label] = {
                "windows": len(y), "positives": int(y.sum()), "prevalence": float(y.mean()),
                "persistence_ap": ap_reference(y, geometry["active_origin"][keep].astype(float)),
                "ap": {name: ap_reference(y, p[keep]) for name, p in scores[horizon].items()},
                "model_diagnostics": {},
            }
            for model in (name for name in scores[horizon] if name in MODELS):
                p = scores[horizon][model][keep]
                output[str(horizon)][label]["model_diagnostics"][model] = activity_diagnostics(y, p, score_curve)
                _, hits, false_alarms = score_curve(y, p)
                valid = false_alarms <= int((len(y) - y.sum()) * 0.01)
                if valid.any():
                    idx = np.flatnonzero(valid & (hits == hits[valid].max()))[0]
                    operating_points[horizon, label, model] = hits[idx] / y.sum(), hits[idx] / (hits[idx] + false_alarms[idx])
                else:
                    operating_points[horizon, label, model] = 0., 1.
    if figure is not None:
        render_pr(figure, activity, cohorts, scores, operating_points)
    return {"test_opened": False, "activity": output,
            "threshold_transfer": transferred_alerts(end, geometry, {model: scores[48][model] for model in MODELS}),
            "tail": tail_summary(evidence)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    cli.add_argument("--figure", type=Path)
    args = cli.parse_args()
    print(json.dumps(replay(args.root.resolve(), args.figure), indent=2, allow_nan=False))
