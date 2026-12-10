"""Recheck early checkpoint choices and score them on later, separate stars."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from prepare import sha, write_json
from verify import ap_reference, read
from verify_author_draws import bootstrap


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "PASP-HiFALRE/代码/shape48"))
from verify_full_rise import equal_false_alarms, load_onset_geometry, operating_point
from verify_pair import event_ids
from verify_strong_onset_replay import rematched_bootstrap


ARMS = ("flare_matched", "hiflare")
METHODS = ("raw", "same_history")


def run(out):
    selection = out / "selection.json"
    plan = out / "protocol.json"
    raw = out / "selected-original-scores.npz"
    adapted = out / "selected-adapted-scores.npz"
    transformed = out / "original-adapter-inputs.npz"
    fitted = read(out / "selected-adapters.json")
    inputs = out / "selection-inputs.npz"
    selection_report, design = read(selection), read(plan)
    assert selection_report["status"] == "EARLY_SELECTION_COMPLETE" and design["status"] == "LOCKED_BEFORE_SELECTION"
    assert selection_report["test_opened"] is design["test_opened"] is False
    assert sha(plan) == selection_report["protocol_sha256"] and sha(raw) == selection_report["scores_sha256"]
    assert fitted["status"] == "PASS" and not fitted["test_opened"]
    assert sha(selection) == fitted["selection_sha256"] and sha(adapted) == fitted["adapted_scores_sha256"]
    assert sha(inputs) == design["early_inputs_sha256"]
    epochs = design["candidate_epochs"]
    assert epochs and epochs == list(range(1, len(epochs) + 1))
    geometry_path = ROOT / "PASP-HiFALRE/证据/native-onset.TSHSeBnJ/evidence/result"
    g = load_onset_geometry(geometry_path)
    assert sha(geometry_path / "native_validation_onsets.npz") == design["validation_geometry_sha256"]
    with np.load(inputs, allow_pickle=False) as f:
        rows, star, q, y = (f[k] for k in ("rows", "stars", "quarter", "y48"))
    # Keep the archived float32 transform so replay preserves training-host scores.
    with np.load(transformed, allow_pickle=False) as f:
        assert f["source_sha"].item() == design["early_inputs_sha256"]
        np.testing.assert_array_equal(f["rows"], rows)
        h = f["history"]
    assert h.shape == (len(rows), 8) and np.isfinite(h).all()
    np.testing.assert_array_equal(rows, g["formal_rows"])
    np.testing.assert_array_equal(star, g["star"])
    allowed = g["quiet_origin"] & (g["observed_prefix"] >= 48)
    lead = g["event"]
    onset = (1 <= lead) & (lead <= 48)
    np.testing.assert_array_equal(y[allowed], onset[allowed])
    assert len(np.unique(event_ids(g, allowed & onset), axis=0)) == int((allowed & onset).sum()) == 7_062
    cohort = np.random.default_rng(42).permutation(np.unique(star))
    early = (1 <= q) & (q <= 6)
    results = {}
    checks = {"candidate_values_used": 0, "selected_activity_points_replayed": 0, "held_ap_scores": 0,
              "alert_counts": 0, "adapter_replays": 0}
    cases = selection_report["runs"]
    with np.load(raw, allow_pickle=False) as archive, np.load(adapted, allow_pickle=False) as auxiliary:
        np.testing.assert_array_equal(archive["rows"], rows)
        np.testing.assert_array_equal(auxiliary["rows"], rows)
        for side, (front, rear) in (("original", (cohort[:171], cohort[171:])), ("swapped", (cohort[171:], cohort[:171]))):
            choose = early & np.isin(star, front[85:])
            held = np.isin(star, rear)
            results[side] = {}
            for fraction in (25, 50, 75, 100):
                by_method = {}
                for method in METHODS:
                    activity, warnings, chosen = {}, {}, {}
                    for arm in ARMS:
                        name = f"{fraction}_{arm}"
                        r = cases[name]
                        order = r["early_activity_ap"][side][method]
                        assert set(map(int, order)) == set(design["candidate_epochs"])
                        best = max(order, key=lambda e: (order[e], -int(e)))
                        assert r["selected_epochs"][side][method] == best
                        chosen[arm] = int(best)
                        p = archive[f"{name}_{best}"]
                        assert p.shape == y.shape and ((0.0 <= p) & (p <= 1.0)).all()
                        if method == "raw":
                            activity[arm], warnings[arm] = p, p
                        else:
                            x = np.column_stack((logit(np.clip(p.astype(float), 1e-7, 1.0 - 1e-7)), h))
                            for task, dest in (("activity", activity), ("onset", warnings)):
                                key = f"{side}_{name}_{task}"
                                params = fitted["models"][key]
                                assert params["epoch"] == int(best)
                                z = (x - np.asarray(params["mean"])) / np.asarray(params["scale"])
                                replay = expit(z @ np.asarray(params["coef"]) + params["intercept"])
                                saved = auxiliary[key]
                                np.testing.assert_allclose(replay, saved, rtol=0.0, atol=1e-12)
                                dest[arm] = saved
                                checks["adapter_replays"] += 1
                        assert abs(ap_reference(y[choose], activity[arm][choose]) - order[best]) < 1e-12
                        checks["candidate_values_used"] += len(order)
                        checks["selected_activity_points_replayed"] += 1
                    summaries = {}
                    for period, use in (("q7_to_q12", held & (q >= 7) & (q <= 12)),
                                        ("q13_to_q17", held & (q >= 13) & (q <= 17))):
                        keep = use & allowed
                        truth = onset[keep]
                        short = {name: p[keep] for name, p in warnings.items()}
                        cap, same = equal_false_alarms(truth, short)
                        for arm, m in same.items():
                            cut = m["threshold_inclusive"]
                            flagged = short[arm] >= cut if cut is not None else np.zeros_like(truth)
                            assert int((flagged & truth).sum()) == m["tp"] and int((flagged & ~truth).sum()) == cap
                        limits = {}
                        for rule, floor in (("max_1pct_false_alarms", None), ("max_1pct_false_alarms_and_precision_45pct", (45, 100))):
                            limits[rule] = {name: operating_point(onset, p, keep.astype(np.int8), (choose & allowed) | keep, floor)
                                            for name, p in warnings.items()}
                            for arm, v in limits[rule].items():
                                m = v["evaluation"]
                                cut = m["threshold_inclusive"]
                                flagged = short[arm] >= cut if cut is not None else np.zeros_like(truth)
                                assert int((flagged & truth).sum()) == m["tp"] and int((flagged & ~truth).sum()) == m["fp"]
                        scores = {name: p[use] for name, p in activity.items()}
                        band = bootstrap(y[use], scores, star[use])["flare_matched"]
                        late = rematched_bootstrap([(short[ARMS[0]], short[ARMS[1]])], star[keep], truth, {"onsets": truth})
                        summaries[period] = {"natural_activity_ap48": {name: ap_reference(y[use], p) for name, p in scores.items()},
                                             "activity_hiflare_gain_ci95": band, "confirmed_onsets": int(truth.sum()),
                                             "same_false_alarms": cap, "same_false_alarm_points": same,
                                             "preselected_thresholds": limits,
                                             "onset_recall_hiflare_gain_ci95": late["individual_minus_ordinary_recall_ci95"]["onsets"]}
                        checks["held_ap_scores"] += len(scores) + len(short)
                        checks["alert_counts"] += len(same) + sum(len(v) for v in limits.values())
                    by_method[method] = {"epochs": chosen, "periods": summaries}
                results[side][str(fraction)] = by_method
    return {"status": "PASS", "test_opened": False, "selection_sha256": sha(selection), "protocol_sha256": sha(plan),
            "scores_sha256": sha(raw), "adapted_scores_sha256": sha(adapted), "transforms_sha256": sha(transformed),
            "checks": checks, "results": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--out", type=Path, help="write the replay to a new JSON outside the frozen input archive")
    args = cli.parse_args()
    folder = args.evidence.resolve(strict=True)
    folder.relative_to(ROOT / "B/incoming/PASP-scale-v1")
    with threadpool_limits(limits=2):
        result = run(folder)
    write_json(args.out or folder / "recount.json", result)
