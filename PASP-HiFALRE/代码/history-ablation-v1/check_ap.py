"""Recount matched full-data validation scores after masking one historical input."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "PASP-HiFALRE" / "\u8bc1\u636e"))
from audit_precision import score_curve


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(arm, baseline, validation, epochs=1, annotations=None, bootstrap_ap=False):
    reference, masked = (read(folder / "run.json") for folder in (baseline, arm))
    expected, identity = reference["identity"], masked["identity"]
    assert not (reference["test_opened"] or masked["test_opened"])
    for name in ("data_contract_sha256", "arm", "fraction", "seed", "initialization_sha256", "parameters",
                 "precision", "batch", "training_windows", "steps_per_epoch", "full_validation_windows",
                 "recipe", "warmup_updates", "lr", "label_smoothing", "heads"):
        assert expected[name] == identity[name], name
    design = identity["additional_protocol"]
    key = design["masked_input"]
    assert key in ("h", "a") and masked["readiness"]["masked_input"] == key
    assert masked["readiness"]["masked_input_is_zero"]
    assert masked["readiness"]["other_history_light_curve_and_labels_identical"]
    assert reference["updates"] >= 3000 and masked["updates"] >= 3000
    assert reference["epochs_done"] >= epochs and masked["epochs_done"] >= epochs
    if epochs == 3:
        assert design["target_epochs"] == masked["epochs_done"] == 3 and masked["status"] == "BUDGET_COMPLETE"
    rows = np.load(validation, allow_pickle=False)
    assert np.array_equal(rows, np.arange(210506))
    metrics = {}
    points = [(3000, 192000)]
    points += [(27349 * e, 1750297 * e) for e in range(1, epochs + 1)]
    for step, presentations in points:
        labels, final_scores = {}, {}
        checkpoint = f"validation_{step}.npz"
        entries = [next(v for v in record["validation"] if v["step"] == step) for record in (reference, masked)]
        assert all(entry["presentations"] == presentations for entry in entries)
        with np.load(baseline / checkpoint, allow_pickle=False) as left, np.load(arm / checkpoint, allow_pickle=False) as right:
            np.testing.assert_array_equal(left["rows"], rows)
            np.testing.assert_array_equal(right["rows"], rows)
            metrics[str(presentations)] = {}
            for h in (48, 480):
                y = left[f"y{h}"]
                labels[h] = y
                np.testing.assert_array_equal(y, right[f"y{h}"])
                assert len(y) == len(rows) and np.isin(y, (0, 1)).all()
                pair = []
                for scores, measured in zip((left, right), entries):
                    p = scores[f"p{h}"]
                    assert p.shape == y.shape and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
                    _, tp, fp = score_curve(y, p)
                    ap = float(np.diff(np.r_[0, tp]) @ (tp / (tp + fp)) / y.sum())
                    assert abs(ap - measured[f"AP{h}"]) < 1e-11
                    pair.append(ap)
                metrics[str(presentations)][f"AP{h}"] = {
                    "hiflare": pair[0], "masked": pair[1], "difference": pair[0] - pair[1],
                }
                if annotations is not None and step == points[-1][0]:
                    final_scores[h] = {"hiflare": left[f"p{h}"], f"masked_{key}": right[f"p{h}"]}
    report = {"status": "PASS", "test_opened": False, "masked_input": key, "seed": identity["seed"],
              "last_checkpoint_updates": points[-1][0], "last_checkpoint_completes_epoch": bool(epochs),
              "validation_windows": len(rows), "recounted_ap": 4 * len(points), "results": metrics}
    if annotations is not None:
        sys.path.insert(0, str(ROOT / "PASP-HiFALRE" / "\u4ee3\u7801" / "shape48"))
        from verify_full_rise import compare_scores, load_onset_geometry, summarize

        guide = read(annotations / "mapping.json")
        assert guide["frozen_contract_sha256"] == expected["data_contract_sha256"]
        geom = load_onset_geometry(annotations)
        report["last_epoch_onsets"] = compare_scores(geom["star"], geom, labels, final_scores,
                                                     physical_arm="hiflare", exact_budget=True)
        complete = geom["quiet_origin"] & (geom["observed_prefix"] >= 48)
        symmetric = {**geom, "quiet_origin": complete}
        report["confirmed_quiet_onset_complete_coverage"] = compare_scores(
            geom["star"], symmetric, {48: labels[48]}, {48: final_scores[48]},
            physical_arm="hiflare", exact_budget=True, report_quiet_fpr_at_calibration=True)["quiet_origin_48"]
        cohorts = {"without_known_active_origins": ~geom["active_origin"],
                   "quiet_origin_activity": geom["quiet_origin"]}
        report["last_epoch_activity_by_origin"] = {
            str(h): {name: {"windows": int(keep.sum()), "positives": int(y[keep].sum()),
                            "AP": {arm: summarize(y[keep], p[keep], None)["ap"]
                                   for arm, p in final_scores[h].items()}}
                     for name, keep in cohorts.items()}
            for h, y in labels.items()
        }
        if bootstrap_ap:
            sys.path.insert(0, str(ROOT / "B/code/pasp-scale-v1"))
            from verify_author_draws import bootstrap

            confirmed = geom["quiet_origin"] & (geom["event"] > 0) & (geom["event"] <= 48)
            quiet = geom["quiet_origin"] & (labels[48] == 0) & ((geom["event"] > 48) | (geom["censor"] >= 48))
            comparisons = ((48, "full_activity", np.ones(len(rows), bool)),
                           (48, "activity_without_active_origins", ~geom["active_origin"]),
                           (48, "confirmed_quiet_onset", confirmed | quiet),
                           (48, "confirmed_quiet_onset_complete_coverage", complete & (confirmed | quiet)),
                           (480, "full_activity", np.ones(len(rows), bool)))
            report["last_epoch_ap_difference_ci95_by_star"] = {
                f"{h}_{name}": bootstrap(labels[h][keep], {arm: score[keep] for arm, score in final_scores[h].items()},
                                         geom["star"][keep])
                for h, name, keep in comparisons
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arm", "baseline", "validation"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--epochs", type=int, choices=(0, 1, 2, 3), default=1,
                        help="Use zero to verify only the common 3,000-update snapshot.")
    parser.add_argument("--native-annotations", type=Path)
    parser.add_argument("--bootstrap-ap", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_ap and args.native_annotations is None:
        parser.error("--bootstrap-ap requires --native-annotations")
    print(json.dumps(check(args.arm, args.baseline, args.validation, args.epochs, args.native_annotations,
                           args.bootstrap_ap),
                     indent=2, allow_nan=False))
