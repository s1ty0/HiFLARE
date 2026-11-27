"""Replay the epoch-40 activity and onset ranking comparisons from archived scores."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(root):
    sys.path[:0] = [str(root / "B/code/pasp-scale-v1"), str(root / "PASP-HiFALRE/代码/shape48")]
    from prepare import sha
    from verify import ap_reference
    from verify_author_draws import bootstrap
    from verify_full_rise import load_onset_geometry

    incoming = root / "B/incoming/PASP-scale-v1"
    evidence = root / "PASP-HiFALRE/证据"
    geometry = load_onset_geometry(evidence / "native-onset.TSHSeBnJ/evidence/result")
    rows = geometry["formal_rows"]
    end = incoming / "nov26-main-epoch40-idlroido"
    expected = read_json(end / "four-fractions-epoch40.json")
    assert not expected["test_opened"] and len(rows) == expected["validation_windows"]

    with np.load(incoming / "nov26-best-common34-v1/selection-inputs.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["rows"], rows)
        np.testing.assert_array_equal(data["stars"], geometry["star"])
        activity = data["y48"]
        rate = data["activity_rate"][:, 0]

    scores = {"persistence": geometry["active_origin"].astype(float), "history_rate": rate}
    for model in ("flare_matched", "hiflare"):
        path = end / "100/evidence/curve" / (model + "-100-s42/validation_1093960.npz")
        assert sha(path) == expected["four_fractions"]["100"]["score_sha256"][model]
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["rows"], rows)
            np.testing.assert_array_equal(data["y48"], activity)
            scores[model] = data["p48"]
    assert all(np.isfinite(score).all() for score in scores.values())

    onset = (geometry["event"] >= 1) & (geometry["event"] <= 48)
    complete_quiet = geometry["quiet_origin"] & (geometry["observed_prefix"] >= 48)
    np.testing.assert_array_equal(onset[complete_quiet], activity[complete_quiet])

    cohorts = {
        "all_activity": (np.ones(len(rows), dtype=bool), activity),
        "without_known_active_origin": (~geometry["active_origin"], activity),
        "observed_quiet_origin_activity": (geometry["quiet_origin"], activity),
        "confirmed_onset_with_complete_coverage": (complete_quiet, onset.astype(int)),
    }
    results = {}
    for label, (keep, target) in cohorts.items():
        y = target[keep]
        subset_scores = {key: score[keep] for key, score in scores.items()}
        results[label] = {
            "windows": int(keep.sum()),
            "positive_windows": int(y.sum()),
            "prevalence": float(y.mean()),
            "ap": {key: ap_reference(y, score) for key, score in subset_scores.items()},
            "hiflare_minus_ci95_star_resamples": bootstrap(y, subset_scores, geometry["star"][keep]),
        }
    assert [results[key]["positive_windows"] for key in cohorts] == [12699, 11750, 11453, 7062]

    history = read_json(evidence / "onset-order-within-star-v1/report.json")
    ablations = {}
    for seed, block in history["three_epoch_history"].items():
        ablations[seed] = {}
        for arm, details in block["archived_scores"].items():
            path = root / details["source"]
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["rows"], rows)
                np.testing.assert_array_equal(data["y48"], activity)
                ablations[seed][arm] = {
                    "activity_ap48": ap_reference(data["y48"], data["p48"]),
                    "activity_ap480": ap_reference(data["y480"], data["p480"]),
                    "covered_onset_ap48": ap_reference(onset[complete_quiet], data["p48"][complete_quiet]),
                }
    return {
        "protocol": "Kepler development validation, full training, epoch 40, seed 42",
        "test_opened": False,
        "non_informative_reference": "Constant score. AP equals positive-window prevalence.",
        "persistence_reference": "Catalogue shows an active cadence at the forecast origin.",
        "history_rate_reference": "First component of a, the log historical event rate, with no fitting.",
        "ap_uncertainty": "600 paired bootstrap draws of whole stars at fixed checkpoints.",
        "cohorts": results,
        "epoch3_training_ablations": ablations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        report = replay(args.root.resolve())
    print(json.dumps(report, indent=2, allow_nan=False))
