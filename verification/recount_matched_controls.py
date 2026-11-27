"""Verify matched inputs, budget and scores for the one-epoch model comparison."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from recount_reference_scores import read_json


def replay(root, archive=None):
    sys.path.insert(0, str(root / "B/code/pasp-scale-v1"))
    from prepare import sha
    from verify import ap_reference

    archive = archive or root / "evidence/matched-input-epoch1"
    path_for = {model: archive / model / "hiflare-25-s42" for model in ("DLinear", "PatchTST")}
    path_for["HiFLARE"] = archive / "hiflare-25-s42"
    geometry = root / "PASP-HiFALRE/证据/native-onset.TSHSeBnJ/evidence/result/native_validation_onsets.npz"
    with np.load(geometry, allow_pickle=False) as data:
        rows = data["formal_rows"]
        keep = ~data["active_origin"]
    fields = ("fraction", "seed", "data_contract_sha256", "precision", "batch", "training_windows",
              "steps_per_epoch", "full_validation_windows", "warmup_updates", "lr", "label_smoothing", "heads")
    reference_run = read_json(path_for["HiFLARE"] / "run.json")
    reference = reference_run["identity"]
    control_archive = path_for["HiFLARE"] / "validation_6838.npz"
    outcomes = {}
    reports = {}
    for name in ("HiFLARE", "DLinear", "PatchTST"):
        folder = path_for[name]
        run = read_json(folder / "run.json")
        identity = run["identity"]
        assert not run["test_opened"]
        assert {key: identity[key] for key in fields} == {key: reference[key] for key in fields}
        if name != "HiFLARE":
            assert run["status"] == "BUDGET_COMPLETE" and run["epochs_done"] == 1 and run["updates"] == 6838
            protocol = identity["additional_protocol"]
            assert protocol["architecture"] == name and not protocol["test_opened"]
            assert protocol["reference_epoch1_scores_sha256"] == sha(control_archive)
            assert protocol["reference_train_scale_sha256"] == reference["code_sha256"]["train_scale.py"]
            assert sha(archive / "code/matched_baselines.py") == protocol["adapter_sha256"]
        point = next(row for row in run["validation"] if row["step"] == 6838)
        assert point["epoch"] == 1 and point["epoch_end"] and point["presentations"] == 437574
        with np.load(folder / "validation_6838.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["rows"], rows)
            result = {"parameters": identity["parameters"], "score_sha256": sha(folder / "validation_6838.npz")}
            for span in (48, 480):
                y, p = data[f"y{span}"], data[f"p{span}"]
                np.testing.assert_array_equal(y, outcomes.setdefault(span, y))
                overall = ap_reference(y, p)
                np.testing.assert_allclose(overall, point[f"AP{span}"], rtol=0.0, atol=1e-12)
                result[f"activity_ap{span}"] = {"all": overall, "without_known_active_origins": ap_reference(y[keep], p[keep])}
            reports[name] = result
    return {"scope": "One matched epoch at 25 per cent training size on development stars",
            "test_opened": False, "seed": 42, "windows": 437574, "updates": 6838, "results": reports}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    cli.add_argument("--archive", type=Path)
    args = cli.parse_args()
    print(json.dumps(replay(args.root.resolve(), args.archive), indent=2, allow_nan=False))
