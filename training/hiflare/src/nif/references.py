"""Compare to raw history ranking or an explicitly supplied, already-audited score file."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import digest, read_json, write_json
from .data import Split
from .report import paired_ap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--reference-file", help="Full split row-order score vector, one horizon at a time")
    p.add_argument("--reference-name", default="raw_history_rate")
    p.add_argument("--horizon", type=int, choices=[48, 480], default=480)
    p.add_argument("--n-boot", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    directory = Path(a.run_dir).resolve()
    metadata = read_json(directory / "run.json")
    with np.load(directory / "predictions" / (a.split+".npz")) as f:
        predictions = {k: f[k] for k in f.files}
    if a.split == "test" and not (directory / "test_evaluation.json").exists():
        raise ValueError("References require the completed frozen test evaluation")
    split = Split(Path(metadata["unified"]) / metadata["dataset"] / a.split,
                  metadata["config"]["label_task"], metadata["flags"], lightcurve=False)
    rows = predictions["rows"]
    if not np.array_equal(predictions["y%d" % a.horizon], split.y[a.horizon][rows]):
        raise ValueError("Labels differ from the source split")
    if a.reference_file:
        raw = np.load(a.reference_file)
        if raw.ndim != 1 or len(raw) != split.n:
            raise ValueError("External score file is not a full row-order split vector")
        score = raw[rows]
        provenance = {"path": str(Path(a.reference_file).resolve()), "sha256": digest(a.reference_file),
                      "source_training_protocol_audited_by_this_script": False}
    else:
        score = split.N[rows]/np.maximum(split.T[rows], 1.)
        provenance = {"definition": "past_total / max(obs_span, 1 day)",
                      "intrinsic_rate_or_exposure_corrected": False}
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite reference scores")
    h = a.horizon
    y, model_score = predictions["y%d" % h], predictions["p%d" % h]
    if len(np.unique(y)) != 2:
        raise ValueError("Reference cohort needs both classes")
    result = {"run": metadata["run_id"], "split": a.split, "horizon": h,
              "reference": a.reference_name, "reference_provenance": provenance,
              "n": len(y), "prevalence": float(y.mean()),
              "model_ap": float(average_precision_score(y, model_score)),
              "reference_ap": float(average_precision_score(y, score)),
              "reference_auroc": float(roc_auc_score(y, score)),
              "note": "Reference is a ranking score; no Brier/log-loss claim for raw event rate."}
    if a.n_boot:
        result["contrast"] = paired_ap(y, model_score, score, predictions["kid"], a.n_boot, 90210)
    else:
        result["contrast"] = {"delta_a_minus_b": result["model_ap"]-result["reference_ap"]}
    write_json(a.out, result, exclusive=True)
    print(__import__("json").dumps(result, indent=2))


if __name__ == "__main__":
    main()
