"""A stronger same-history reference, with no internal window-level validation split."""
import argparse
import json
from pathlib import Path
import re
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .common import PACKAGE_ROOT, digest, environment, metrics, read_json, source_manifest, write_json
from .data import Split, training_rows


def features(split, rows):
    h, a = split.history(rows)
    return np.concatenate([h.numpy(), a.numpy()], axis=1)


def export(directory, name, split, rows, models):
    x = features(split, rows)
    probs = {h: models[h].predict_proba(x)[:, 1].astype(np.float32) for h in (48, 480)}
    dest = directory / "predictions" / (name+".npz")
    if dest.exists():
        raise FileExistsError(dest)
    np.savez_compressed(dest, rows=rows, kid=split.kids(rows), y48=split.y[48][rows],
                        y480=split.y[480][rows], p48=probs[48], p480=probs[480])
    result = {str(h): metrics(split.y[h][rows], probs[h]) for h in (48, 480)}
    write_json(directory / "metrics" / (name+".json"), result, exclusive=True)
    write_json(directory / "metrics" / (name+"_identity.json"), split.identity(rows), exclusive=True)
    return result


def confirm(directory, metadata, selection):
    # Only reached after the shared nif.run selection/hash checks.
    models = joblib.load(directory / "best.joblib")
    cfg = metadata["config"]
    te = Split(Path(metadata["unified"]) / metadata["dataset"] / "test",
               cfg["label_task"], metadata["flags"], lightcurve=False)
    result = export(directory, "test", te, te.valid, models)
    write_json(directory / "test_evaluation.json", {"selection_sha256": digest(selection),
               "checkpoint_sha256": digest(directory / "best.joblib"), "completed_unix": time.time()}, exclusive=True)
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", required=True)
    p.add_argument("--unified")
    p.add_argument("--dataset", default="kepler")
    p.add_argument("--output-root", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--task", choices=["activity", "onset"], default="activity")
    p.add_argument("--flags")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", a.run_id):
        raise ValueError("Invalid run ID")
    root = Path(a.project_root).resolve()
    unified = Path(a.unified).resolve() if a.unified else root / "unified"
    out = Path(a.output_root).resolve() / "runs" / a.run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "predictions").mkdir()
    (out / "metrics").mkdir()
    cfg = read_json(PACKAGE_ROOT / "configs" / "base.json")
    cfg.update({"name": "H_GBDT", "arch": "history_gbdt", "aux": "none", "aux_weight": 0.,
                "label_task": a.task, "primary_horizon": 48 if a.task == "onset" else 480, "seed": a.seed,
                "tree_parameters": {"learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 31,
                                    "min_samples_leaf": 20, "l2_regularization": 0.1, "early_stopping": False}})
    status = {"stage": "train", "status": "STARTED", "is_smoke": False, "run_id": a.run_id,
              "config": cfg, "source_manifest": source_manifest(), "environment": environment(),
              "unified": str(unified), "dataset": a.dataset, "checkpoint_file": "best.joblib",
              "plm_path": None, "init_from": None, "flags": str(Path(a.flags).resolve()) if a.flags else None,
              "test_evaluated_during_training": False, "started_unix": time.time()}
    write_json(out / "config.json", cfg)
    write_json(out / "run.json", status)
    try:
        tr = Split(unified / a.dataset / "train", a.task, a.flags, lightcurve=False)
        va = Split(unified / a.dataset / "val", a.task, a.flags, lightcurve=False)
        subset = tr.directory / "sub_idx25.npy"
        rows = training_rows(tr, subset)
        status["train_identity"] = tr.identity(rows)
        status["val_identity"] = va.identity(va.valid)
        status["subset_sha256"] = digest(subset)
        np.save(out / "train_rows.npy", rows)
        x = features(tr, rows)
        models = {}
        for h in (48, 480):
            y = tr.y[h][rows]
            if len(np.unique(y)) != 2:
                raise ValueError("GBDT training needs both classes")
            models[h] = HistGradientBoostingClassifier(random_state=a.seed, **cfg["tree_parameters"]).fit(x, y)
        joblib.dump(models, out / "best.joblib")
        result = export(out, "val", va, va.valid, models)
        status.update({"status": "COMPLETE", "best_sha256": digest(out / "best.joblib"),
                       "elapsed_s": time.time()-status["started_unix"], "finished_unix": time.time()})
        write_json(out / "run.json", status)
        print(json.dumps(result, indent=2))
    except Exception as exc:
        status.update({"status": "FAILED", "error": repr(exc), "finished_unix": time.time()})
        write_json(out / "run.json", status)
        raise


if __name__ == "__main__":
    main()
