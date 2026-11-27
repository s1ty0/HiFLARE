"""Explicit paired comparisons, with star-resampled percentile intervals."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from .common import metrics, read_json, write_json


def paired_ap(y, p_a, p_b, kid, n_boot, seed):
    _, group = np.unique(kid.astype(str), return_inverse=True)
    n = int(group.max())+1
    rng = np.random.RandomState(seed)
    values = []
    for _ in range(n_boot):
        # Sampling whole stars with replacement; weights reproduce their duplicated rows.
        multiplicity = np.bincount(rng.randint(0, n, size=n), minlength=n)
        weights = multiplicity[group]
        if not np.any(weights[y == 1]) or not np.any(weights[y == 0]):
            continue
        values.append(float(average_precision_score(y, p_a, sample_weight=weights)-
                            average_precision_score(y, p_b, sample_weight=weights)))
    point = float(average_precision_score(y, p_a)-average_precision_score(y, p_b))
    if not values:
        raise ValueError("No valid bootstrap draws")
    return {"delta_a_minus_b": point, "ci95": np.percentile(values, [2.5, 97.5]).tolist(),
            "valid_boot": len(values), "skipped_boot": n_boot-len(values), "n_stars": n}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True, help="Run directory; contrast is A minus B")
    p.add_argument("--b", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=0, help="0 = point estimates only; validation pilot")
    p.add_argument("--seed", type=int, default=90210)
    args = p.parse_args()
    runs = [Path(args.a).resolve(), Path(args.b).resolve()]
    metadata = [read_json(r / "run.json") for r in runs]
    with np.load(runs[0] / "predictions" / (args.split+".npz")) as f:
        a = {k: f[k] for k in f.files}
    with np.load(runs[1] / "predictions" / (args.split+".npz")) as f:
        b = {k: f[k] for k in f.files}
    for k in ("rows", "kid", "y48", "y480"):
        if not np.array_equal(a[k], b[k]):
            raise ValueError("Paired cohorts differ: "+k)
    for key in ("task", "n_total", "n_used", "rows_sha256"):
        if metadata[0]["train_identity"][key] != metadata[1]["train_identity"][key]:
            raise ValueError("Training cohort differs: "+key)
    if metadata[0]["train_identity"].get("label_sha256") != metadata[1]["train_identity"].get("label_sha256"):
        raise ValueError("Training labels differ")
    if metadata[0]["source_manifest"] != metadata[1]["source_manifest"]:
        raise ValueError("Source snapshots differ; reconstruct matched comparisons")
    fa, fb = [m["train_identity"]["file_metadata"] for m in metadata]
    for filename in set(fa) & set(fb):
        if fa[filename] != fb[filename]:
            raise ValueError("Shared training source metadata differs: "+filename)
    cfg_a, cfg_b = metadata[0]["config"], metadata[1]["config"]
    if cfg_a["seed"] != cfg_b["seed"]:
        raise ValueError("Pair within the same seed; report training variability separately")
    result = {"a": metadata[0]["run_id"], "b": metadata[1]["run_id"], "split": args.split,
              "is_smoke": any(m["is_smoke"] for m in metadata),
              "config_differences": {k: [cfg_a.get(k), cfg_b.get(k)] for k in cfg_a if cfg_a.get(k) != cfg_b.get(k)},
              "bootstrap_note": "Star-resampled window AP; not equal-star AP, not a CI for training-seed uncertainty.",
              "horizons": {}}
    for h in (48, 480):
        y, pa, pb = a["y%d" % h], a["p%d" % h], b["p%d" % h]
        ma, mb = metrics(y, pa), metrics(y, pb)
        contrast = None
        if ma["ap"] is not None:
            contrast = {"delta_a_minus_b": ma["ap"]-mb["ap"]}
            if args.n_boot:
                contrast = paired_ap(y, pa, pb, a["kid"], args.n_boot, args.seed)
        result["horizons"][str(h)] = {"a": ma, "b": mb, "contrast": contrast}
    write_json(args.out, result, exclusive=True)
    print(__import__("json").dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
