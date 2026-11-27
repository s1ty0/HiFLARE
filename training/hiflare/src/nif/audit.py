"""User-run protocol/source checks. Does not run inference or train a model."""
import argparse
from pathlib import Path

import numpy as np

from .common import PACKAGE_ROOT, array_digest, digest, environment, read_json, write_json
from .data import Split, training_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", required=True)
    p.add_argument("--unified")
    p.add_argument("--dataset", default="kepler")
    p.add_argument("--out", required=True)
    p.add_argument("--full-data-hash", action="store_true")
    a = p.parse_args()
    root = Path(a.project_root).resolve()
    unified = Path(a.unified).resolve() if a.unified else root / "unified"
    checks, reports, kids = [], {}, {}
    for split in ("train", "val", "test"):
        data = Split(unified / a.dataset / split)
        k = data.kids(np.arange(data.n))
        kids[split] = set(k.tolist())
        rows = training_rows(data, data.directory / "sub_idx25.npy") if split == "train" else data.valid
        reports[split] = data.identity(rows)
        reports[split]["stars"] = len(kids[split])
        reports[split]["kid_sha256"] = array_digest(k)
        reports[split]["horizons"] = {str(h): {"positive": int(data.y[h][rows].sum()),
                                                        "windows": len(rows),
                                                        "prevalence": float(data.y[h][rows].mean())} for h in (48, 480)}
        checks.append({"check": split+" label nesting", "ok": bool((data.y[48] <= data.y[480]).all())})
        # Inspect a bounded set for channel/mask interface; this is not a full corruption scan.
        sample = np.linspace(0, data.n-1, min(64, data.n)).astype(np.int64)
        data.batch(sample, "cpu")
        checks.append({"check": split+" sampled channel interface", "ok": True, "sampled_rows": len(sample)})
        checks.append({"check": split+" expected star count", "ok": len(kids[split]) == {"train": 2736, "val": 342, "test": 342}[split]})
        if a.full_data_hash:
            reports[split]["full_sha256"] = {f.name: digest(f) for f in sorted(data.directory.iterdir())
                                                       if f.is_file() and f.suffix in (".npy", ".npz")}
            reports[split]["large_files_fully_hashed"] = True
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        checks.append({"check": "%s/%s star disjoint" % (x, y), "ok": not bool(kids[x] & kids[y])})
    snapshots = read_json(PACKAGE_ROOT / "provenance" / "code_sources.json")
    for entry in snapshots:
        copied = PACKAGE_ROOT / entry["snapshot"]
        checks.append({"check": "vendor hash: "+entry["snapshot"], "ok": digest(copied) == entry["sha256"]})
        original = root / entry["source"]
        same_raw = original.exists() and digest(original) == entry["sha256"]
        same_text = original.exists() and original.read_text(encoding="utf-8-sig").replace("\r\n", "\n") == copied.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
        checks.append({"check": "A100 original/local source match: "+entry["source"],
                       "ok": same_raw or same_text,
                       "match_kind": "raw SHA256" if same_raw else "same text/newline normalization" if same_text else "different"})
    result = {"environment": environment(), "unified": str(unified), "splits": reports,
              "checks": checks, "passed": all(c["ok"] for c in checks),
              "scope": "No model inference; bounded channel sample; whole star/label/subset checks",
              "physical_flux_units_audited": False, "exposure_duration_audited": False,
              "catalog_detection_latency_audited": False}
    write_json(a.out, result, exclusive=True)
    for c in checks:
        print(("OK " if c["ok"] else "FAIL ")+c["check"], flush=True)
    if not result["passed"]:
        raise SystemExit("Audit failed. Return the report; do not rebuild/overwrite the original dataset automatically.")


if __name__ == "__main__":
    main()
