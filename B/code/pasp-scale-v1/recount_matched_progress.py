"""Recount validation checkpoints matched by fraction and steps without opening the test."""

import argparse
from pathlib import Path
import sys

import numpy as np

from freeze_convergence_baselines import ARMS
from prepare import sha, write_json
from verify import ap_reference, read
from verify_author_draws import bootstrap


BATCH = 64


def checked_checkpoint(folder, arm, seed, fraction, windows, updates, step, presentations, stamp, rows, known):
    record = read(folder / "run.json")
    identity = record["identity"]
    assert not record["test_opened"] and identity["data_contract_sha256"] == stamp
    assert identity["arm"] == arm and identity["fraction"] == str(fraction) and identity["seed"] == seed
    assert identity["batch"] == BATCH and identity["training_windows"] == windows
    assert identity["steps_per_epoch"] == updates and identity["full_validation_windows"] == len(rows)
    entry = next(v for v in record["validation"] if v["step"] == step)
    assert entry["presentations"] == presentations and entry["epoch_end"] == (step % updates == 0)
    file = folder / f"validation_{step}.npz"
    results, p48 = {}, None
    with np.load(file, allow_pickle=False) as source:
        np.testing.assert_array_equal(source["rows"], rows)
        for h in identity["heads"]:
            y, p = source[f"y{h}"], source[f"p{h}"]
            assert y.shape == p.shape == rows.shape and np.isin(y, (0, 1)).all()
            assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            np.testing.assert_array_equal(y, known.setdefault(h, y))
            ap = ap_reference(y, p)
            assert abs(ap - entry[f"AP{h}"]) < 1e-11
            results[str(h)] = ap
            if h == 48:
                p48 = p
    assert p48 is not None
    return p48, {"activity_ap": results, "checkpoint_scores_sha256": sha(file),
                 "best_completed_epoch": record["best"]["epoch"],
                 "best_completed_activity_ap48": record["best"]["AP48"]}


def verify(pack, annotations, epochs, seeds, fraction=100):
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "PASP-HiFALRE" / "\u4ee3\u7801" / "shape48"))
    from verify_full_rise import compare_scores, load_onset_geometry

    contract = pack / "data/data_contract.json"
    data, stamp = read(contract), sha(contract)
    assert data["status"] == "PASS" and not data["test_opened"]
    windows = data["training"][str(fraction)]["rows"]
    steps = (windows + BATCH - 1) // BATCH
    validation = pack / "data/val_full.npy"
    assert sha(validation) == data["validation"]["full"]["sha256"]
    rows = np.load(validation, allow_pickle=False)
    np.testing.assert_array_equal(rows, np.arange(210506))
    assert read(annotations / "mapping.json")["frozen_contract_sha256"] == stamp
    geometry = load_onset_geometry(annotations)
    np.testing.assert_array_equal(geometry["formal_rows"], rows)
    stars = geometry["star"]
    assert len(np.unique(stars)) == 342
    covered = {**geometry, "quiet_origin": geometry["quiet_origin"] & (geometry["observed_prefix"] >= 48)}
    cases = [(pack / "curve", 42, e * steps, e * windows) for e in epochs]
    cases += [(pack / "endpoints", s, n, count) for s in seeds for n, count in ((3000, 192000), (steps, windows))]
    out, labels = {}, {}
    for run, seed, step, count in cases:
        details, scores = {}, {}
        for arm in ARMS:
            scores[arm], details[arm] = checked_checkpoint(
                run / f"{arm}-{fraction}-s{seed}", arm, seed, fraction, windows, steps, step, count, stamp, rows, labels)
        dichotomy = compare_scores(stars, covered, {48: labels[48]}, {48: scores}, physical_arm="hiflare",
                                   exact_budget=True, report_quiet_fpr_at_calibration=True)
        interval = bootstrap(labels[48], scores, stars)["flare_matched"]
        out[f"seed{seed}_{step}"] = {
            "seed": seed, "updates": step, "presentations": count, "arms": details,
            "activity_ap48_hiflare_minus_flare_ci95_by_star": interval,
            "matched_coverage_onsets": dichotomy["quiet_origin_48"],
        }
    return {"status": "PASS", "test_opened": False, "data_contract_sha256": stamp,
            "training_fraction": fraction, "training_windows": windows, "steps_per_epoch": steps,
            "validation_windows": len(rows), "cases": out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "annotations", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--epochs", type=int, nargs="*", default=[])
    parser.add_argument("--seeds", type=int, choices=(43, 44), nargs="*", default=[])
    parser.add_argument("--fraction", type=int, choices=(25, 50, 75, 100), default=100)
    args = parser.parse_args()
    if not (args.epochs or args.seeds):
        parser.error("Specify completed full-data epochs and/or repeated endpoint seeds")
    root = Path(__file__).resolve().parents[3]
    output = args.output.resolve()
    output.relative_to(root / "B/incoming/PASP-scale-v1")
    write_json(output, verify(args.pack, args.annotations, args.epochs, args.seeds, args.fraction))
