"""Verify the three 25% scores at 437,574 presentations and compare by star."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare import sha
from verify import read
from verify_flare_extension import check_scores


def bootstrap(y, by_model, kids):
    names, codes = np.unique(kids, return_inverse=True)
    assert len(names) >= 2 and "hiflare" in by_model
    curves = {}
    for model, score in by_model.items():
        order = np.argsort(-score, kind="stable")
        ranked = score[order]
        ties = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
        curves[model] = codes[order], y[order], ties
    rng = np.random.default_rng(42)
    draws = {model: [] for model in by_model if model != "hiflare"}
    for _ in range(600):
        frequencies = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))
        values = {}
        for model, (groups, outcomes, ties) in curves.items():
            weights = frequencies[groups]
            all_count = np.cumsum(weights)[ties]
            true_count = np.cumsum(weights * outcomes)[ties]
            precision = np.divide(true_count, all_count, where=all_count > 0,
                                  out=np.zeros(len(ties), dtype=float))
            values[model] = float(np.diff(np.r_[0, true_count]) @ precision / true_count[-1])
        for control, difference in draws.items():
            difference.append(values["hiflare"] - values[control])
    return {model: np.quantile(values, [.025, .975]).tolist() for model, values in draws.items()}


def verify(evidence, matched_pack, validation_kids):
    contract = matched_pack / "data/data_contract.json"
    policy = read(contract)
    schedule, state = (read(evidence / name) for name in ("schedule.json", "run.json"))
    assert policy["status"] == "PASS" and state["status"] == "COMPLETE"
    assert not (policy["test_opened"] or schedule["test_opened"] or state["test_opened"])
    assert all(state[k] == value for k, value in schedule.items())
    assert schedule["data_contract_sha256"] == sha(contract)
    assert state["arm"] == "flare_author" and state["lr"] == 1e-5 and state["label_smoothing"] == .1
    assert state["seed"] == 42 and state["batch"] == 128 and state["start_updates"] == 1500
    assert state["updates"] == state["target_updates"] == 3420 and state["checkpoint"]["bytes"] > 0
    path = evidence / "schedule.npz"
    assert sha(path) == state["schedule_sha256"]
    with np.load(path, allow_pickle=False) as saved:
        order, ends = saved["rows"], saved["batch_ends"]
    expected_ends = [0]
    for start, count in ((0, 200000), (200000, 200000), (400000, 37574)):
        expected_ends.extend(range(start + 128, start + count, 128))
        expected_ends.append(start + count)
    np.testing.assert_array_equal(ends, expected_ends)
    assert ends[1500] == 192000 and ends[-1] == len(order) == state["presentations"] == 437574
    assert len(np.unique(order)) == state["unique_rows"]
    old = matched_pack / "flare_author-192k/train_presentations.npy"
    np.testing.assert_array_equal(order[:192000], np.load(old, allow_pickle=False))
    old_hash = next(line.split()[0] for line in (matched_pack / "checkpoints.sha256").read_text().splitlines()
                    if "flare-author-" in line)
    assert old_hash == state["checkpoint_sha256"]
    subset = np.load(matched_pack / "data/train25.npy", allow_pickle=False)
    labels = np.load(matched_pack / "data/train25_y48.npy", allow_pickle=False)
    order_by_id = np.argsort(subset)
    indices = order_by_id[np.searchsorted(subset[order_by_id], order)]
    np.testing.assert_array_equal(subset[indices], order)
    assert int(labels[indices].sum()) == state["positive_presentations"]
    validation = np.load(matched_pack / "data/val_full.npy", allow_pickle=False)
    assert len(validation) == state["validation_rows"] == 210506
    with np.load(matched_pack / "hiflare-25-s42/validation_6838.npz", allow_pickle=False) as saved:
        y48 = saved["y48"]
    assert y48.sum() == policy["validation"]["full"]["positive"]["48"]
    by_model = {"flare_author": check_scores(evidence, 3420, validation, y48, state)}
    for name in ("hiflare", "flare_matched"):
        folder = matched_pack / f"{name}-25-s42"
        record = read(folder / "run.json")
        assert not record["test_opened"] and record["identity"]["data_contract_sha256"] == sha(contract)
        by_model[name] = check_scores(folder, 6838, validation, y48, record["validation"][-1])
    scores = {name: pair[0] for name, pair in by_model.items()}
    kids = np.load(validation_kids, allow_pickle=False)
    assert kids.shape == validation.shape
    return {"status": "PASS", "test_opened": False, "seed": 42, "presentations": len(order),
            "validation_rows": len(validation), "author_positive": state["positive_presentations"],
            "author_unique": state["unique_rows"], "AP48": scores,
            "hiflare_minus_flare_AP48_ci95_by_star": bootstrap(y48, {k: v[1] for k, v in by_model.items()}, kids)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("matched_pack", type=Path)
    parser.add_argument("validation_kids", type=Path)
    opts = parser.parse_args()
    print(json.dumps(verify(opts.evidence, opts.matched_pack, opts.validation_kids), indent=2, allow_nan=False))
