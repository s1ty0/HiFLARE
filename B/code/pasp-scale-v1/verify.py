"""Check the frozen input rows and independently recount the three pilot curves."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare import sha


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ap_reference(y, p):
    order = np.argsort(p)[::-1]
    ranked = p[order]
    last = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
    correct = np.cumsum(y[order], dtype=np.int64)[last]
    return float(np.sum(np.diff(np.r_[0, correct]) * (correct / (last + 1))) / correct[-1])


def verify(evidence):
    assert (evidence / "pilot_exit.txt").read_text().strip() == "0"
    source = evidence / "data"
    contract_file = source / "data_contract.json"
    contract = read(contract_file)
    assert contract["status"] == "PASS" and contract["test_opened"] is False
    assert [contract["training"][str(k)]["rows"] for k in (25, 50, 75, 100)] == [
        437574, 875148, 1312722, 1750297]
    assert sha(source / "train25.npy") == contract["training"]["25"]["sha256"]
    assert sha(source / "val_pilot.npy") == contract["validation"]["pilot"]["sha256"]
    train = np.load(source / "train25.npy", allow_pickle=False)
    validation = np.load(source / "val_pilot.npy", allow_pickle=False)
    common_order = np.random.RandomState(42).permutation(train)[:19200]
    reference = {}
    results = {}
    states = {}
    n_scores = 0
    for arm in ("flare_author", "flare_matched", "hiflare"):
        base = evidence / arm
        state = read(base / "run.json")
        states[arm] = state
        assert state["status"] == "COMPLETE" and state["test_opened"] is False
        assert state["data_contract_sha256"] == sha(contract_file)
        assert state["updates"] == state["target_updates"] == (150 if arm == "flare_author" else 300)
        assert state["presentation_budget"] == 19200
        assert state["training_order_sha256"] == sha(base / "train_presentations.npy")
        seen = np.load(base / "train_presentations.npy", allow_pickle=False)
        assert len(seen) == 19200 and np.isin(seen, train).all()
        assert state["unique_rows"] == len(np.unique(seen))
        if arm == "flare_author":
            assert state["unique_rows"] < len(seen) and .45 < state["positive_presentations"] / len(seen) < .55
        else:
            assert np.array_equal(seen, common_order)
        if arm == "hiflare":
            assert state["readiness"]["history_features"] == 5 and state["horizons"] == [48, 480]
        else:
            assert state["readiness"]["future_label_mutation_max_error"] == 0
            assert state["readiness"]["in_window_record_mutation_max_error"] > 0
        checked = []
        assert [entry["presentations"] for entry in state["curve"]] == [0, 9600, 19200]
        for entry in state["curve"]:
            step = entry["updates"]
            result = dict(entry)
            with np.load(base / f"validation_{step}.npz", allow_pickle=False) as data:
                assert np.array_equal(data["rows"], validation)
                for h in state["horizons"]:
                    y, p = data[f"y{h}"], data[f"p{h}"]
                    assert len(y) == len(p) == 20000
                    assert np.isin(y, (0, 1)).all() and np.isfinite(p).all()
                    assert int(y.sum()) == contract["validation"]["pilot"]["positive"][str(h)]
                    assert np.array_equal(y, reference.setdefault(h, y))
                    value = ap_reference(y, p)
                    assert abs(value - entry[f"AP{h}"]) < 1e-11
                    result[f"AP{h}"] = value
                    n_scores += 1
            checked.append(result)
        results[arm] = {
            "updates": state["updates"], "positive_presentations": state["positive_presentations"],
            "unique_rows": state["unique_rows"], "parameters": state["parameters"],
            "gpu": state["visible_gpu"], "peak_allocated_bytes": state["peak_allocated_bytes"],
            "curve": checked,
        }
    assert states["flare_author"]["initialization_sha256"] == states["flare_matched"]["initialization_sha256"]
    assert results["flare_matched"]["positive_presentations"] == results["hiflare"]["positive_presentations"]
    return {"status": "PASS", "recounted_metrics": n_scores, "scope": "technical pilot only",
            "test_opened": False, "validation_rows": len(validation), "arms": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.evidence.resolve(strict=True)), indent=2, allow_nan=False))
