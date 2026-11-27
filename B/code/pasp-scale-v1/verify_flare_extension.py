"""Verify the extended FLARE pilot and its replay of the frozen short pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare import sha
from verify import ap_reference, read


PRESENTATIONS = (0, 19200, 38400, 57600, 76800)


def check_scores(base, checkpoint, validation, labels, entry):
    with np.load(base / f"validation_{checkpoint}.npz", allow_pickle=False) as data:
        assert np.array_equal(data["rows"], validation)
        y, p = data["y48"], data["p48"]
        assert np.array_equal(y, labels)
        assert len(p) == len(y) and np.isfinite(p).all() and np.all((0 <= p) & (p <= 1))
        ap = ap_reference(y, p)
        assert abs(ap - entry["AP48"]) < 1e-11
        return ap, p


def verify(evidence, short):
    assert (evidence / "pilot_exit.txt").read_text().strip() == "0"
    contract = evidence / "data/data_contract.json"
    assert sha(contract) == sha(short / "data/data_contract.json")
    policy = read(contract)
    assert policy["status"] == "PASS" and policy["test_opened"] is False
    subset_path = evidence / "data/train25.npy"
    val_path = evidence / "data/val_pilot.npy"
    assert sha(subset_path) == policy["training"]["25"]["sha256"]
    assert sha(val_path) == policy["validation"]["pilot"]["sha256"]
    training = np.load(subset_path, allow_pickle=False)
    validation = np.load(val_path, allow_pickle=False)
    with np.load(short / "flare_author/validation_0.npz", allow_pickle=False) as data:
        assert np.array_equal(data["rows"], validation)
        labels = data["y48"]
    assert np.isin(labels, (0, 1)).all() and len(labels) == 20000 and labels.sum() == 1232
    saved = read(evidence / "server_checkpoints.json")
    scores = {}
    for arm, batch, lr, warm in (("flare_author", 128, 1e-5, 0), ("flare_matched", 64, 1e-4, 15)):
        base, short_base = evidence / arm, short / arm
        state, previous = read(base / "run.json"), read(short_base / "run.json")
        assert state["status"] == "COMPLETE" and state["profile"] == "flare_extension"
        assert state["arm"] == arm and state["seed"] == previous["seed"] == 42
        assert state["test_opened"] is previous["test_opened"] is False
        assert state["initialization_sha256"] == previous["initialization_sha256"]
        assert state["parameters"] == previous["parameters"]
        assert state["lr"] == lr and state["batch"] == batch and state["warmup_updates"] == warm
        assert state["label_smoothing"] == previous["label_smoothing"] == 0.1
        assert state["data_contract_sha256"] == sha(contract)
        assert state["presentation_budget"] == PRESENTATIONS[-1]
        assert state["updates"] == state["target_updates"] == PRESENTATIONS[-1] // batch
        assert state["readiness"]["future_label_mutation_max_error"] == 0
        assert state["readiness"]["in_window_record_mutation_max_error"] > 0
        order_path = base / "train_presentations.npy"
        assert sha(order_path) == state["training_order_sha256"]
        sampled = np.load(order_path, allow_pickle=False)
        earlier = np.load(short_base / "train_presentations.npy", allow_pickle=False)
        assert len(sampled) == PRESENTATIONS[-1] and np.isin(sampled, training).all()
        assert np.array_equal(sampled[:19200], earlier)
        assert state["unique_rows"] == len(np.unique(sampled))
        if arm == "flare_author":
            assert state["unique_rows"] < len(sampled)
            assert .45 < state["positive_presentations"] / len(sampled) < .55
        else:
            assert np.array_equal(sampled, np.random.RandomState(42).permutation(training)[:len(sampled)])
        assert state["checkpoint"]["path"] == "last.pt"
        assert state["checkpoint"]["bytes"] == saved[arm]["bytes"] > 0
        assert len(saved[arm]["sha256"]) == 64
        assert [entry["presentations"] for entry in state["curve"]] == list(PRESENTATIONS)
        curve, replay = [], {}
        for entry in state["curve"]:
            checkpoint = entry["presentations"] // batch
            assert entry["updates"] == checkpoint
            ap, predictions = check_scores(base, checkpoint, validation, labels, entry)
            curve.append(dict(entry, AP48=ap))
            if entry["presentations"] in (0, 19200):
                original = next(v for v in previous["curve"] if v["updates"] == checkpoint)
                prior_ap, prior_p = check_scores(short_base, checkpoint, validation, labels, original)
                replay[str(entry["presentations"])] = {
                    "ap_change": ap - prior_ap,
                    "max_score_change": float(np.max(np.abs(predictions - prior_p))),
                    "scores_identical": bool(np.array_equal(predictions, prior_p)),
                }
        scores[arm] = {
            "updates": state["updates"], "unique_rows": state["unique_rows"],
            "positive_presentations": state["positive_presentations"],
            "training_and_mid_eval_seconds": state["training_and_mid_eval_seconds"],
            "peak_allocated_bytes": state["peak_allocated_bytes"],
            "gpu": state["visible_gpu"], "curve": curve, "replay": replay,
            "final_checkpoint": saved[arm],
        }
    return {"status": "PASS", "test_opened": False, "recounted_AP48": 10,
            "validation_rows": len(validation), "positive48": int(labels.sum()), "arms": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("short_pilot", type=Path)
    options = parser.parse_args()
    print(json.dumps(verify(options.evidence, options.short_pilot), indent=2, allow_nan=False))
