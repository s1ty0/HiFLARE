"""Audit the paired convergence runs and freeze their validation-selected checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare import sha
from verify import ap_reference, read


ARMS = ("flare_matched", "hiflare")
RULE = {"allow_after_epoch": 40, "patience": 10, "maximum_epoch": 80}


def in_project(root, path):
    path = path.resolve(strict=True)
    path.relative_to(root)
    return path


def validation_metrics(y, p):
    rank = np.argsort(-p, kind="stable")
    sorted_scores = p[rank]
    end = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    true_alerts = np.cumsum(y[rank], dtype=np.int64)[end]
    false_alerts = end + 1 - true_alerts
    f1 = 2. * true_alerts / (end + 1 + y.sum())
    at = int(np.argmax(f1))
    return {
        "AP": ap_reference(y, p), "f1_threshold": float(sorted_scores[end[at]]), "f1_on_validation": float(f1[at]),
        "true_alerts_on_validation": int(true_alerts[at]), "false_alerts_on_validation": int(false_alerts[at]),
    }


def stop_status(state):
    points = [entry for entry in state["validation"] if entry["epoch_end"]]
    complete = state["epochs_done"]
    assert [p["epoch"] for p in points] == list(range(1, complete + 1))
    assert points and complete <= RULE["maximum_epoch"]
    best = max(points, key=lambda point: point["AP48"])
    first40 = max((p for p in points if p["epoch"] <= 40), key=lambda point: point["AP48"])
    for selected, recorded in ((best, state["best"]), (first40, state["best_through_40"])):
        assert all(recorded[k] == v for k, v in selected.items())
        checkpoint = "best_through_40.pt" if selected["epoch"] <= 40 else "best_after_40.pt"
        assert recorded["checkpoint"] == checkpoint
    must_stop = complete - max(40, best["epoch"]) >= RULE["patience"]
    ended = (
        (state["status"] == "EARLY_STOPPED" and must_stop) or
        (state["status"] == "BUDGET_COMPLETE" and (complete == RULE["maximum_epoch"]) and not must_stop)
    )
    if ended:
        assert state["updates"] == points[-1]["step"] and state["cursor"] == 0
    return ended


def audit(root, scale, lock_for_test):
    f = in_project(root, scale / "data/data_contract.json")
    data, stamp = read(f), sha(f)
    assert data["status"] == "PASS" and not data["test_opened"]
    v = in_project(root, scale / "data/val_full.npy")
    assert sha(v) == data["validation"]["full"]["sha256"]
    val = np.load(v, allow_pickle=False)
    assert np.array_equal(val, np.arange(len(val)))
    expected = data["validation"]["full"]["positive"]
    count, steps = data["training"]["100"]["rows"], (data["training"]["100"]["rows"] + 63) // 64
    assert count == 1750297 and steps == 27349
    stages, frozen, labels = {}, {}, {}
    for arm in ARMS:
        folder = in_project(root, scale / f"{arm}-100-s42")
        file = in_project(root, folder / "run.json")
        raw = file.read_bytes()
        state = json.loads(raw)
        idn = state["identity"]
        assert not state["test_opened"] and idn["data_contract_sha256"] == stamp
        assert idn["arm"] == arm and idn["fraction"] == "100" and idn["seed"] == 42
        assert idn["batch"] == 64 and idn["training_windows"] == count and idn["steps_per_epoch"] == steps
        assert idn["early_stopping"] == RULE
        for p in state["validation"]:
            if p["epoch_end"]:
                assert p["step"] == p["epoch"] * steps and p["presentations"] == p["epoch"] * count
        ended = stop_status(state)
        stages[arm] = {"status": state["status"], "epochs_completed": state["epochs_done"], "updates": state["updates"],
                       "rule_finished": ended, "completed_best_AP48": state["best"]["AP48"]}
        if not ended:
            continue
        frozen[arm] = {}
        for name in ("best_through_40", "best"):
            entry = state[name]
            checkpoint = in_project(root, folder / entry["checkpoint"])
            scores = in_project(root, folder / f"validation_{entry['step']}.npz")
            with np.load(scores, allow_pickle=False) as source:
                np.testing.assert_array_equal(source["rows"], val)
                metrics = {}
                for h in idn["heads"]:
                    y, p = source["y" + str(h)], source["p" + str(h)]
                    assert y.shape == p.shape == val.shape and np.isin(y, (0, 1)).all()
                    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all() and y.sum() == expected[str(h)]
                    np.testing.assert_array_equal(y, labels.setdefault(h, y))
                    metrics[str(h)] = validation_metrics(y, p)
                    assert abs(metrics[str(h)]["AP"] - entry[f"AP{h}"]) < 1e-11
            frozen[arm][name] = {"same_seed": idn["seed"], "epoch": entry["epoch"], "step": entry["step"],
                                 "checkpoint": checkpoint.relative_to(root).as_posix(), "checkpoint_sha256": sha(checkpoint),
                                 "validation_scores": scores.relative_to(root).as_posix(),
                                 "validation_scores_sha256": sha(scores), "activity": metrics}
        assert file.read_bytes() == raw
        frozen[arm]["run_record_sha256"] = sha(file)
    ready = len(frozen) == len(ARMS)
    if lock_for_test and not ready:
        raise RuntimeError("Both full-data models must finish the agreed early stopping or 80-epoch budget")
    return {"status": "VALIDATION_LOCKED" if lock_for_test else "VALIDATION_READINESS_CHECK",
            "test_opened": False, "data_contract_sha256": stamp, "paired_rule_finished": ready,
            "comparison": "Common full-data seed 42 baseline convergence",
            "selection": "Highest activity AP48, earliest of tied epoch-end checkpoints. "
                         "Choose the F1 threshold on full validation for each activity head. "
                         "Separate onset thresholds require the onset coverage annotations.",
            "stages": stages, "validation_selections": frozen}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--scale", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    scale = in_project(root, args.scale)
    scale.relative_to(root / "B/outputs/PASP-scale-v1")
    report = audit(root, scale, lock_for_test=args.output is not None)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        path = args.output.resolve()
        path.relative_to(root / "B/outputs/PASP-scale-v1")
        with path.open("x", encoding="utf-8") as file:
            file.write(payload)
    print(payload, end="")
