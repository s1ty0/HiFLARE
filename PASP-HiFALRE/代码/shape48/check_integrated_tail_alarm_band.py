"""Check the integrated-tail arms over the existing 0--1% alarm-rate band."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ablation_readout import EVIDENCE, ROOT
from audit_decay_alarm_curve import evaluate, summarize
from freeze_convergence_baselines import in_project
from freeze_test_matrix import read
from match_forecast_leads import checked_geometry
from prepare import sha, write_json
from verify_integrated_tail_aux import ARMS, SEEDS, collect


GRID = np.linspace(0., .01, 11)
DRAW_SEED = 255792
REPLICATES = 600


def run(folder, prepared, annotation, verification, output):
    g, guide = checked_geometry(annotation)
    schedule = read(folder / "schedule.json")
    outcome = read(verification)
    assert not outcome["test_opened"] and not schedule["test_opened"]
    assert outcome["schedule_sha256"] == schedule["schedule_sha256"] == sha(folder / "schedule.npz")
    assert schedule["data_contract_sha256"] == read(guide)["frozen_contract_sha256"]
    marker = "three_seed_comparisons" if outcome["status"] == "PASS" else "seed_comparisons"
    seeds = tuple(map(int, outcome[marker]))
    assert seeds == SEEDS or (outcome["status"] == "VALIDATION_SEED_ONLY" and len(seeds) == 1)
    meta = read(prepared / "report.json")
    strength = in_project(prepared, prepared / "val-strength.npz")
    lock = read(prepared / "strength-lock.json")
    assert sha(prepared / "strength-lock.json") == meta["strength_lock_sha256"]
    assert meta["groups"]["val"]["strength_sha256"] == sha(strength) and not lock["test_opened"]
    strong = np.zeros(len(g["star"]), dtype=bool)
    with np.load(strength, allow_pickle=False) as f:
        strong[f["row"]] = f["amplitude"] >= lock["peak_threshold_relative_flux"]
    stars = np.random.default_rng(42).permutation(np.unique(g["star"]))
    held = np.isin(g["star"], stars[171:]) & g["quiet_origin"] & (g["observed_prefix"] >= 48)
    lead = g["event"]
    positive = (lead >= 1) & (lead <= 48)
    np.testing.assert_array_equal([int((held & z).sum()) for z in (positive, ~positive, strong)], [3097, 47777, 741])
    scopes = {"all": held, "bright_only_vs_quiet": held & (strong | ~positive)}
    y, inputs = {}, {}
    for seed in seeds:
        calibration = read(folder / f"seed{seed}" / "calibration.json")
        inputs[seed] = {a: collect(folder, a, seed, schedule, calibration, g["formal_rows"], y)[0][48] for a in ARMS}
    np.testing.assert_array_equal(positive[held], y[48][held])
    response = {}
    for name, scope in scopes.items():
        unique, groups = np.unique(g["star"][scope], return_inverse=True)
        weights = np.random.default_rng(DRAW_SEED).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=REPLICATES)
        pooled = {a: [] for a in ARMS[:-1]}
        results = {}
        for seed, scores in inputs.items():
            metrics = {a: evaluate(positive[scope], p[scope], groups, weights, GRID) for a, p in scores.items()}
            results[str(seed)] = {name: {"mean_recall": e[0], "recall_curve": e[1].tolist()} for name, e in metrics.items()}
            for control in pooled:
                pooled[control].append([a - b for a, b in zip(metrics[ARMS[-1]], metrics[control])])
        response[name] = {"seed_results": results, "physical_minus": {a: summarize(v, GRID) for a, v in pooled.items()}}
    write_json(output, {"status": "PASS", "test_opened": False, "checked_seeds": list(seeds),
        "source_report_sha256": sha(verification), "false_alarm_rates": GRID.tolist(), "bootstrap_draws": REPLICATES,
        "interpretation": "Validation discrimination across the existing low false-alarm band. Uses known outcomes.",
        "results": response})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "strength", "annotation", "verification", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    arg = p.parse_args()
    values = [in_project(ROOT, getattr(arg, name)) for name in ("run", "strength", "annotation", "verification")]
    output = arg.output.resolve()
    output.relative_to(EVIDENCE)
    with threadpool_limits(limits=1):
        run(*values, output)
