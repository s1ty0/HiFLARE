"""Choose from equal epoch caps, with both models given the same history options."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def fit_adapter(design, truth, subset):
    normal = StandardScaler().fit(design[subset])
    model = LogisticRegression(C=1.0, max_iter=800).fit(normal.transform(design[subset]), truth[subset])
    assert model.n_iter_[0] < model.max_iter
    return normal, model


def save_adapters(out, rows, history, expected_input, masks, results, retained, y, onset, eligible, sha, write_json):
    parameters = {}
    adapted = {"rows": rows}
    for key, scores in results.items():
        for side, (fit, _) in masks.items():
            epoch = scores["selected_epochs"][side]["same_history"]
            p = retained[f"{key}_{epoch}"]
            design = np.column_stack((logit(np.clip(p.astype(float), 1e-7, 1.0 - 1e-7)), history))
            for task, target, mask in (("activity", y, fit), ("onset", onset, fit & eligible)):
                normal, model = fit_adapter(design, target, mask)
                name = f"{side}_{key}_{task}"
                adapted[name] = model.predict_proba(normal.transform(design))[:, 1]
                parameters[name] = {"epoch": int(epoch), "mean": normal.mean_.tolist(), "scale": normal.scale_.tolist(),
                                    "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}
    path = out / "selected-adapted-scores.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **adapted)
    transformed = out / "original-adapter-inputs.npz"
    with transformed.open("xb") as f:
        np.savez_compressed(f, rows=rows, history=history, source_sha=expected_input)
    write_json(out / "selected-adapters.json", {"status": "PASS", "test_opened": False,
                                                "selection_sha256": sha(out / "selection.json"),
                                                "adapted_scores_sha256": sha(path), "models": parameters})


def main(root, out, expected_input, epoch_cap=31, write_adapters=False):
    helpers = root / "B/code/pasp-scale-v1"
    assert helpers.resolve(strict=True) == helpers
    sys.path.insert(0, str(helpers))
    from freeze_test_matrix import validated_record
    from prepare import COUNTS, sha, write_json
    from verify import ap_reference, read

    top = root / "B/outputs/PASP-scale-v1"
    full = top / "scale-curve-20261121-142357-Q9CCsAbz"
    partial = top / "fraction-40-De0pirNs"
    contract = full / "data/data_contract.json"
    stamp = sha(contract)
    assert not read(contract)["test_opened"]
    annotation = root / "PASP-HiFALRE/runs/native-onset.TSHSeBnJ/result"
    tag = read(annotation / "mapping.json")
    assert tag["frozen_contract_sha256"] == stamp and tag["split"] == "validation" and not tag["test_opened"]
    sidecar = annotation / "native_validation_onsets.npz"
    assert sha(sidecar) == tag["sidecar_sha256"]
    source = out / "selection-inputs.npz"
    for path in (contract, annotation / "mapping.json", sidecar, source):
        path.resolve(strict=True).relative_to(root)
    assert sha(source) == expected_input
    with np.load(source, allow_pickle=False) as f, np.load(sidecar, allow_pickle=False) as g:
        rows, stars, q, truth = (f[k] for k in ("rows", "stars", "quarter", "y48"))
        np.testing.assert_array_equal(rows, g["formal_rows"])
        np.testing.assert_array_equal(stars, g["star"])
        history = np.column_stack((np.log1p(f["history"]), f["activity_rate"]))
        eligible = g["quiet_origin"] & (g["observed_prefix"] >= 48)
        onset = (g["event"] >= 1) & (g["event"] <= 48)
        np.testing.assert_array_equal(truth[eligible], onset[eligible])
    assert history.shape == (210_506, 8) and np.isfinite(history).all() and np.isin(truth, (0, 1)).all()
    order = np.random.default_rng(42).permutation(np.unique(stars))
    assert len(order) == 342
    early = (q >= 1) & (q <= 6)
    masks = {name: (early & np.isin(stars, part[:85]), early & np.isin(stars, part[85:]))
             for name, part in (("original", order[:171]), ("swapped", order[171:]))}
    for a, b in masks.values():
        assert a.any() and b.any() and not np.intersect1d(stars[a], stars[b]).size
    inputs = {}
    for fraction in COUNTS:
        for arm in ("flare_matched", "hiflare"):
            experiment = full if fraction == 100 else partial
            where, _, raw, state = validated_record(root, experiment, arm, fraction, stamp, replay=True)
            assert state["epochs_done"] >= epoch_cap
            inputs[f"{fraction}_{arm}"] = (where, state, sha256(raw).hexdigest())
    candidates = list(range(1, epoch_cap + 1))
    protocol = out / "protocol.json"
    write_json(protocol, {"status": "LOCKED_BEFORE_SELECTION", "test_opened": False, "candidate_epochs": candidates,
                          "data_contract_sha256": stamp, "early_inputs_sha256": expected_input,
                          "source_sha256": sha(Path(__file__)), "validation_geometry_sha256": tag["sidecar_sha256"],
                          "design": f"From the same first {epoch_cap} rounds in each arm, choose highest activity AP on early selecting stars. "
                                    "Fit a separate common h/a adapter on the other early stars before selecting the augmented arm. "
                                    "Use Q1-Q6 and split each half into 85 fitting and 86 selecting stars. Swap halves. "
                                    "Hold all later-quarter outcome metrics for a separate calculation."})
    retained = {"rows": rows}
    results = {}
    for name, (where, state, run_hash) in inputs.items():
        archive, proof = {}, {}
        ranks = {side: {"raw": {}, "same_history": {}} for side in masks}
        for point in state["validation"]:
            epoch = point["epoch"]
            if not point["epoch_end"] or epoch > epoch_cap:
                continue
            path = (where / f"validation_{point['step']}.npz").resolve(strict=True)
            path.relative_to(where)
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["rows"], rows)
                np.testing.assert_array_equal(f["y48"], truth)
                p = f["p48"]
            assert p.shape == truth.shape and ((0.0 <= p) & (p <= 1.0)).all()
            assert abs(ap_reference(truth, p) - point["AP48"]) < 1e-11
            archive[epoch], proof[str(epoch)] = p, sha(path)
            design = np.column_stack((logit(np.clip(p.astype(float), 1e-7, 1.0 - 1e-7)), history))
            for side, (fit, select) in masks.items():
                normal, fusion = fit_adapter(design, truth, fit)
                score = fusion.predict_proba(normal.transform(design[select]))[:, 1]
                ranks[side]["raw"][str(epoch)] = ap_reference(truth[select], p[select])
                ranks[side]["same_history"][str(epoch)] = ap_reference(truth[select], score)
        assert sorted(archive) == candidates
        chosen = {side: {method: max(a, key=lambda n: (a[n], -int(n))) for method, a in results_by_method.items()}
                  for side, results_by_method in ranks.items()}
        for epoch in {int(v) for method in chosen.values() for v in method.values()}:
            retained[f"{name}_{epoch}"] = archive[epoch]
        results[name] = {"selected_epochs": chosen, "early_activity_ap": ranks, "selected_from_run_sha256": run_hash,
                         "candidate_score_sha256": proof}
        print(name, chosen, flush=True)
    archive = out / "selected-original-scores.npz"
    with archive.open("xb") as f:
        np.savez_compressed(f, **retained)
    write_json(out / "selection.json", {"status": "EARLY_SELECTION_COMPLETE", "test_opened": False,
                                       "protocol_sha256": sha(protocol), "scores_sha256": sha(archive), "runs": results})
    if write_adapters:
        save_adapters(out, rows, history, expected_input, masks, results, retained, truth, onset, eligible, sha, write_json)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--epoch-cap", type=int, default=31)
    parser.add_argument("--write-adapters", action="store_true")
    args = parser.parse_args()
    if args.epoch_cap < 1:
        parser.error("Specify a positive completed epoch cap")
    project = args.root.resolve(strict=True)
    out = args.output.resolve(strict=True)
    out.relative_to(project / "B/outputs/PASP-scale-v1")
    with threadpool_limits(limits=2):
        main(project, out, args.input_sha256, args.epoch_cap, args.write_adapters)
