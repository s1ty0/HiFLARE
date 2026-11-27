"""Measure actual curve errors for the two trained shape decoders on validation stars."""

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.dataset as ds

from map_to_hiflare import digest


ARMS = ("rise_auxiliary", "rise_physics")
HORIZON = 48
CONTEXT = 8


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_screen(root):
    path = root / "TY-A/code/tau-ablation-v2/1_run.py"
    spec = importlib.util.spec_from_file_location("shape_screen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, digest(path)


def target(flux, label, onset, first_future, excluded, scale, screen):
    assert 0 < onset < len(flux) and label[onset - 1] == 0 and label[onset] == 1
    end = onset + np.flatnonzero(np.r_[label[onset:] != 1, True])[0]
    left, right = onset - CONTEXT, end + CONTEXT
    if left < 0 or right > len(flux):
        return "context_beyond_source", None
    if not np.isfinite(flux[left:right]).all() or any(lo < right and hi > left for lo, hi in excluded):
        return "missing_or_reviewed", None
    if (label[left:onset] != 0).any() or (label[end:right] != 0).any():
        return "context_contains_activity", None
    observed = flux[left:right]
    stop = end - left
    measurement = screen.features(observed, CONTEXT, stop, True)
    peak = int(measurement["peaks"][0])
    if not measurement["restore"] or measurement["count"][0] != 1:
        return "no_clear_single_peak", None
    if peak - CONTEXT < 2:
        return "fewer_than_two_prepeak_points", None
    residual = screen.core.residual_from_fit(observed, measurement["fit"])
    sigma = measurement["fit"][2]
    if residual[peak] - residual[CONTEXT:CONTEXT + 2].mean() < 3 * sigma:
        return "rise_below_three_sigma", None
    first, last = onset - first_future, left + peak - first_future
    if not 0 <= first <= last < HORIZON:
        return "peak_beyond_forecast", None
    y = np.zeros(HORIZON, dtype=np.float32)
    y[first:last + 1] = np.maximum(residual[CONTEXT:peak + 1], 0) / scale
    assert y[last] > 0 and np.isfinite(y).all() and sigma > 0
    return "qualified", (y, first, last, np.sqrt(2.) * sigma / scale)


def prepare(root, run, annotations):
    sidecar = annotations / "mapped_validation_onsets.npz"
    header = read(annotations / "mapping.json")
    assert header["status"] == "PASS" and not header["test_opened"]
    assert digest(sidecar) == header["sidecar_sha256"]
    with np.load(sidecar, allow_pickle=False) as source:
        table = dict(source)
    shape = read(run / "schedule.json")
    assert not shape["test_opened"]
    quiet = table["quiet_origin"] & (1 <= table["event"]) & (table["event"] <= HORIZON)
    index = np.flatnonzero(quiet)
    assert len(index) == 1080
    setup = root / "TY-A/data/known-stars-quarter-v1"
    manifest_path = setup / "manifest/candidate_source_rows.jsonl"
    records = {r["source_row"]: r for r in map(json.loads, manifest_path.read_text(encoding="utf-8").splitlines())}
    qc = root / "TY-A/results/ambiguous-supervision-v2/batch02-v1/registry.json"
    excluded = defaultdict(list)
    for entry in read(qc)["events"]:
        excluded[entry["source_row"]].append(entry["exclude_source_interval_zero_based_half_open"])
    source_rows = defaultdict(list)
    for i in index:
        source_rows[int(table["source"][i])].append(i)
    names = {records[i]["file_name"]: i for i in source_rows}
    assert len(names) == len(source_rows)
    assert all(records[i]["candidate_split"] == "val" for i in source_rows)
    protocol = root / "TY-A/results/tau-forecast-pilot-v1/run-20261118-220848/prepared/protocol.json"
    scale = float(read(protocol)["amplitude_scale"])
    assert scale > 0
    screen, screen_hash = load_screen(root)
    bank = root / "StellarFcast-main/DataProcessProject/data/all.parquet"
    bank.resolve(strict=True).relative_to(root)
    scanner = ds.dataset(bank, format="parquet").scanner(
        columns=["metadata", "flux_norm", "label"],
        filter=ds.field(("metadata", "file_name")).isin(list(names)), batch_size=32, use_threads=False)
    seen, cases, counts = set(), {}, Counter()
    for group in scanner.to_batches():
        for record in group.to_pylist():
            meta = record["metadata"]
            s = names[meta["file_name"]]
            assert s not in seen and int(meta["kic_id"]) == int(records[s]["kic_id"])
            seen.add(s)
            flux = np.asarray(record["flux_norm"], dtype=float)
            label = np.asarray(record["label"])
            assert flux.shape == label.shape and len(flux) == records[s]["points"]
            for i in source_rows[s]:
                first = int(table["start"][i]) + 512
                onset = first + int(table["event"][i]) - 1
                assert table["star"][i] == int(meta["kic_id"])
                row = int(table["formal_rows"][i])
                status, shape = target(flux, label, onset, first, excluded[s], scale, screen)
                counts[status] += 1
                if shape is not None and ((s, onset) not in cases or row < cases[s, onset][0]):
                    cases[s, onset] = (row, int(table["star"][i]), *shape)
    assert seen == set(source_rows) and sum(counts.values()) == len(index)
    ordered = sorted(cases.values(), key=lambda case: case[0])
    assert ordered
    rows, stars, observed, left, peak, tolerance = map(np.asarray, zip(*ordered))
    assert len(rows) == len(np.unique(rows))
    return rows, stars, observed, left, peak, tolerance, {
        "source_count": len(seen), "source_metadata_sha256": digest(manifest_path),
        "screen_sha256": screen_hash, "qc_sha256": digest(qc),
        "geometry_sha256": digest(sidecar), "candidate_windows": len(index),
        "outcomes_by_window": dict(counts), "unique_qualified_events": len(rows),
    }


def predict_curves(root, run, rows, stars, arms, weights_manifest=None, device="cpu"):
    import torch
    from train_hiflare_pair import WithCurve

    release = root / "A/03_专利/EXP-PHI5-20261026-v1/release"
    archived = read(release.parent / "outputs/runs/C5_M0_s42/run.json")
    for name, expected in archived["source_manifest"].items():
        source = release / name
        source.resolve(strict=True).relative_to(root)
        assert digest(source) == expected
    sys.path[:0] = [str(release / name) for name in ("src", "vendor/gf", "vendor")]
    from nif.data import Split
    from nif.models import ExperimentModel

    assert device == "cpu" or torch.cuda.device_count() == 1
    pretrained = root / "StellarFcast-main/LLMProejct/models" / Path(archived["plm_path"]).name
    model = WithCurve(ExperimentModel(archived["config"], str(pretrained)), 42).to(device)
    val = Split(root / "unified/kepler/val")
    kids = np.load(run / "validation_kids.npy", allow_pickle=False)
    np.testing.assert_array_equal(kids[rows], stars)
    block = np.random.default_rng(42).permutation(np.unique(kids))
    is_rear = np.isin(stars, block[len(block)//2:])
    errors, predicted = {}, {}
    if weights_manifest is None:
        weights_manifest = run / "weights_sha256.txt"
    hashes = dict((name.split("/")[0], sha) for sha, name in
                  (line.split() for line in weights_manifest.read_text().splitlines()))
    for arm in arms:
        ckpt = run / arm / "weights.pt"
        assert digest(ckpt) == hashes[arm]
        state = read(run / arm / "run.json")
        assert state["status"] == "COMPLETE" and not state["test_opened"]
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        assert all(saved["study_identity"][k] == state[k] for k in saved["study_identity"])
        model.load_state_dict(saved["state"])
        model.eval()
        curve, p48 = [], []
        batches = ((rows[i:i + 64] for i in range(0, len(rows), 64)) if device == "cuda"
                   else np.array_split(rows, (len(rows) + 31) // 32))
        with torch.inference_mode():
            for batch in batches:
                data = val.batch(batch, device)
                p, _, values = model(data["x4"], data["hist"], data["act"])
                curve.append(values.cpu().numpy())
                p48.append(torch.softmax(p.float(), dim=1)[:, 1].cpu().numpy())
        curve, p = np.concatenate(curve), np.concatenate(p48)
        with np.load(run / arm / "validation_1200.npz", allow_pickle=False) as source:
            error = float(np.max(np.abs(p - source["p48"][rows])))
        assert error < 1e-4 and np.isfinite(curve).all()
        predicted[arm] = curve
        errors[arm] = error
    return predicted, errors, is_rear


def score(root, run, rows, stars, observed, left, peak, tolerance):
    predicted, errors, is_rear = predict_curves(root, run, rows, stars, ARMS)
    all_results = {}
    for arm, curve in predicted.items():
        points = []
        for i, (lo, hi) in enumerate(zip(left, peak)):
            actual, forecast = observed[i, lo:hi + 1], curve[i, lo:hi + 1]
            points.append((np.mean(np.abs(actual - forecast)) / actual[-1],
                           abs(actual[-1] - forecast[-1]) / actual[-1],
                           np.any(forecast[:-1] - forecast[1:] > tolerance[i])))
        metrics = np.asarray(points)
        all_results[arm] = {
            "cpu_gpu_max_activity_score48_difference": errors[arm],
            "all_mean_rise_error_peak_error_and_large_dip_rate": metrics.mean(axis=0).tolist(),
            "rear_mean_rise_error_peak_error_and_large_dip_rate": (
                metrics[is_rear].mean(axis=0).tolist() if is_rear.any() else None),
        }
    return predicted, all_results, is_rear


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "run", "annotations", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    opts = parser.parse_args()
    root = opts.root.resolve(strict=True)
    run, annotations, output = (getattr(opts, name).resolve(strict=True)
                                 for name in ("run", "annotations", "output"))
    for folder in (run, annotations, output):
        folder.relative_to(root / "PASP-HiFALRE/runs")
    rows, stars, observed, left, peak, tolerance, provenance = prepare(root, run, annotations)
    predictions, results, rear = score(root, run, rows, stars, observed, left, peak, tolerance)
    arrays = output / "shapes.npz"
    with arrays.open("xb") as stream:
        np.savez_compressed(stream, rows=rows, stars=stars, evaluation_stars=rear,
                            observed=observed, left=left, peak=peak, tolerance=tolerance, **predictions)
    report = {**provenance, "status": "PASS", "test_opened": False, "stars": len(np.unique(stars)),
              "evaluation_events": int(rear.sum()), "results": results, "shapes_sha256": digest(arrays)}
    with (output / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False))
