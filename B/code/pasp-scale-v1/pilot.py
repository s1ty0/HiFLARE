"""Run one 25% PASP pilot arm against the frozen shared validation rows."""

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from prepare import archived_model_path, matches_saved_file, sha, write_json


SEED = 42
PRESENTATIONS = 19_200
VALIDATE_AT = (0, 9_600, PRESENTATIONS)
EXTENSION_PRESENTATIONS = 76_800
EXTENSION_VALIDATIONS = (0, 19_200, 38_400, 57_600, EXTENSION_PRESENTATIONS)
FLARE_INITIAL_WEIGHTS = "76076b31457a20267daa0ce9a773d3d2934d6aec9657c4f42675d3e4cb20109b"
ARMS = ("flare_author", "flare_matched", "hiflare")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def state_file(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_data(root, run, corpus, fraction="25", validation="pilot"):
    contract_path = run / "data/data_contract.json"
    contract = read(contract_path)
    assert contract["status"] == "PASS" and not contract["test_opened"]
    groups = (contract["training"][fraction], contract["validation"][validation])
    for group in groups:
        assert sha(run / "data" / group["path"]) == group["sha256"]
    for split in ("train", "val"):
        block = contract["identities"][split]
        for name, expected in block["file_metadata"].items():
            file = corpus / split / name
            file.resolve(strict=True).relative_to(root)
            stat = file.stat()
            assert matches_saved_file(stat, expected), file
        for name, expected in block["row_reference_hashes"].items():
            assert sha(corpus / split / name) == expected
    return (*(np.load(run / "data" / group["path"], allow_pickle=False) for group in groups),
            sha(contract_path))


def shared_features(data, rows, labels):
    raw_flux = np.asarray(np.load(data / "X.npy", mmap_mode="r")[rows, 0], dtype=np.float32)
    mask = np.load(data / "mask.npy", mmap_mode="r")[rows]
    assert np.isin(mask, [0, 1]).all()
    return raw_flux, mask.astype(bool), labels[rows]


def flare_arm(root, corpus, author, subset, labels, probe_rows, presentations=PRESENTATIONS):
    from flare_adapter import UnifiedOfficialData, construct, load_mapping
    from flare_formal import audit_modules

    contract = root / "B/outputs/EX-FLARE-F1-20261019-v1/a04/audit/contract.json"
    mapping, _ = load_mapping(contract)
    train = UnifiedOfficialData(corpus / "train", mapping)
    valid = UnifiedOfficialData(corpus / "val", mapping)
    bert = root / "StellarFcast-main/LLMProejct/models/bert_base_uncased"
    bert.resolve(strict=True).relative_to(root)
    model, _ = construct(root, bert)
    expected = {"total": 173_501_570, "trainable": 82_079_618}
    shared = shared_features(corpus / "train", probe_rows, labels)
    first, target = train.batch(probe_rows, "cuda")
    assert np.array_equal(first[1].cpu().numpy()[~shared[1]], shared[0][~shared[1]])
    assert np.array_equal(first[3].cpu().numpy().astype(bool), shared[1])
    assert np.all(first[1].cpu().numpy()[shared[1]] == 1.0)
    assert np.array_equal(target.cpu().numpy(), shared[2])
    assert not first[4].any()

    if author:
        from dataLoader_my import ImbalancedDatasetSampler

        original_draws = 200_000
        batch_size = 128
        lr = 1e-5
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(SEED)
            sampler = ImbalancedDatasetSampler(
                range(len(subset)), labels=labels[subset].tolist(), num_samples=original_draws)
            picks = np.fromiter(itertools.islice(sampler, presentations), dtype=np.int64)
        order = subset[picks]
        horizon = math.ceil(original_draws / batch_size) * 200

        def multiplier(step):
            return (1.0 - step / horizon) ** 2

        recipe = "FLARE author weighted sampler, LR, batch size and decay schedule on our split"
        clip = None
    else:
        batch_size, lr, clip = 64, 1e-4, 1.0
        order = common_order(subset, presentations)
        multiplier = common_multiplier(batch_size)
        recipe = "FLARE shared training order, 5% warmup, LR 1e-4 and gradient clip"

    def forward(data, rows):
        inputs, target = data.batch(rows, "cuda")
        scores = model(*inputs)
        return {48: scores}, {48: target}

    def inspect_batch():
        audit = audit_modules(model, first, target)
        assert audit["in_window_record_mutation_max_error"] > 0
        return audit

    return (model, expected, train, valid, forward, inspect_batch, order, batch_size, lr,
            clip, multiplier, recipe, 0.1, (48,))


def common_order(subset, presentations=PRESENTATIONS):
    return np.random.RandomState(SEED).permutation(subset)[:presentations]


def common_multiplier(batch_size):
    warmup = max(1, int(0.05 * PRESENTATIONS / batch_size))
    return lambda step: min(1.0, (step + 1) / warmup)


def hiflare_arm(root, corpus, subset, labels, probe_rows):
    release = root / "A/03_专利/EXP-PHI5-20261026-v1/release"
    archived = read(release.parent / "outputs/runs/C5_M0_s42/run.json")
    for name, expected in archived["source_manifest"].items():
        source = release / name
        source.resolve(strict=True).relative_to(root)
        assert sha(source) == expected, name
    sys.path[:0] = [str(release / name) for name in ("src", "vendor/gf", "vendor")]
    from nif.data import Split
    from nif.models import ExperimentModel

    cfg = archived["config"]
    assert cfg["encoder_type"] == "tiny_transformer" and cfg["encoder_layers"] == 2
    assert cfg["use_rate"] and cfg["hist_film"] and not cfg["hist_token"] and cfg["supervise"] == "both"
    train, valid = Split(corpus / "train"), Split(corpus / "val")
    model = ExperimentModel(cfg, archived_model_path(root, archived["plm_path"])).to("cuda")
    expected = {key: archived["parameters"][key] for key in ("total", "trainable")}
    first = train.batch(probe_rows, "cuda")
    shared = shared_features(corpus / "train", probe_rows, labels)
    assert first["x4"].shape == (len(probe_rows), 4, 512)
    assert first["hist"].shape == (len(probe_rows), 5) and first["act"].shape == (len(probe_rows), 3)
    assert np.array_equal(first["x4"][:, 0].cpu().numpy()[~shared[1]], shared[0][~shared[1]])
    assert np.array_equal(first["x4"][:, 2].cpu().numpy().astype(bool), shared[1])
    assert np.array_equal(first["y48"].cpu().numpy(), shared[2])

    def forward(data, rows):
        group = data.batch(rows, "cuda")
        l48, l480, _, _ = model(group["x4"], group["hist"], group["act"])
        return {48: l48, 480: l480}, {48: group["y48"], 480: group["y480"]}

    def inspect_batch():
        result, _ = forward(train, probe_rows)
        assert all(logits.shape == (len(probe_rows), 2) and torch.isfinite(logits).all()
                   for logits in result.values())
        return {"photometric_channels": 4, "history_features": 5, "rate_features": 3,
                "matching_release_manifest": True, "heads": [48, 480]}

    return (model, expected, train, valid, forward, inspect_batch, common_order(subset), 64,
            1e-4, 1.0, common_multiplier(64), "Patent HiFLARE architecture and dual loss", 0.0, (48, 480))


def evaluate(model, forward, valid, rows, batch_size, horizons, output, step):
    model.eval()
    pd = {h: [] for h in horizons}
    y = {h: [] for h in horizons}
    tick = time.monotonic()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            scores, targets = forward(valid, rows[start:start + batch_size])
            for horizon in horizons:
                pd[horizon].append(torch.softmax(scores[horizon].float(), dim=-1)[:, 1].cpu().numpy())
                y[horizon].append(targets[horizon].cpu().numpy())
    records = {"rows": rows}
    scores = {}
    for horizon in horizons:
        p = np.concatenate(pd[horizon])
        t = np.concatenate(y[horizon])
        assert np.isfinite(p).all() and len(t) == len(rows)
        records[f"p{horizon}"] = p
        records[f"y{horizon}"] = t
        scores[f"AP{horizon}"] = float(average_precision_score(t, p))
    np.savez_compressed(output / f"validation_{step}.npz", **records)
    model.train()
    return scores, round(time.monotonic() - tick, 3)


def save_extension_checkpoint(output, model, optimizer, scheduler, state):
    temporary = output / "last.pt.tmp"
    checkpoint = {
        "state": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "metadata": state,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "numpy_rng": np.random.get_state(),
    }
    with temporary.open("xb") as stream:
        torch.save(checkpoint, stream)
    temporary.replace(output / "last.pt")
    return {"path": "last.pt", "bytes": (output / "last.pt").stat().st_size}


def main(root, run, arm, profile):
    from stage_common import seed_everything, state_digest

    extending = profile == "flare_extension"
    presentations = EXTENSION_PRESENTATIONS if extending else PRESENTATIONS
    validate_at = EXTENSION_VALIDATIONS if extending else VALIDATE_AT
    output = run / arm
    output.mkdir()
    logfile = output / "run.json"
    state = {"arm": arm, "profile": profile, "status": "PRECHECK", "test_opened": False, "seed": SEED}
    state_file(logfile, state)
    try:
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        corpus = root / "unified/kepler"
        subset, val_rows, contract_hash = verify_data(root, run, corpus)
        labels = np.load(corpus / "train/y48.npy", mmap_mode="r")
        wlabel = np.load(corpus / "train/wlabel.npy", mmap_mode="r")
        first = common_order(subset)[:1024]
        active = first[np.any(wlabel[first] != 0, axis=1)]
        assert active.size > 0, "Forward probe requires at least one recorded past event"
        probe_rows = np.r_[active[:4], first[~np.isin(first, active[:4])][:16 - len(active[:4])]]
        seed_everything(SEED)
        if arm == "hiflare":
            settings = hiflare_arm(root, corpus, subset, labels, probe_rows)
        else:
            settings = flare_arm(root, corpus, arm == "flare_author", subset, labels,
                                 probe_rows, presentations)
        (model, expected, train, valid, forward, inspect_batch, order, batch, lr, clip,
         multiplier, recipe, smoothing, horizons) = settings
        parameters = {"total": sum(p.numel() for p in model.parameters()),
                      "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
        assert parameters == expected and len(order) == presentations
        assert np.isin(order, subset).all() and all(n % batch == 0 for n in validate_at)
        signature = state_digest(model.state_dict())
        if extending:
            assert signature == FLARE_INITIAL_WEIGHTS, "Pilot initialization changed"
        with torch.random.fork_rng(devices=[0]):
            report = inspect_batch()
        np.save(output / "train_presentations.npy", order, allow_pickle=False)
        updates = len(order) // batch
        state.update(
            status="VALIDATING", data_contract_sha256=contract_hash, parameters=parameters,
            initialization_sha256=signature, recipe=recipe, label_smoothing=smoothing,
            horizons=list(horizons), batch=batch, target_updates=updates, updates=0,
            lr=lr, evaluation_presentations=list(validate_at),
            warmup_updates=0 if arm == "flare_author" else int(.05 * PRESENTATIONS / batch),
            presentation_budget=len(order), unique_rows=int(len(np.unique(order))),
            positive_presentations=int(labels[order].sum()), precision="fp32", validation_rows=len(val_rows),
            training_order_sha256=sha(output / "train_presentations.npy"),
            visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), readiness=report,
            curve=[],
        )
        state_file(logfile, state)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
        ap, duration = evaluate(model, forward, valid, val_rows, batch, horizons, output, 0)
        state["curve"].append({"updates": 0, "presentations": 0, "validation_seconds": duration, **ap})
        state.update(status="RUNNING")
        state_file(logfile, state)
        train_tick = time.monotonic()
        for step, start in enumerate(range(0, len(order), batch), 1):
            rows = order[start:start + batch]
            optimizer.zero_grad(set_to_none=True)
            logits, targets = forward(train, rows)
            loss = sum(F.cross_entropy(logits[h].float(), targets[h], label_smoothing=smoothing)
                       for h in horizons)
            value = float(loss.detach())
            assert math.isfinite(value)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            scheduler.step()
            state["updates"] = step
            if step == 1 or step % 20 == 0:
                state["last_loss"] = value
                state_file(logfile, state)
                print(f"{arm} {step}/{updates} updates loss={value:.6f}", flush=True)
            if step * batch in validate_at:
                state["status"] = "VALIDATING"
                state_file(logfile, state)
                ap, duration = evaluate(model, forward, valid, val_rows, batch, horizons, output, step)
                state["curve"].append({"updates": step, "presentations": step * batch,
                                       "validation_seconds": duration, **ap})
                state["status"] = "RUNNING"
                state_file(logfile, state)
        state.update(last_loss=value, training_and_mid_eval_seconds=round(time.monotonic() - train_tick, 3),
                     peak_allocated_bytes=int(torch.cuda.max_memory_allocated()))
        if extending:
            state["status"] = "SAVING"
            state_file(logfile, state)
            state["checkpoint"] = save_extension_checkpoint(output, model, optimizer, scheduler, state)
        state["status"] = "COMPLETE"
        state_file(logfile, state)
    except BaseException as failure:
        state.update(status="FAILED", error=f"{type(failure).__name__}: {failure}")
        state_file(logfile, state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--profile", choices=("pilot", "flare_extension"), default="pilot")
    args = parser.parse_args()
    if args.profile == "flare_extension" and args.arm == "hiflare":
        parser.error("The FLARE extension profile accepts the two FLARE arms")
    root = args.root.resolve(strict=True)
    run = args.run.resolve(strict=True)
    run.relative_to(root / "B" / "outputs" / "PASP-scale-v1")
    sys.path.insert(0, str(root / "B/controls/EX-FLARE-F3-20261019-v1"))
    main(root, run, args.arm, args.profile)
