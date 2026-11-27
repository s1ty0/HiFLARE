"""Train one matched FLARE or HiFLARE arm on a frozen Kepler data fraction."""

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from pilot import (common_multiplier, evaluate, flare_arm, hiflare_arm, read, sha,
                   state_file, verify_data)


SNAPSHOT_UPDATES = 3000
MIN_EPOCH = 40
PATIENCE = 10
MAX_EPOCH = 80


def save(path, content):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(content, temporary)
    temporary.replace(path)


def remember(output, model, optimizer, scheduler, state):
    save(output / "last.pt", {
        "state": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "record": state, "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
    })


def resume(output, model, optimizer, scheduler, identity):
    checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
    record = checkpoint["record"]
    assert record["identity"] == identity and not record["test_opened"]
    model.load_state_dict(checkpoint["state"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    torch.set_rng_state(checkpoint["cpu_rng"])
    torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return record


def train(root, run, arm, fraction, seed, until, continuing, prepare_hiflare=hiflare_arm, run_metadata=None):
    from stage_common import seed_everything, state_digest

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    corpus = root / "unified/kepler"
    training, validation, contract = verify_data(root, run, corpus, fraction, "full")
    assert len(validation) == 210506
    labels = np.load(corpus / "train/y48.npy", mmap_mode="r")
    wlabel = np.load(corpus / "train/wlabel.npy", mmap_mode="r")
    subset = training[:1024]
    active = subset[np.any(wlabel[subset] != 0, axis=1)]
    assert len(active) >= 1
    probe = np.r_[active[:4], subset[~np.isin(subset, active[:4])][:16 - len(active[:4])]]
    seed_everything(seed)
    if arm == "flare_matched":
        settings = flare_arm(root, corpus, False, training, labels, probe, presentations=0)
    else:
        settings = prepare_hiflare(root, corpus, training, labels, probe)
    model, count, source, target, forward, audit, _, batch, lr, clip, _, recipe, smoothing, heads = settings
    assert batch == 64 and lr == 1e-4 and clip == 1.0
    assert (len(heads), smoothing) == ((1, .1) if arm == "flare_matched" else (2, 0.))
    assert count == {"total": sum(p.numel() for p in model.parameters()),
                     "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    initial_weights = state_digest(model.state_dict())
    with torch.random.fork_rng(devices=[0]):
        readiness = audit()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, common_multiplier(batch))
    steps = math.ceil(len(training) / batch)
    identity = {
        "arm": arm, "fraction": fraction, "seed": seed, "data_contract_sha256": contract,
        "initialization_sha256": initial_weights, "parameters": count, "precision": "fp32", "batch": batch,
        "training_windows": len(training), "steps_per_epoch": steps, "full_validation_windows": len(validation),
        "code_sha256": {name: sha(Path(__file__).with_name(name)) for name in ("train_scale.py", "pilot.py", "prepare.py")},
        "recipe": recipe, "warmup_updates": 15, "lr": lr, "label_smoothing": smoothing, "heads": list(heads),
        "early_stopping": {"allow_after_epoch": MIN_EPOCH, "patience": PATIENCE, "maximum_epoch": MAX_EPOCH},
        "checkpoint_selection": "AP48 on shared full validation after each epoch",
    }
    if run_metadata is not None:
        identity["additional_protocol"] = run_metadata
    output = run / f"{arm}-{fraction}-s{seed}"
    if continuing:
        record = resume(output, model, optimizer, scheduler, identity)
        assert record["epochs_done"] < until and record["status"] != "EARLY_STOPPED"
    else:
        output.mkdir()
        record = {"identity": identity, "readiness": readiness, "epochs_done": 0, "updates": 0,
                  "presentations": 0, "cursor": 0, "test_opened": False, "validation": [],
                  "best": None, "best_through_40": None, "elapsed_seconds": 0.}
    log = output / "run.json"
    record.update(status="RUNNING")
    state_file(log, record)
    began = time.monotonic()
    previous_elapsed = record["elapsed_seconds"]
    try:
        for epoch in range(record["epochs_done"] + 1, until + 1):
            order = np.random.RandomState(seed + (epoch - 1) * 1009).permutation(training)
            start = record["cursor"]
            model.train()
            for position in range(start, len(order), batch):
                rows = order[position:position + batch]
                optimizer.zero_grad(set_to_none=True)
                logits, labels = forward(source, rows)
                loss = sum(F.cross_entropy(logits[h].float(), labels[h], label_smoothing=smoothing) for h in heads)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite classification loss")
                loss.backward()
                if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), clip)):
                    raise FloatingPointError("Nonfinite gradient")
                optimizer.step()
                scheduler.step()
                record["updates"] += 1
                record["presentations"] += len(rows)
                cursor = position + len(rows)
                record["cursor"] = cursor
                step = record["updates"]
                epoch_end = cursor == len(order)
                if step == 1 or step % 100 == 0:
                    record.update(last_loss=float(loss.detach()), elapsed_seconds=previous_elapsed + time.monotonic() - began)
                    state_file(log, record)
                    print(f"{arm} {fraction}% seed {seed}: epoch {epoch}, update {step}, loss {record['last_loss']:.5f}",
                          flush=True)
                if not epoch_end and step != SNAPSHOT_UPDATES:
                    continue
                record.update(status="VALIDATING")
                state_file(log, record)
                scores, seconds = evaluate(model, forward, target, validation, batch, heads, output, step)
                result = {"step": step, "epoch": epoch, "epoch_end": epoch_end, "validation_seconds": seconds,
                          "presentations": record["presentations"], **scores}
                record["validation"].append(result)
                if epoch_end:
                    record.update(epochs_done=epoch, cursor=0)
                    best = record["best"]
                    if best is None or result["AP48"] > best["AP48"]:
                        name = "best_through_40.pt" if epoch <= MIN_EPOCH else "best_after_40.pt"
                        save(output / name, {"state": model.state_dict(), "identity": identity, "result": result})
                        record["best"] = dict(result, checkpoint=name)
                        if epoch <= MIN_EPOCH:
                            record["best_through_40"] = record["best"]
                status = "RUNNING"
                if epoch_end:
                    if epoch - max(MIN_EPOCH, record["best"]["epoch"]) >= PATIENCE:
                        status = "EARLY_STOPPED"
                    elif epoch == until:
                        status = "BUDGET_COMPLETE"
                record.update(status=status, last_loss=float(loss.detach()),
                              elapsed_seconds=previous_elapsed + time.monotonic() - began)
                remember(output, model, optimizer, scheduler, record)
                state_file(log, record)
                print(result, flush=True)
            if record["status"] == "EARLY_STOPPED":
                break
    except BaseException as error:
        record.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        state_file(log, record)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arm", choices=("flare_matched", "hiflare"), required=True)
    parser.add_argument("--fraction", choices=("25", "50", "75", "100"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--until-epoch", type=int, default=40)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.until_epoch <= MAX_EPOCH:
        parser.error("Final epoch must be between 1 and 80")
    root, run = args.root.resolve(strict=True), args.run.resolve(strict=True)
    run.relative_to(root / "B/outputs/PASP-scale-v1")
    sys.path.insert(0, str(root / "B/controls/EX-FLARE-F3-20261019-v1"))
    train(root, run, args.arm, args.fraction, args.seed, args.until_epoch, args.resume)
