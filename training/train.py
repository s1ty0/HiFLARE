"""Train the paper's HiFLARE or matched FLARE model on rebuilt Kepler windows."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from benchmark_config import ARMS, BATCH, CAP, HORIZONS, SEED, SEED_42_INITIALIZATION, add_archived_helpers, development_inputs
from fetch_inputs import SOURCES, TRAINING, file_digest, read_json, verify_file, verify_flare_checkout
from prepare_kepler import checked_digests, checked_rows

add_archived_helpers()
from pilot import common_multiplier, evaluate, state_file
from stage_common import environment, seed_everything, state_digest
from train_scale import save
from verify import ap_reference


def arm_components(arm, work, data, device):
    if arm == "hiflare":
        release = TRAINING / "hiflare"
        spec = read_json(release / "model-config.json")
        for relative, checksum in spec["source_manifest"].items():
            if file_digest(release / relative) != checksum:
                raise ValueError(f"HiFLARE model source differs for {relative}")
        sys.path.insert(0, str(release / "src"))
        from nif.data import Split
        from nif.models import ExperimentModel

        # The legacy wrapper requires a directory argument. The tiny encoder is
        # randomly initialized and does not load any language-model checkpoint.
        model = ExperimentModel(spec["config"], release).to(device)
        train, valid = Split(data / "train"), Split(data / "val")
        expected = {name: spec["parameters"][name] for name in ("total", "trainable")}

        def forward(source, ids):
            group = source.batch(ids, device)
            short, long, _, _ = model(group["x4"], group["hist"], group["act"])
            return {48: short, 480: long}, {48: group["y48"], 480: group["y480"]}

        def audit(ids):
            inputs = train.batch(ids, device)
            logits, _ = forward(train, ids)
            if (inputs["x4"].shape[1:] != (4, 512) or inputs["hist"].shape[1:] != (5,)
                    or inputs["act"].shape[1:] != (3,)
                    or not all(value.shape == (len(ids), 2) and torch.isfinite(value).all() for value in logits.values())):
                raise ValueError("Unexpected HiFLARE inputs or outputs")
            return {"channels": 4, "short_history": 5, "long_history": 3, "heads": [48, 480]}

    else:
        from flare_adapter import UnifiedOfficialData, construct
        from flare_formal import audit_modules

        bert = work / "bert-base-uncased"
        verify_flare_checkout(work / "FLARE-main")
        for name, spec in SOURCES["bert"].items():
            verify_file(bert / name, spec)
        model, _ = construct(work, str(bert), device=device, public_checkout=True)
        kids = set()
        for split in ("train", "val"):
            kids.update(str(kid) for kid in np.unique(np.load(data / split / "kid.npy", allow_pickle=False)))
        mapping = {kid: i for i, kid in enumerate(sorted(kids))}
        train, valid = (UnifiedOfficialData(data / split, mapping) for split in ("train", "val"))
        expected = {"total": 173_501_570, "trainable": 82_079_618}

        def forward(source, ids):
            inputs, labels = source.batch(ids, device)
            return {48: model(*inputs)}, {48: labels}

        def audit(ids):
            inputs, labels = train.batch(ids, device)
            return audit_modules(model, inputs, labels)

    actual = {"total": sum(p.numel() for p in model.parameters()),
              "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    if expected != actual:
        raise ValueError(f"{arm} parameter counts differ: expected {expected}, found {actual}")
    return model, forward, audit, train, valid, actual


def probe_rows(data, rows, size):
    pool = rows[:1024]
    activity = np.load(data / "train/wlabel.npy", mmap_mode="r", allow_pickle=False)[pool].any(axis=1)
    active = pool[activity][:min(4, size // 2)]
    if not len(active):
        raise ValueError("No archived flare records in the audit batch")
    return np.r_[active, pool[~np.isin(pool, active)][:size - len(active)]]


def run(args):
    cuda = args.device == "cuda"
    if cuda and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expose one GPU with CUDA_VISIBLE_DEVICES or use --device cpu --smoke")
    if not cuda and not args.smoke:
        raise ValueError("Full training uses CUDA. Use --smoke for the small CPU check.")
    if args.smoke and args.resume:
        raise ValueError("Resume applies to full training runs")

    output = args.output / f"{args.arm}-{args.fraction}-s{args.seed}{'-smoke' if args.smoke else ''}"
    if args.resume:
        if not (output / "last.pt").is_file():
            raise FileNotFoundError(f"No completed epoch to resume in {output}")
    elif output.exists():
        raise FileExistsError(f"{output} exists. Choose a new --output or use --resume.")

    torch.set_num_threads(2 if args.smoke and not cuda else 1)
    batch = 4 if args.smoke else BATCH
    epochs = 1 if args.smoke else args.epochs
    data = args.work / "kepler"
    digests = checked_digests(data)
    rows, validation = checked_rows(args.fraction)
    design, _, selecting, _ = development_inputs()
    np.testing.assert_array_equal(validation, design["rows"])
    if args.smoke:
        rows, validation = probe_rows(data, rows, batch), validation[:128]

    seed_everything(args.seed)
    model, forward, audit, train, valid, params = arm_components(args.arm, args.work, data, args.device)
    horizons = HORIZONS[args.arm]
    smoothing = 0.1 if args.arm == "flare_matched" else 0.0
    steps = math.ceil(len(rows) / batch)
    initialization = state_digest(model.state_dict())
    identity = {"arm": args.arm, "fraction": args.fraction, "seed": args.seed, "smoke": args.smoke,
                "device": args.device, "parameters": params, "initialization_sha256": initialization,
                "heads": list(horizons), "precision": "fp32", "batch": batch, "train_windows": len(rows),
                "validation_windows": len(validation), "steps_per_epoch": steps, "label_smoothing": smoothing,
                "arrays_sha256": digests, "runner_sha256": file_digest(Path(__file__))}
    if args.seed == SEED:
        identity["matches_seed42_initialization"] = initialization == SEED_42_INITIALIZATION[args.arm]
    with torch.random.fork_rng(devices=[0] if cuda else []):
        readiness = audit(rows if args.smoke else probe_rows(data, rows, 16))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, common_multiplier(BATCH))
    if args.resume:
        checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        report = checkpoint["record"]
        if report["identity"] != identity or report["epochs_done"] >= epochs:
            raise ValueError("Resume requires the same data, model, device, code and a later final epoch")
        model.load_state_dict(checkpoint["state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        torch.set_rng_state(checkpoint["cpu_rng"])
        if cuda:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        del checkpoint
    else:
        output.mkdir(parents=True)
        runtime = environment()
        runtime["torch"] = str(runtime["torch"])
        report = {"identity": identity, "test_opened": False, "environment": runtime, "readiness": readiness,
                  "epochs_done": 0, "validation": [], "selected": {}}

    for epoch in range(report["epochs_done"] + 1, epochs + 1):
        order = np.random.RandomState(args.seed + (epoch - 1) * 1009).permutation(rows)
        model.train()
        for i in range(0, len(order), batch):
            optimizer.zero_grad(set_to_none=True)
            logits, targets = forward(train, order[i:i + batch])
            loss = sum(F.cross_entropy(logits[h].float(), targets[h], label_smoothing=smoothing) for h in horizons)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in epoch {epoch}, offset {i}")
            loss.backward()
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)):
                raise FloatingPointError(f"Nonfinite gradient in epoch {epoch}, offset {i}")
            optimizer.step()
            scheduler.step()
            if i == 0 or (i // batch + 1) % 1000 == 0:
                print(f"{args.arm} epoch {epoch} update {i // batch + 1}/{steps} loss {float(loss.detach()):.5f}", flush=True)

        step = epoch * steps
        metrics, seconds = evaluate(model, forward, valid, validation, batch, horizons, output, step)
        score_file = output / f"validation_{step}.npz"
        summary = {"epoch": epoch, "step": step, "file": score_file.name, "sha256": file_digest(score_file),
                   "validation_seconds": seconds, **metrics}
        report["validation"].append(summary)
        if not args.smoke and epoch <= CAP:
            with np.load(score_file, allow_pickle=False) as scores:
                short = scores["p48"]
            saved = output / f"selected_epoch_{epoch}.pt"
            for side, mask in selecting.items():
                ap = ap_reference(design["y48"][mask], short[mask])
                best = report["selected"].get(side)
                if best is None or ap > best["early_ap48"]:
                    report["selected"][side] = {"epoch": epoch, "early_ap48": ap, "checkpoint": saved.name}
            if any(item["epoch"] == epoch for item in report["selected"].values()):
                save(saved, {"state": model.state_dict(), "identity": identity, "result": summary})

        report["epochs_done"] = epoch
        if not args.smoke:
            save(output / "last.pt", {"state": model.state_dict(), "optimizer": optimizer.state_dict(),
                                      "scheduler": scheduler.state_dict(), "record": report,
                                      "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if cuda else []})
        state_file(output / "run.json", report)
        print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--arm", choices=ARMS, required=True)
    cli.add_argument("--fraction", type=int, choices=(25, 50, 75, 100), default=100)
    cli.add_argument("--seed", type=int, choices=(42, 43, 44), default=SEED)
    cli.add_argument("--epochs", type=int, choices=range(1, 41), default=CAP, metavar="1..40")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--smoke", action="store_true", help="one update and 128 development predictions")
    cli.add_argument("--resume", action="store_true", help="resume at the last completed epoch")
    run(cli.parse_args())
