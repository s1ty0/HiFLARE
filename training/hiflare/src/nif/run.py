"""User-run training/pretraining/evaluation; no automatic test evaluation."""
import argparse
from contextlib import nullcontext
import csv
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

from .common import (PACKAGE_ROOT, array_digest, digest, environment, load_checkpoint,
                     metrics, read_json, seed_everything, source_manifest, write_json)
from .data import Split, masked_photometry, training_rows
from .models import ExperimentModel
from .reconstruction import reconstruction_loss


def configuration(args):
    cfg = read_json(PACKAGE_ROOT / "configs" / "base.json")
    changes = read_json(args.config)
    if set(changes)-set(cfg):
        raise ValueError("Unknown config fields: %s" % sorted(set(changes)-set(cfg)))
    cfg.update(changes)
    for name in ("seed", "epochs", "patience", "arch", "aux_weight", "pretrain_steps", "warmup_extra_updates"):
        value = getattr(args, name, None)
        if value is not None:
            cfg[name] = value
    if cfg["arch"] not in ("legacy", "small", "history"):
        raise ValueError("Unsupported architecture")
    if cfg["aux"] not in ("none", "ordinary", "morph", "signed_morph", "symmetric_positive"):
        raise ValueError("Unsupported auxiliary branch")
    if cfg["label_task"] not in ("activity", "onset") or cfg["precision"] not in ("fp32", "bf16"):
        raise ValueError("Invalid task/precision")
    if cfg.get("supervise", "both") not in ("both", "48", "480"):
        raise ValueError("supervise must be both/48/480")
    if cfg["arch"] == "history" and cfg["aux"] != "none":
        raise ValueError("History-only cannot reconstruct light curves")
    if cfg["arch"] == "history" and (cfg["event_sequence"] or cfg["event_mask_aux"]):
        raise ValueError("History-only cannot use light-curve/event fusion")
    if cfg["event_consistency_weight"] > 0 and not (cfg["event_sequence"] and cfg["event_mask_aux"]):
        raise ValueError("Event consistency requires both event sequence and event detector")
    if cfg["event_aux_weight"] < 0 or cfg["event_consistency_weight"] < 0:
        raise ValueError("Event loss weights must be nonnegative")
    if not (0 < cfg["event_focal_alpha"] < 1) or cfg["event_focal_gamma"] < 0:
        raise ValueError("Invalid focal-loss parameters")
    if cfg["event_width"] < 8 or cfg["event_layers"] < 1 or cfg["event_heads"] < 1:
        raise ValueError("Invalid event encoder size")
    if cfg["event_width"] % cfg["event_heads"]:
        raise ValueError("event_width must be divisible by event_heads")
    if min(cfg["batch"], cfg["eval_batch"], cfg["epochs"]) < 1 or cfg["aux_weight"] < 0:
        raise ValueError("Invalid training budget")
    if args.smoke:
        cfg["epochs"] = 1
        cfg["warmup_extra_updates"] = 0
        cfg["pretrain_steps"] = 2
    return cfg


def amp_context(cfg, device):
    if cfg["precision"] == "bf16" and device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requested bf16 is unsupported; explicitly choose fp32")
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def event_auxiliary(parts, batch, cfg):
    logits = parts["event_logits"].float()
    target = batch["wlabel"].float()
    observed = batch["x4"][:, 2] < 0.5
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    probability = torch.sigmoid(logits)
    pt = torch.where(target > 0.5, probability, 1-probability)
    alpha = torch.where(target > 0.5, torch.full_like(target, cfg["event_focal_alpha"]),
                        torch.full_like(target, 1-cfg["event_focal_alpha"]))
    focal_values = alpha*(1-pt).pow(cfg["event_focal_gamma"])*bce
    focal = (focal_values*observed.float()).sum()/observed.sum().clamp(min=1)
    p = probability*observed.float()
    y = target*observed.float()
    dice = 1-(2*(p*y).sum(dim=1)+1)/((p+y).sum(dim=1)+1)
    mask_loss = focal+dice.mean()
    consistency = mask_loss*0
    if cfg["event_consistency_weight"] > 0:
        onset = torch.cat([probability[:, :1], probability[:, 1:]*(1-probability[:, :-1])], dim=1)
        pair_observed = torch.cat([observed[:, :1], observed[:, 1:] & observed[:, :-1]], dim=1)
        predicted_count = (onset*pair_observed.float()).sum(dim=1)
        patch_days = (512-1)*cfg["cadence_min"]/1440.
        event_count = ((batch["past_dt"] <= patch_days+0.51*cfg["cadence_min"]/1440.) &
                       batch["past_valid"]).sum(dim=1).float()
        # Event counts are highly imbalanced. Log-count space prevents the random
        # initial ~O(100) soft-onset count from dominating the classification loss.
        predicted_log = torch.log1p(predicted_count)
        e0 = F.smooth_l1_loss(predicted_log, torch.log1p(event_count), reduction="none")
        e1 = F.smooth_l1_loss(predicted_log, torch.log1p(event_count+1), reduction="none")
        consistency = torch.minimum(e0, e1).mean()
    total = mask_loss+cfg["event_consistency_weight"]*consistency
    return total, {"event_mask": mask_loss, "event_consistency": consistency}


def forward_loss(model, batch, cfg, device):
    with amp_context(cfg, device):
        l48, l480, recon, parts = model(batch["x4"], batch["hist"], batch["act"],
                                       batch.get("past_dt"), batch.get("past_amp"),
                                       batch.get("past_valid"))
        ce48 = F.cross_entropy(l48.float(), batch["y48"])
        ce480 = F.cross_entropy(l480.float(), batch["y480"])
        which = cfg.get("supervise", "both")
        ce = ce48 + ce480 if which == "both" else (ce48 if which == "48" else ce480)
        aux = ce*0
        aux_parts = {}
        if recon is not None:
            aux = reconstruction_loss(recon, batch["x4"][:, 0], batch["x4"][:, 2] == 0)
        if cfg["event_mask_aux"]:
            if recon is not None:
                raise ValueError("v2 event auxiliary and legacy reconstruction cannot be combined")
            aux, aux_parts = event_auxiliary(parts, batch, cfg)
        weight = cfg["event_aux_weight"] if cfg["event_mask_aux"] else cfg["aux_weight"]
        loss = ce+weight*aux
    return loss, aux, (l48, l480, recon, parts), {"ce": ce, **aux_parts}


def gradient_summary(loss, parameters):
    gradients = torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=True)
    tensors = [g.float() for g in gradients if g is not None]
    norm = torch.sqrt(sum((g*g).sum() for g in tensors)) if tensors else loss.new_tensor(0.).float()
    return gradients, norm


def optimizer(model, cfg):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def step(loss, model, opt):
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss: stop, retain failed-run artifacts")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite gradient")
    opt.step()


@torch.no_grad()
def predict(model, split, rows, cfg, device):
    model.eval()
    ps = {48: [], 480: []}
    total, aux_total, count = 0., 0., 0
    for start in range(0, len(rows), cfg["eval_batch"]):
        rr = rows[start:start+cfg["eval_batch"]]
        b = split.batch(rr, device)
        loss, aux, outputs, _ = forward_loss(model, b, cfg, device)
        for h, logits in zip((48, 480), outputs[:2]):
            ps[h].append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        total += float(loss)*len(rr)
        aux_total += float(aux)*len(rr)
        count += len(rr)
    if count == 0:
        raise ValueError("Empty evaluation cohort")
    ps = {h: np.concatenate(v) for h, v in ps.items()}
    report = {str(h): metrics(split.y[h][rows], ps[h]) for h in (48, 480)}
    report.update({"mean_loss": total/count, "mean_aux_loss": aux_total/count})
    return ps, report


def export_predictions(run, split_name, split, rows, probabilities, report):
    dest = Path(run) / "predictions"
    dest.mkdir(exist_ok=True)
    file = dest / (split_name+".npz")
    if file.exists():
        raise FileExistsError("Prediction artifact already exists; do not overwrite: %s" % file)
    np.savez_compressed(file, rows=rows, kid=split.kids(rows),
                        y48=split.y[48][rows], y480=split.y[480][rows],
                        p48=probabilities[48], p480=probabilities[480])
    write_json(Path(run) / "metrics" / (split_name+".json"), report, exclusive=True)
    write_json(Path(run) / "metrics" / (split_name+"_identity.json"), split.identity(rows), exclusive=True)


def initialize_history(model, split, rows):
    if model.arch != "history":
        return
    h, a = split.history(rows)
    x = torch.cat([h, a], dim=-1)
    model.core.mean.copy_(x.mean(dim=0))
    model.core.std.copy_(x.std(dim=0, unbiased=False).clamp(min=1e-6))


def run_training(args, cfg, device):
    if args.config is None or args.run_id is None:
        raise ValueError("Training requires --config and a new --run-id")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id):
        raise ValueError("run-id must be ASCII letters/digits/dot/underscore/hyphen")
    if args.stage == "pretrain" and cfg["aux"] == "none":
        raise ValueError("Pretraining needs an ordinary/morphological decoder")
    if args.stage == "pretrain" and cfg["label_task"] != "activity":
        raise ValueError("Photometric pretraining does not use onset eligibility/labels")
    if args.stage == "pretrain" and (cfg["event_sequence"] or cfg["event_mask_aux"]):
        raise ValueError("Event-conditioned arms do not use the old photometric pretraining stage")
    root = Path(args.project_root).resolve()
    unified = Path(args.unified).resolve() if args.unified else root / "unified"
    out = Path(args.output_root).resolve() / "runs" / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "metrics").mkdir()
    status = {"stage": args.stage, "status": "STARTED", "run_id": args.run_id,
              "is_smoke": args.smoke, "source_manifest": source_manifest(), "environment": environment(),
              "config": cfg, "started_unix": time.time(), "project_root": str(root),
              "test_evaluated_during_training": False, "plm_path": args.plm_path, "init_from": args.init_from,
              "argv": __import__("sys").argv}
    write_json(out / "run.json", status)
    write_json(out / "config.json", cfg)
    try:
        tr = Split(unified / args.dataset / "train", cfg["label_task"], args.flags,
                   load_labels=args.stage != "pretrain", lightcurve=cfg["arch"] != "history",
                   event_sequence=cfg["event_sequence"], event_mask=cfg["event_mask_aux"])
        subset = Path(args.subset) if args.subset else unified / args.dataset / "train" / "sub_idx25.npy"
        rows = training_rows(tr, subset)
        if args.smoke:
            rows = rows[:256]
        np.save(out / "train_rows.npy", rows)
        status["train_identity"] = tr.identity(rows)
        status["subset_sha256"] = digest(subset)
        status["dataset"] = args.dataset
        status["unified"] = str(unified)
        status["flags"] = str(Path(args.flags).resolve()) if args.flags else None
        model = ExperimentModel(cfg, args.plm_path)
        initialize_history(model, tr, rows)
        if args.init_from:
            pre = load_checkpoint(args.init_from)
            if pre["stage"] != "pretrain" or pre["train_rows_sha256"] != array_digest(rows):
                raise ValueError("Pretraining checkpoint/stars/subset do not match")
            contract = {"arch": cfg["arch"], "film": cfg["film"], "plm_path": args.plm_path}
            if pre["feature_contract"] != contract:
                raise ValueError("Pretraining feature contract differs")
            if pre["train_directory"] != str(tr.directory.resolve()):
                raise ValueError("Pretraining dataset source differs")
            if pre["train_file_metadata"] != tr.identity(rows)["file_metadata"]:
                raise ValueError("Training source files changed after pretraining")
            if pre["source_manifest"] != source_manifest():
                raise ValueError("Pretraining code release differs")
            model.load_feature_state(pre["feature_state"])
            status["init_sha256"] = digest(args.init_from)
        model.to(device)
        status["parameters"] = {"total": sum(p.numel() for p in model.parameters()),
                                "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
                                "decoder": sum(p.numel() for p in model.decoder.parameters()) if model.decoder else 0}
        write_json(out / "run.json", status)
        print(json.dumps({"run": str(out), "rows": len(rows), "parameters": status["parameters"]}), flush=True)
        opt = optimizer(model, cfg)
        order_rng = np.random.RandomState(cfg["seed"])
        mask_rng = np.random.RandomState(cfg["seed"]+9001)
        t0 = time.time()
        if args.stage == "pretrain":
            model.train()
            if cfg["pretrain_steps"] < 1:
                raise ValueError("pretrain_steps must be positive")
            log_file = open(out / "pretrain_curve.csv", "w", newline="", encoding="utf-8")
            writer = csv.writer(log_file)
            writer.writerow(["step", "loss", "hidden_observations", "elapsed_s"])
            try:
                batch_order = np.empty(0, dtype=np.int64)
                pointer = 0
                for it in range(cfg["pretrain_steps"]):
                    if pointer >= len(batch_order):
                        batch_order = order_rng.permutation(rows)
                        pointer = 0
                    rr = batch_order[pointer:pointer+cfg["batch"]]
                    pointer += len(rr)
                    b = tr.batch(rr, device)
                    x, hidden = masked_photometry(b["x4"], mask_rng, cfg["mask_fraction"], cfg["mask_block"])
                    if not hidden.any():
                        raise ValueError("No hideable observed points in pretraining batch")
                    with amp_context(cfg, device):
                        _, _, reconstruction, _ = model(x, torch.zeros_like(b["hist"]), torch.zeros_like(b["act"]))
                        loss = reconstruction_loss(reconstruction, b["x4"][:, 0], hidden)
                    step(loss, model, opt)
                    writer.writerow([it+1, float(loss), int(hidden.sum()), time.time()-t0])
                    if it == 0 or (it+1) % 100 == 0:
                        print("pretrain step=%d loss=%.6f elapsed=%.1fs" % (it+1, float(loss), time.time()-t0), flush=True)
                        log_file.flush()
            finally:
                log_file.close()
            torch.save({"stage": "pretrain", "feature_state": model.feature_state(),
                        "feature_contract": {"arch": cfg["arch"], "film": cfg["film"], "plm_path": args.plm_path},
                        "train_rows_sha256": array_digest(rows), "train_directory": str(tr.directory.resolve()),
                        "train_file_metadata": tr.identity(rows)["file_metadata"],
                        "source_manifest": source_manifest(), "config": cfg}, out / "pretrained.pt")
            status["updates"] = cfg["pretrain_steps"]
        else:
            va = Split(unified / args.dataset / "val", cfg["label_task"], args.flags,
                       lightcurve=cfg["arch"] != "history", event_sequence=cfg["event_sequence"],
                       event_mask=cfg["event_mask_aux"])
            val_rows = va.valid[:256] if args.smoke else va.valid
            status["val_identity"] = va.identity(val_rows)
            if cfg["warmup_extra_updates"]:
                model.train()
                warm_rng = np.random.RandomState(cfg["seed"]+771)
                for it in range(cfg["warmup_extra_updates"]):
                    rr = rows[warm_rng.choice(len(rows), min(cfg["batch"], len(rows)), replace=False)]
                    loss, _, _, _ = forward_loss(model, tr.batch(rr, device), cfg, device)
                    step(loss, model, opt)
                # Match downstream optimizer state reset used after pretraining.
                opt = optimizer(model, cfg)
            steps_per_epoch = (len(rows)+cfg["batch"]-1)//cfg["batch"]
            warm_steps = max(1, int(0.05*cfg["epochs"]*steps_per_epoch))
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s+1)/warm_steps))
            best, bad, total_updates, audited = -float("inf"), 0, 0, False
            curve = open(out / "curve.csv", "w", newline="", encoding="utf-8")
            writer = csv.writer(curve)
            writer.writerow(["epoch", "train_loss", "train_aux", "val_ap48", "val_ap480", "val_aux", "elapsed_s"])
            try:
                for ep in range(cfg["epochs"]):
                    model.train()
                    order = order_rng.permutation(rows)
                    sums = np.zeros(2)
                    for start in range(0, len(order), cfg["batch"]):
                        rr = order[start:start+cfg["batch"]]
                        loss, aux, _, details = forward_loss(model, tr.batch(rr, device), cfg, device)
                        if cfg["event_mask_aux"] and not audited:
                            shared = ([p for p in model.event_detector.parameters() if p.requires_grad]+
                                      [p for p in model.event_fusion.parameters() if p.requires_grad])
                            g_aux, n_aux = gradient_summary(aux, shared)
                            g_ce, n_ce = gradient_summary(details["ce"], shared)
                            _, n_mask = gradient_summary(details["event_mask"], shared)
                            _, n_consistency = gradient_summary(
                                cfg["event_consistency_weight"]*details["event_consistency"], shared)
                            dot = sum((a.float()*c.float()).sum() for a, c in zip(g_aux, g_ce)
                                      if a is not None and c is not None)
                            cosine = float(dot/(n_aux*n_ce).clamp(min=1e-20))
                            ratio = float(n_aux/n_ce.clamp(min=1e-20))
                            weighted = ratio*cfg["event_aux_weight"]
                            audit = {"unweighted_aux_to_ce_ratio": ratio,
                                     "weighted_aux_to_ce_ratio": weighted,
                                     "cosine_aux_ce": cosine, "aux_norm": float(n_aux),
                                     "ce_norm": float(n_ce), "event_aux_weight": cfg["event_aux_weight"],
                                     "event_mask_loss": float(details["event_mask"]),
                                     "weighted_consistency_loss": float(
                                         cfg["event_consistency_weight"]*details["event_consistency"]),
                                     "event_mask_gradient_norm": float(n_mask),
                                     "weighted_consistency_gradient_norm": float(n_consistency),
                                     "shared_parameter_tensors": len(shared),
                                     "future_fields_in_batch": any(k.startswith("fut") for k in tr.batch(rr[:1], "cpu"))}
                            write_json(out / "event_gradient_audit.json", audit, exclusive=True)
                            if not np.isfinite([ratio, weighted, cosine]).all() or n_aux <= 0 or n_ce <= 0:
                                raise RuntimeError("Event auxiliary has invalid/zero shared gradient")
                            audited = True
                        if model.decoder is not None and not audited:
                            shared = [p for p in model.core.parameters() if p.requires_grad]
                            gradients = torch.autograd.grad(aux, shared, allow_unused=True, retain_graph=True)
                            finite = all(g is None or bool(torch.isfinite(g).all()) for g in gradients)
                            nonzero = sum(g is not None and bool(g.abs().max() > 0) for g in gradients)
                            names = [n for n, p in model.core.named_parameters() if p.requires_grad]
                            lc_nonzero = sum(g is not None and bool(g.abs().max() > 0)
                                             for n, g in zip(names, gradients)
                                             if n.startswith(("embed.", "backbone.", "films.", "patch.", "encoder.")))
                            write_json(out / "gradient_audit.json", {"shared_nonzero_tensors": int(nonzero),
                                       "lightcurve_path_nonzero_tensors": int(lc_nonzero), "finite": finite})
                            if not finite or nonzero == 0 or lc_nonzero == 0:
                                raise RuntimeError("Auxiliary loss has no finite nonzero gradient to shared encoder")
                            audited = True
                        step(loss, model, opt)
                        scheduler.step()
                        sums += np.array([float(loss), float(aux)])*len(rr)
                        total_updates += 1
                    _, val = predict(model, va, val_rows, cfg, device)
                    primary = val[str(cfg["primary_horizon"])]["ap"]
                    if primary is None:
                        if not args.smoke:
                            raise ValueError("Primary validation cohort lacks both classes")
                        primary = -val["mean_loss"]
                    writer.writerow([ep+1, sums[0]/len(rows), sums[1]/len(rows), val["48"]["ap"],
                                     val["480"]["ap"], val["mean_aux_loss"], time.time()-t0])
                    curve.flush()
                    print("epoch=%d train=%.6f AP48=%s AP480=%s elapsed=%.1fs" %
                          (ep+1, sums[0]/len(rows), val["48"]["ap"], val["480"]["ap"], time.time()-t0), flush=True)
                    if primary > best:
                        best, bad = primary, 0
                        torch.save({"stage": "train", "state": model.state_dict(), "epoch": ep+1,
                                    "config": cfg, "best_validation_score": best}, out / "best.pt")
                    else:
                        bad += 1
                    if cfg["patience"] > 0 and bad >= cfg["patience"]:
                        break
            finally:
                curve.close()
            chosen = load_checkpoint(out / "best.pt")
            model.load_state_dict(chosen["state"], strict=True)
            p, val = predict(model, va, val_rows, cfg, device)
            export_predictions(out, "val", va, val_rows, p, val)
            status.update({"best_epoch": chosen["epoch"], "best_sha256": digest(out / "best.pt"),
                           "updates": total_updates, "extra_updates": cfg["warmup_extra_updates"]})
        status.update({"status": "COMPLETE", "elapsed_s": time.time()-t0, "finished_unix": time.time()})
        write_json(out / "run.json", status)
        print("COMPLETE (no test evaluation): %s" % out, flush=True)
    except Exception as exc:
        status.update({"status": "FAILED", "error": repr(exc), "finished_unix": time.time()})
        write_json(out / "run.json", status)
        raise


def run_evaluation(args, device):
    if args.run_dir is None or args.selection is None:
        raise ValueError("Evaluation requires --run-dir and a frozen --selection file")
    run = Path(args.run_dir).resolve()
    metadata = read_json(run / "run.json")
    if metadata["status"] != "COMPLETE" or metadata["is_smoke"] or metadata["stage"] != "train":
        raise ValueError("Only completed nonsmoke trained runs can enter confirmation")
    selection = read_json(args.selection)
    pinned = next((r for r in selection["runs"] if r["run_id"] == metadata["run_id"]), None)
    checkpoint_file = metadata.get("checkpoint_file", "best.pt")
    if pinned is None or pinned["checkpoint_sha256"] != digest(run / checkpoint_file):
        raise ValueError("Run/checkpoint not pinned in selection")
    if pinned["run_json_sha256"] != digest(run / "run.json"):
        raise ValueError("Run metadata differs from frozen selection")
    if metadata["source_manifest"] != source_manifest():
        raise ValueError("Use the original source snapshot for checkpoint evaluation")
    cfg = metadata["config"]
    seed_everything(cfg["seed"])
    if (run / "predictions" / "test.npz").exists():
        raise FileExistsError("Test prediction artifact already exists")
    if cfg["arch"] == "history_gbdt":
        from .history_gbdt import confirm
        confirm(run, metadata, args.selection)
        return
    model = ExperimentModel(cfg, metadata["plm_path"]).to(device)
    model.load_state_dict(load_checkpoint(run / checkpoint_file)["state"], strict=True)
    split = Split(Path(metadata["unified"]) / metadata["dataset"] / "test", cfg["label_task"],
                  metadata["flags"], lightcurve=cfg["arch"] != "history",
                  event_sequence=cfg["event_sequence"], event_mask=cfg["event_mask_aux"])
    rows = split.valid
    p, report = predict(model, split, rows, cfg, device)
    export_predictions(run, "test", split, rows, p, report)
    write_json(run / "test_evaluation.json", {"selection_sha256": digest(args.selection),
                                             "checkpoint_sha256": pinned["checkpoint_sha256"],
                                             "completed_unix": time.time()}, exclusive=True)
    # Do not change the metadata hash pinned in the selection.
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "pretrain", "evaluate"])
    parser.add_argument("--config")
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--unified")
    parser.add_argument("--dataset", default="kepler")
    parser.add_argument("--output-root", default=str(PACKAGE_ROOT / "outputs"))
    parser.add_argument("--run-id")
    parser.add_argument("--plm-path")
    parser.add_argument("--subset")
    parser.add_argument("--flags")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--arch", choices=["legacy", "small", "history"])
    parser.add_argument("--aux-weight", type=float)
    parser.add_argument("--pretrain-steps", type=int)
    parser.add_argument("--warmup-extra-updates", type=int)
    parser.add_argument("--init-from")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--run-dir")
    parser.add_argument("--selection")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; do not silently run a full experiment on CPU")
    device = torch.device(args.device)
    if args.stage == "evaluate":
        run_evaluation(args, device)
    else:
        if not args.config:
            parser.error("train/pretrain require --config")
        cfg = configuration(args)
        seed_everything(cfg["seed"])
        run_training(args, cfg, device)


if __name__ == "__main__":
    main()
