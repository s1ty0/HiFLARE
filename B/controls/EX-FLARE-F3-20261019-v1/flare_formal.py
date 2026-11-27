"""Full official FLARE under the fixed S48 input contract: adaptation smoke only.

No test split is instantiated.  The run uses the real training subset and a
fixed, deterministic validation subset; it is a resource/module/learning-signal
check, not a formal comparison or a final model.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from stage_common import (VERSION, array_digest, environment, metrics, read_json,
                          seed_everything, sha256_file, source_manifest, state_digest,
                          verify_package, write_json)
from flare_adapter import (CADENCE_MIN, UnifiedOfficialData, construct, load_mapping,
                           smoke_rows, val_rows, verify_official)

RECIPES = {"native": 1.0e-5, "matched": 1.0e-4}


def _forward(model, inputs):
    # Match official LC_classification.py: pure fp32, no autocast.  bf16 autocast
    # breaks P_tuning_prompt_emb's in-place index_put (float destination vs bf16 source).
    return model(*inputs)


def predict(model, data, rows, batch):
    model.eval()
    probabilities = []
    with torch.no_grad():
        for offset in range(0, len(rows), batch):
            inputs, _ = data.batch(rows[offset:offset + batch], "cuda")
            logits = _forward(model, inputs)
            probabilities.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
    probability = np.concatenate(probabilities)
    labels = np.asarray(data.y[48][rows], dtype=np.int64)
    return probability, metrics(labels, probability)


def _grad_group(loss, params, retain=True):
    params = [p for p in params if p.requires_grad]
    if not params:
        return {"tensors": 0, "finite": False, "norm": None}
    grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=retain)
    norm = 0.0
    finite = True
    for grad in grads:
        if grad is None:
            continue
        if not torch.isfinite(grad).all():
            finite = False
        norm += float(grad.detach().float().pow(2).sum())
    return {"tensors": len(params), "finite": finite, "norm": float(np.sqrt(norm))}


def audit_modules(model, inputs, labels):
    network = model.model
    calls = {}
    handles = []
    for key, module in (("trend", network.trend_layer),
                        ("record_fusion", network.NoiseFlareFusion),
                        ("timestamp", network.timestamp_embedding),
                        ("soft_prompt", network.prompt_encoder)):
        def capture(module, arguments, output, name=key):
            calls[name] = list(output.shape)
        handles.append(module.register_forward_hook(capture))

    def capture_sequence(module, arguments, keywords):
        calls["large_model_input"] = list(keywords["inputs_embeds"].shape)

    handles.append(network.tslm_model.register_forward_pre_hook(capture_sequence, with_kwargs=True))
    try:
        logits = _forward(model, inputs)
        loss = F.cross_entropy(logits.float(), labels, label_smoothing=0.1)
        groups = {
            "prompt_encoder": network.prompt_encoder.parameters(),
            "record_fusion": network.NoiseFlareFusion.parameters(),
            "classification": network.classify_head.parameters(),
            "lora": [p for name, p in network.tslm_model.named_parameters() if "lora_" in name],
        }
        gradients = {}
        for index, (name, params) in enumerate(groups.items()):
            gradients[name] = _grad_group(loss, params, retain=index + 1 < len(groups))
    finally:
        for handle in handles:
            handle.remove()

    model.eval()
    with torch.no_grad():
        normal = _forward(model, inputs).float()
        changed = list(inputs)
        changed[4] = torch.ones_like(changed[4])
        mutated = _forward(model, changed).float()
        future_error = float((normal - mutated).abs().max())
        changed = list(inputs)
        changed[2] = torch.zeros_like(changed[2])
        record_changed = _forward(model, changed).float()
        record_error = float((normal - record_changed).abs().max())
    model.train()

    expected = {"trend": [inputs[0].shape[0], 64, 768],
                "record_fusion": [inputs[0].shape[0], 64, 768],
                "timestamp": [inputs[0].shape[0], 64, 768], "soft_prompt": [4, 768]}
    shape = {key: calls.get(key) for key in expected}
    for key, value in expected.items():
        if shape[key] != value:
            raise ValueError("Official module %s produced %s, expected %s" % (key, shape[key], value))
    if calls.get("large_model_input", [None, None])[1] != 359:
        raise ValueError("Official token layout differs: %s" % calls.get("large_model_input"))
    for name, value in gradients.items():
        if not value["finite"] or value["norm"] is None or value["norm"] <= 0:
            raise ValueError("Missing or nonfinite classification gradient in " + name)
    if future_error > 1e-6:
        raise ValueError("The future-label placeholder changes predictions")
    return {"calls": calls, "gradients": gradients,
            "future_label_mutation_max_error": future_error,
            "in_window_record_mutation_max_error": record_error,
            "fusion_hidden_width": 8192, "test_opened": False}


def train(project, output, contract_path, bert, recipe, updates, batch, val_count,
          seed, label_smoothing):
    package = Path(__file__).resolve().parent
    verify_package(package)
    verify_official(project)
    contract = read_json(contract_path)
    if not contract.get("core_pass") or contract.get("test_opened"):
        raise ValueError("Input contract has not passed; do not start training")
    mapping, _ = load_mapping(contract_path)
    data_root = Path(project) / "unified/kepler"
    train_data = UnifiedOfficialData(data_root / "train", mapping)
    val_data = UnifiedOfficialData(data_root / "val", mapping)
    rows_path = data_root / "train/sub_idx25.npy"
    if sha256_file(rows_path) != contract["train_subset"]["sha256"]:
        raise ValueError("Training subset changed after the input contract")
    order = smoke_rows(train_data, rows_path, updates, batch, seed)
    evals = val_rows(val_data.n, val_count)

    run = Path(output) / "runs" / ("flare_h48_%s_s%d_formal" % (recipe, seed))
    run.mkdir(parents=True, exist_ok=False)
    config = {
        "model": "original FLARE MYModel", "horizon": 48, "loss": "CE48 only",
        "label_smoothing": label_smoothing, "recipe": recipe, "lr": RECIPES[recipe],
        "optimizer": "AdamW", "weight_decay": 0.01, "warmup_fraction": 0.05,
        "clip_norm": 1.0, "precision": "fp32 (official LC_classification.py; no autocast)",
        "batch": batch, "updates": updates,
        "train_rows_presented": int(len(order)), "val_rows": int(len(evals)),
        "seed": seed, "cadence_min": CADENCE_MIN,
        "selection": "best natural-val AP48 on the fixed 20000-row validation subset",
        "id_process_type": "same (shared-ID adaptation)", "flare_process_type": "FE",
        "ifLoRA": True, "ifP_tuning": True, "ifNorm": False,
        "cohort_split": "existing 2736/342/342 star-isolated split; test not opened",
        "is_smoke": False, "formal_comparison": True,
    }
    record = {"status": "STARTED", "stage": "flare_s48_formal", "version": VERSION,
              "config": config, "test_opened": False, "is_smoke": False,
              "formal_comparison": True,
              "contract_sha256": sha256_file(contract_path),
              "official_sources": str(verify_official(project).resolve()),
              "source_manifest": source_manifest(package), "environment": environment(),
              "started_unix": time.time()}
    write_json(run / "run.json", record)
    write_json(run / "config.json", config)
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one CUDA device")
        seed_everything(seed)
        model, model_meta = construct(project, bert)
        parameters = {"total": sum(p.numel() for p in model.parameters()),
                      "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
        if parameters["trainable"] <= 0:
            raise ValueError("No trainable parameters")
        record.update(parameters=parameters, initial_state_sha256=state_digest(model.state_dict()),
                      model=model_meta)
        write_json(run / "run.json", record)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=config["lr"], weight_decay=config["weight_decay"])
        warmup = max(1, int(config["warmup_fraction"] * updates))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))
        best_ap, best_step, best_state = -float("inf"), 0, None
        started = time.time()
        evaluated = False
        model.train()
        with (run / "curve.csv").open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["step", "train_loss", "val_ap", "val_auroc", "elapsed_s"])
            total_loss = 0.0
            window_steps = 0
            for step in range(1, updates + 1):
                model.train()
                selected = order[(step - 1) * batch:step * batch]
                inputs, labels = train_data.batch(selected, "cuda")
                if step == 1:
                    audit = audit_modules(model, inputs, labels)
                    write_json(run / "module_audit.json", audit, exclusive=True)
                    record["module_audit_sha256"] = sha256_file(run / "module_audit.json")
                    write_json(run / "run.json", record)
                logits = _forward(model, inputs)
                loss = F.cross_entropy(logits.float(), labels, label_smoothing=label_smoothing)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                if not torch.isfinite(norm):
                    raise FloatingPointError("Nonfinite gradient")
                optimizer.step()
                scheduler.step()
                total_loss += float(loss)
                window_steps += 1
                if step % 100 == 0 or step == updates:
                    probability, report = predict(model, val_data, evals, batch)
                    mean_loss = total_loss / window_steps
                    writer.writerow([step, mean_loss, report["ap"], report["auroc"],
                                     time.time() - started])
                    handle.flush()
                    print("recipe=%s step=%d/%d loss=%.6f val_AP48=%s val_AUROC48=%s elapsed=%.1fs" %
                          (recipe, step, updates, mean_loss, report["ap"], report["auroc"],
                           time.time() - started), flush=True)
                    evaluated = True
                    if report["ap"] is not None and report["ap"] > best_ap:
                        best_ap, best_step = report["ap"], step
                        best_state = {name: value.detach().cpu().clone()
                                      for name, value in model.state_dict().items()}
                    total_loss = 0.0
                    window_steps = 0
        if best_state is None:
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
            best_step = updates
        model.load_state_dict(best_state, strict=True)
        probability, report = predict(model, val_data, evals, batch)
        np.savez_compressed(run / "val.npz", rows=evals,
                            kid=np.asarray(val_data.kid[evals], dtype=str),
                            y=np.asarray(val_data.y[48][evals]), p=probability)
        write_json(run / "val_metrics.json", report, exclusive=True)
        torch.save({"stage": "flare_s48_formal", "state": best_state,
                    "step": best_step, "config": config, "version": VERSION,
                    "official_sources": record["official_sources"]}, run / "best.pt")
        record.update(status="COMPLETE", best_step=best_step, best_val_ap=best_ap,
                      best_sha256=sha256_file(run / "best.pt"),
                      val_sha256=sha256_file(run / "val.npz"),
                      val_metrics=report, rows_presented=int(len(order)),
                      epochs_equivalent=float(len(order) / max(len(np.load(rows_path)), 1)),
                      elapsed_s=time.time() - started,
                      peak_gpu_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                      finished_unix=time.time())
        write_json(run / "run.json", record)
        print("FLARE_FORMAL_COMPLETE: " + str(run), flush=True)
    except Exception as error:
        record.update(status="FAILED", error=repr(error), finished_unix=time.time())
        write_json(run / "run.json", record)
        raise


def verify(project, run):
    package = Path(__file__).resolve().parent
    verify_package(package)
    verify_official(project)
    run = Path(run)
    record = read_json(run / "run.json")
    if record["status"] != "COMPLETE" or record["test_opened"] is not False:
        raise ValueError("Run is incomplete or test was opened")
    if record["official_sources"] != str(verify_official(project).resolve()):
        raise ValueError("Official source path changed")
    if sha256_file(run / "best.pt") != record["best_sha256"]:
        raise ValueError("Checkpoint changed")
    if sha256_file(run / "val.npz") != record["val_sha256"]:
        raise ValueError("Validation predictions changed")
    with np.load(run / "val.npz", allow_pickle=False) as archive:
        y = archive["y"]
        p = archive["p"]
    recomputed = metrics(y, p)
    if abs(recomputed["ap"] - record["val_metrics"]["ap"]) > 1e-10:
        raise ValueError("Stored AP does not match validation predictions")
    if record["config"]["updates"] != record["rows_presented"] // record["config"]["batch"]:
        raise ValueError("Update budget differs")
    print("FLARE_SMOKE_VERIFIED: " + str(run), flush=True)


def compare(project, output):
    package = Path(__file__).resolve().parent
    verify_package(package)
    runs = sorted((Path(output) / "runs").glob("flare_h48_*_s42"))
    if len(runs) != 2:
        raise ValueError("Expected exactly two smoke recipes")
    records = [read_json(run / "run.json") for run in runs]
    for record in records:
        if record["status"] != "COMPLETE" or record["test_opened"] is not False:
            raise ValueError("A smoke run is incomplete or opened test")
    if len({record["initial_state_sha256"] for record in records}) != 1:
        raise ValueError("Smoke recipes did not share the same initial weights")
    summary = {"version": VERSION, "test_opened": False, "is_smoke": False,
               "formal_comparison": True,
               "selection": "Best AP48 per smoke recipe; not a model-selection decision",
               "models": []}
    for run, record in zip(runs, records):
        summary["models"].append({
            "recipe": record["config"]["recipe"], "lr": record["config"]["lr"],
            "updates": record["config"]["updates"], "val_rows": record["config"]["val_rows"],
            "metrics": record["val_metrics"], "best_step": record["best_step"],
            "parameters": record["parameters"], "elapsed_s": record["elapsed_s"],
            "peak_gpu_allocated_bytes": record["peak_gpu_allocated_bytes"],
            "run_path": str(run), "best_sha256": record["best_sha256"],
        })
    summary["same_initial_state_sha256"] = records[0]["initial_state_sha256"]
    destination = Path(output) / "comparisons"
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "summary.json", summary)
    lines = ["# FLARE S48 adaptation smoke (not a formal comparison)", "",
             "|LR recipe|AP48|AUROC48|best step|seconds|peak GiB|",
             "|---|---:|---:|---:|---:|---:|"]
    for row in summary["models"]:
        m = row["metrics"]
        ap = "NA" if m["ap"] is None else "%.6f" % m["ap"]
        auroc = "NA" if m["auroc"] is None else "%.6f" % m["auroc"]
        lines.append("|%s (%.0e)|%s|%s|%d|%.1f|%.2f|" % (
            row["recipe"], row["lr"], ap, auroc, row["best_step"],
            row["elapsed_s"], row["peak_gpu_allocated_bytes"] / 2 ** 30))
    lines += ["", "Both recipes use the same seed-42 initial weights and the same fixed rows.",
              "This is a module/resource/learning-signal check only. Ours-48, formal budgets,",
              "multi-seed runs and the sealed test evaluation remain pending."]
    (destination / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("FLARE_SMOKE_COMPARISON_COMPLETE", flush=True)


def seal(output):
    base = Path(output)
    lines = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix in (".pt", ".npz", ".npy", ".log") or path.name in (
                "ARTIFACT_MANIFEST.sha256", "stage_status.json", "stage.pid"):
            continue
        if "logs" in path.relative_to(base).parts:
            continue
        lines.append(sha256_file(path) + "  " + path.relative_to(base).as_posix())
    (base / "ARTIFACT_MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="ascii")
    print("FLARE_F1_ARTIFACTS_SEALED", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "verify", "compare", "seal"))
    parser.add_argument("--project", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--contract")
    parser.add_argument("--bert")
    parser.add_argument("--recipe", choices=tuple(RECIPES), default="native")
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--val-rows", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--run")
    args = parser.parse_args()
    if args.command == "train":
        if not args.contract:
            parser.error("train requires --contract")
        if args.updates < 1 or args.batch < 1 or args.val_rows < 2:
            parser.error("Invalid budget")
        train(args.project, args.output, args.contract, args.bert, args.recipe,
              args.updates, args.batch, args.val_rows, args.seed, args.label_smoothing)
    elif args.command == "verify":
        if not args.run:
            parser.error("verify requires --run")
        verify(args.project, args.run)
    elif args.command == "compare":
        compare(args.project, args.output)
    else:
        seal(args.output)


if __name__ == "__main__":
    main()
