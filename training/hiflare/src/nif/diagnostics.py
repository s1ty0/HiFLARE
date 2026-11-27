"""User-run validation-only curves and reconstruction plots, with figure hashes."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .common import digest, load_checkpoint, read_json, source_manifest, write_json
from .data import Split
from .models import ExperimentModel
from .run import amp_context


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out", required=True, help="New figure directory; will not overwrite")
    p.add_argument("--reconstruct", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run = Path(a.run_dir).resolve()
    meta = read_json(run / "run.json")
    if meta["status"] != "COMPLETE" or meta["config"]["arch"] == "history_gbdt":
        raise ValueError("Diagnostics needs a completed neural run")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    curve = np.genfromtxt(run / "curve.csv", delimiter=",", names=True)
    curve = np.atleast_1d(curve)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for name in ("val_ap48", "val_ap480"):
        axes[0].plot(curve["epoch"], curve[name], label=name)
    axes[0].set(xlabel="Epoch", ylabel="Validation AP")
    axes[0].legend()
    for name in ("train_loss", "train_aux", "val_aux"):
        axes[1].plot(curve["epoch"], curve[name], label=name)
    axes[1].set(xlabel="Epoch", ylabel="Loss")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=180)
    fig.savefig(out / "curves.pdf")
    plt.close(fig)
    rows_used = []
    if a.reconstruct:
        cfg = meta["config"]
        if cfg["aux"] == "none" or cfg["arch"] == "history":
            raise ValueError("No reconstruction branch in this run")
        if meta["source_manifest"] != source_manifest():
            raise ValueError("Use the original release to load this model")
        device = torch.device(a.device)
        model = ExperimentModel(cfg, meta["plm_path"]).to(device).eval()
        model.load_state_dict(load_checkpoint(run / "best.pt")["state"], strict=True)
        split = Split(Path(meta["unified"]) / meta["dataset"] / "val", cfg["label_task"], meta["flags"])
        with np.load(run / "predictions" / "val.npz") as f:
            eligible = f["rows"]
        # Fixed row-order selection, not selected by future positivity or best model fit.
        rows = eligible[np.linspace(0, len(eligible)-1, min(4, len(eligible))).astype(int)]
        rows_used = rows.tolist()
        b = split.batch(rows, device)
        with torch.no_grad(), amp_context(cfg, device):
            _, _, reconstruction, parts = model(b["x4"], b["hist"], b["act"])
        observed = b["x4"][:, 0].float().cpu().numpy().copy()
        observed[b["x4"][:, 2].cpu().numpy() == 1] = np.nan
        fig, axes = plt.subplots(len(rows), 1, figsize=(10, 2.5*len(rows)), squeeze=False)
        for i, row in enumerate(rows):
            ax = axes[i, 0]
            ax.plot(observed[i], ".", ms=2, label="Observed past flux")
            ax.plot(reconstruction[i].float().cpu(), lw=1, label="Reconstruction")
            ax.plot(parts["background"][i].float().cpu(), lw=1, label="Background component")
            ax.plot(parts["event"][i].float().cpu(), lw=1, label="Candidate event component")
            ax.set(title="Validation row %d (past input only)" % row, xlabel="Input cadence", ylabel="Stored flux units")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "past_reconstruction.png", dpi=180)
        fig.savefig(out / "past_reconstruction.pdf")
        plt.close(fig)
    write_json(out / "figure_record.json", {"run_id": meta["run_id"], "validation_only": True,
               "rows": rows_used, "selection_rule": "uniform deterministic row-order positions",
               "source_manifest": source_manifest(),
               "files": {f.name: digest(f) for f in sorted(out.iterdir()) if f.suffix in (".png", ".pdf")}}, exclusive=True)
    print("Saved figures and hashes: %s" % out)


if __name__ == "__main__":
    main()
