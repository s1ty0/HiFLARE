"""Matched-input DLinear and PatchTST controls on the development split."""

import argparse
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from fit import verify_mask_adapter
from pilot import common_multiplier, read, sha, shared_features
from resume_scale_after_remount import verify_data_after_remount
import train_scale
from stage_common import seed_everything
from train_scale import train


class DualActivityClassifier(nn.Module):
    def __init__(self, encoder, feature_width):
        super().__init__()
        self.encoder = encoder
        self.encoder.projection = nn.Identity()
        # This adapter receives the same numeric inputs as HiFLARE.
        del self.encoder.text_proj
        self.heads = nn.ModuleDict({
            str(horizon): nn.Sequential(nn.Linear(feature_width + 8, 128), nn.ReLU(), nn.Linear(128, 2))
            for horizon in (48, 480)
        })

    def forward(self, light_curve, recent, long_term):
        feature = self.encoder(light_curve.transpose(1, 2))
        fused = torch.cat((feature, torch.log1p(recent.clamp_min(0)), long_term), dim=1)
        return {int(horizon): projection(fused) for horizon, projection in self.heads.items()}


def prepare_control(architecture, root, corpus, subset, labels, probe_rows):
    release = root / "A/03_专利/EXP-PHI5-20261026-v1/release"
    sys.path[:0] = [str(release / name) for name in ("src", "vendor/gf", "vendor")]
    from nif.data import Split

    library = root / "StellarFcast-main/TS-LibProejct"
    sys.path.insert(0, str(library))
    cfg = SimpleNamespace(task_name="classification", seq_len=512, pred_len=1,
                          enc_in=4, num_class=2, moving_avg=25, text_emb_dim=1,
                          d_model=128, d_ff=256, e_layers=2, n_heads=8, dropout=0.1,
                          factor=1, activation="gelu")
    cls = importlib.import_module("models." + architecture).Model
    encoder = cls(cfg)
    width = encoder.projection.in_features
    model = DualActivityClassifier(encoder, width).cuda()
    source, target = Split(corpus / "train"), Split(corpus / "val")
    first = source.batch(probe_rows, "cuda")
    photometry, missing, y48 = shared_features(corpus / "train", probe_rows, labels)
    assert first["x4"].shape == (len(probe_rows), 4, 512)
    assert first["hist"].shape == (len(probe_rows), 5) and first["act"].shape == (len(probe_rows), 3)
    np.testing.assert_array_equal(first["x4"][:, 0].cpu().numpy()[~missing], photometry[~missing])
    np.testing.assert_array_equal(first["x4"][:, 2].cpu().numpy().astype(bool), missing)
    np.testing.assert_array_equal(first["y48"].cpu().numpy(), y48)

    def forward(dataset, rows):
        batch = dataset.batch(rows, "cuda")
        logits = model(batch["x4"], batch["hist"], batch["act"])
        return logits, {48: batch["y48"], 480: batch["y480"]}

    def audit():
        logits, _ = forward(source, probe_rows)
        assert all(p.shape == (len(probe_rows), 2) and torch.isfinite(p).all() for p in logits.values())
        return {"same_split_loader": True, "verified_flux_mask_and_48_labels": True,
                "photometric_channels": 4, "history_features": 5, "rate_features": 3,
                "heads": [48, 480], "checked_rows": len(probe_rows)}

    sizes = {"total": sum(p.numel() for p in model.parameters()),
             "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    return (model, sizes, source, target, forward, audit, None, 64, 1e-4, 1.0,
            common_multiplier(64), architecture + " with the common four channels, numeric histories and dual activity targets",
            0.0, (48, 480))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--architecture", choices=("DLinear", "PatchTST"), required=True)
    cli.add_argument("--check", action="store_true")
    arg = cli.parse_args()
    root, reference, run = (getattr(arg, key).resolve(strict=True) for key in ("root", "reference", "run"))
    run.relative_to(root / "PASP-HiFALRE/runs")
    artifact = read(reference / "hiflare-25-s42/run.json")
    known = artifact["identity"]
    assert not artifact["test_opened"] and known["fraction"] == "25" and known["seed"] == 42
    assert known["steps_per_epoch"] == 6838 and known["precision"] == "fp32" and known["heads"] == [48, 480]
    code = run.parent / "code"
    verify_mask_adapter(reference / "code/train_scale.py", code / "train_scale.py")
    for name in ("pilot.py", "prepare.py"):
        assert sha(code / name) == known["code_sha256"][name]
    for name in ("data_contract.json", "train25.npy", "val_full.npy"):
        assert sha(run / "data" / name) == sha(reference / "data" / name)
    library = root / "StellarFcast-main/TS-LibProejct"
    meta = {"architecture": arg.architecture, "depth": 2 if arg.architecture == "PatchTST" else None,
            "adapter_sha256": sha(Path(__file__)), "tslib_model_sha256": sha(library / "models" / (arg.architecture + ".py")),
            "reference_train_scale_sha256": known["code_sha256"]["train_scale.py"],
            "reference_epoch1_scores_sha256": sha(reference / "hiflare-25-s42/validation_6838.npz"),
            "matched_inputs": "4 photometric channels plus the same 5 recent and 3 long-term features",
            "history_fusion": "concatenation with projected flux features at both classification heads",
            "budget": "first completed epoch at 25 per cent, seed 42", "test_opened": False}
    def prepare(project, corpus, rows, labels, probe):
        return prepare_control(arg.architecture, project, corpus, rows, labels, probe)

    def verify_development_data(project, run_dir, corpus, fraction, validation):
        rows, valid, digest, _, _ = verify_data_after_remount(project, run_dir, corpus, fraction, validation)
        assert digest == known["data_contract_sha256"]
        return rows, valid, digest

    train_scale.verify_data = verify_development_data
    if arg.check:
        corpus = root / "unified/kepler"
        rows, _, _ = verify_development_data(root, run, corpus, "25", "full")
        y = np.load(corpus / "train/y48.npy", mmap_mode="r")
        seed_everything(42)
        settings = prepare(root, corpus, rows, y, rows[:16])
        print({"status": "PASS", "architecture": arg.architecture, "sizes": settings[1], **settings[5]()})
    else:
        train(root, run, "hiflare", "25", 42, 1, False, prepare_hiflare=prepare, run_metadata=meta)

