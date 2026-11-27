"""User-run synthetic interface checks, followed by the separate real-data smoke commands."""
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from .common import PACKAGE_ROOT, read_json, seed_everything
from .data import Split, masked_photometry
from .models import ExperimentModel
from .reconstruction import Decoder, reconstruction_loss


def main():
    seed_everything(42)
    cfg = read_json(PACKAGE_ROOT / "configs" / "base.json")
    cfg.update({"arch": "small", "aux": "morph"})
    model = ExperimentModel(cfg).eval()
    x = torch.zeros(2, 4, 512)
    t = torch.linspace(0, 1, 512)
    x[:, 0] = t
    x[:, 1] = t
    h, a = torch.zeros(2, 5), torch.zeros(2, 3)
    outputs = model(x, h, a)
    assert outputs[0].shape == (2, 2) and outputs[2].shape == (2, 512)
    # Test the actual loader/model boundary with changed future artifacts.
    with tempfile.TemporaryDirectory(prefix="nif_smoke_") as temporary:
        d = Path(temporary)
        np.save(d / "X.npy", x[:, 0:1].numpy())
        np.save(d / "Xhat.npy", x[:, 1:2].numpy())
        np.save(d / "mask.npy", np.zeros((2, 512), dtype=np.uint8))
        np.save(d / "history.npy", np.zeros((2, 5), dtype=np.float32))
        for horizon in (48, 480):
            np.save(d / ("y%d.npy" % horizon), np.array([0, 1]))
        np.savez(d / "events.npz", past_total=np.array([2., 3.]), obs_span=np.array([20., 40.]),
                 fut_cnt=np.array([0, 1]), fut_dt=np.zeros((2, 2)))
        first = Split(d).batch(np.arange(2), "cpu")
        before = model(first["x4"], first["hist"], first["act"])[0].detach().clone()
        np.savez(d / "events.npz", past_total=np.array([2., 3.]), obs_span=np.array([20., 40.]),
                 fut_cnt=np.array([999, 999]), fut_dt=np.ones((2, 2))*999)
        for horizon in (48, 480):
            np.save(d / ("y%d.npy" % horizon), np.array([1, 0]))
        after = Split(d).batch(np.arange(2), "cpu")
        assert torch.equal(first["hist"], after["hist"]) and torch.equal(first["act"], after["act"])
        assert torch.equal(before, model(after["x4"], after["hist"], after["act"])[0].detach())
    ordinary, morph = Decoder(128, "ordinary"), Decoder(128, "morph")
    assert sum(p.numel() for p in ordinary.parameters()) == sum(p.numel() for p in morph.parameters())
    loss = reconstruction_loss(outputs[2], x[:, 0], x[:, 2] == 0)
    grad = torch.autograd.grad(loss, model.core.patch.weight, retain_graph=True)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    zero = reconstruction_loss(outputs[2], x[:, 0], torch.zeros(2, 512, dtype=torch.bool))
    assert zero.item() == 0
    poisoned = x[:, 0].clone()
    poisoned[:, 10] = 10000
    observed = torch.ones(2, 512, dtype=torch.bool)
    observed[:, 10] = False
    assert torch.equal(reconstruction_loss(outputs[2], poisoned, observed),
                       reconstruction_loss(outputs[2], x[:, 0], observed))
    rng = np.random.RandomState(7)
    masked, hidden = masked_photometry(x, rng)
    assert hidden.any() and bool((masked[:, 2][hidden] == 1).all())
    assert bool((masked[:, 0][hidden] == 0).all())
    # Counterfactual hidden targets cannot change the rebuilt interpolation.
    changed = x.clone()
    changed[:, 0][hidden] += 100
    changed[:, 1] += 1000  # Original Xhat must also be ignored during rebuilding.
    masked2, hidden2 = masked_photometry(changed, np.random.RandomState(7))
    assert torch.equal(hidden, hidden2) and torch.equal(masked, masked2)
    print(json.dumps({"status": "PASS", "checks": ["forward shapes", "loader/model future-mutation guard",
          "decoder parameter match", "auxiliary encoder gradient", "missing-target exclusion",
          "mask-channel rebuild", "hidden-target/interpolation counterfactual"]}, indent=2))


if __name__ == "__main__":
    main()
