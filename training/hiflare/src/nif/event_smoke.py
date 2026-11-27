"""User-run synthetic checks for event-conditioned v2; no real data are opened."""
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from .common import PACKAGE_ROOT, read_json, seed_everything
from .data import Split
from .models import ExperimentModel
from .run import event_auxiliary


def synthetic_directory(path, future_value=0, wlabel_flip=False):
    n = 3
    x = np.zeros((n, 1, 512), dtype=np.float32)
    xh = np.zeros_like(x)
    mask = np.zeros((n, 512), dtype=np.uint8)
    w = np.zeros((n, 512), dtype=np.uint8)
    w[0, 100:104] = 1
    w[1, 300:306] = 1
    if wlabel_flip:
        w = 1-w
    np.save(path / "X.npy", x)
    np.save(path / "Xhat.npy", xh)
    np.save(path / "mask.npy", mask)
    np.save(path / "wlabel.npy", w)
    np.save(path / "history.npy", np.zeros((n, 5), dtype=np.float32))
    np.save(path / "kid.npy", np.array(["a", "b", "c"], dtype=object))
    np.save(path / "y48.npy", np.array([0, 1, 0], dtype=np.int64))
    np.save(path / "y480.npy", np.array([1, 1, 0], dtype=np.int64))
    pdt = np.full((n, 64), 1e4, dtype=np.float32)
    pamp = np.zeros((n, 64), dtype=np.float32)
    pcnt = np.array([1, 2, 0], dtype=np.int16)
    pdt[0, 0], pamp[0, 0] = 2., .3
    pdt[1, :2], pamp[1, :2] = [1., 7.], [.2, .4]
    np.savez(path / "events.npz", past_total=np.array([2, 3, 0], dtype=np.int32),
             obs_span=np.array([20., 40., 10.], dtype=np.float32), past_dt=pdt,
             past_amp=pamp, past_cnt=pcnt,
             fut_cnt=np.full(n, future_value, dtype=np.int16),
             fut_dt=np.full((n, 32), float(future_value), dtype=np.float32))


def main():
    seed_everything(42)
    cfg = read_json(PACKAGE_ROOT / "configs" / "base.json")
    cfg.update({"arch": "small", "aux": "none", "event_sequence": True,
                "event_mask_aux": True, "event_consistency_weight": 0.1})
    model = ExperimentModel(cfg).eval()
    with tempfile.TemporaryDirectory(prefix="nif_event_smoke_") as temporary:
        d = Path(temporary)
        synthetic_directory(d)
        split = Split(d, event_sequence=True, event_mask=True)
        batch = split.batch(np.arange(3), "cpu")
        output = model(batch["x4"], batch["hist"], batch["act"], batch["past_dt"],
                       batch["past_amp"], batch["past_valid"])
        assert output[0].shape == (3, 2) and output[1].shape == (3, 2)
        assert output[3]["event_logits"].shape == (3, 512)
        assert torch.isfinite(output[0]).all() and torch.isfinite(output[3]["event_sequence"]).all()
        aux, parts = event_auxiliary(output[3], batch, cfg)
        assert torch.isfinite(aux) and all(torch.isfinite(v) for v in parts.values())

        event_parameters = list(model.event_detector.parameters())+list(model.event_fusion.parameters())
        event_grad = torch.autograd.grad(aux, event_parameters, allow_unused=True, retain_graph=True)
        assert any(g is not None and g.abs().sum() > 0 for g in event_grad)
        ce = torch.nn.functional.cross_entropy(output[0], batch["y48"])
        ce_grad = torch.autograd.grad(ce, event_parameters, allow_unused=True, retain_graph=True)
        assert any(g is not None and g.abs().sum() > 0 for g in ce_grad)

        poisoned_dt = batch["past_dt"].clone()
        poisoned_amp = batch["past_amp"].clone()
        poisoned_dt[~batch["past_valid"]] = 123456.
        poisoned_amp[~batch["past_valid"]] = -99999.
        changed = model(batch["x4"], batch["hist"], batch["act"], poisoned_dt,
                        poisoned_amp, batch["past_valid"])
        assert torch.equal(output[3]["event_sequence"], changed[3]["event_sequence"])

        before = output[0].detach().clone()
        synthetic_directory(d, future_value=31, wlabel_flip=True)
        changed_split = Split(d, event_sequence=True, event_mask=True)
        changed_batch = changed_split.batch(np.arange(3), "cpu")
        after = model(changed_batch["x4"], changed_batch["hist"], changed_batch["act"],
                      changed_batch["past_dt"], changed_batch["past_amp"],
                      changed_batch["past_valid"])[0].detach()
        assert torch.equal(before, after)
        assert not torch.equal(batch["wlabel"], changed_batch["wlabel"])
        assert not any(k.startswith("fut") for k in changed_batch)

    print(json.dumps({"status": "PASS", "checks": [
        "forward shapes and finite no-event row",
        "event auxiliary gradient reaches detector",
        "classification gradient reaches event path",
        "past-event padding exclusion",
        "future-field mutation guard",
        "wlabel target-only mutation guard",
        "count-consistency finite"
    ]}, indent=2))


if __name__ == "__main__":
    main()
