"""Matched-parameter dictionary decoders: numerical control vs morphology prior.

This is a phenomenological pilot, not the exact Davenport template or magnetic PINN.
Point-sampled grids are the default. No flux-to-energy conversion is performed.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def dictionaries(kind, length=512, centers=16, widths=(2., 4., 8., 16.),
                 cadence_min=29.4244, exposure_min=None):
    t = torch.arange(length, dtype=torch.float32)
    c = torch.linspace(0, length-1, centers)
    w = torch.tensor(widths, dtype=torch.float32)
    offsets = torch.zeros(1)
    if exposure_min is not None:
        if exposure_min <= 0 or exposure_min > cadence_min:
            raise ValueError("Exposure must be an audited duration, 0 < exposure <= cadence")
        # Boxcar approximation; not an exact Kepler shutter/readout response.
        offsets = ((torch.arange(9, dtype=torch.float32)+0.5)/9-0.5)*float(exposure_min)/cadence_min
    sampled = t[:, None]+offsets[None]
    bg = torch.stack([torch.cos(math.pi*j*sampled/(length-1)).mean(dim=-1) for j in range(8)])
    if kind == "ordinary":
        # K arbitrary signed hat coefficients. No flare morphology/positivity prior.
        cc = torch.linspace(0, length-1, centers*len(widths))
        spacing = (length-1)/max(1, len(cc)-1)
        atoms = (1-(sampled[None]-cc[:, None, None]).abs()/spacing).clamp(min=0).mean(dim=-1)
    else:
        cc = c.repeat_interleave(len(w))
        ww = w.repeat(centers)
        dt = t[None, :, None]+offsets[None, None]-cc[:, None, None]
        if kind == "symmetric_positive":
            shapes = torch.exp(-dt.abs()/ww[:, None, None])
        else:
            # Peak-centred empirical fast-rise/slow-decay family. Ratio is a hypothesis.
            shapes = torch.exp(torch.where(dt < 0, dt/(0.25*ww[:, None, None]), -dt/ww[:, None, None]))
        atoms = shapes.mean(dim=-1)
    atoms = atoms / atoms.max(dim=1, keepdim=True).values.clamp(min=1e-8)
    return bg, atoms


class Decoder(nn.Module):
    def __init__(self, d, kind, hidden=128, cadence_min=29.4244, exposure_min=None):
        super().__init__()
        if kind not in ("ordinary", "morph", "signed_morph", "symmetric_positive"):
            raise ValueError("Unknown decoder")
        self.kind = kind
        bg, atoms = dictionaries(kind, cadence_min=cadence_min, exposure_min=exposure_min)
        self.register_buffer("background_basis", bg)
        self.register_buffer("event_basis", atoms)
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, len(bg)+len(atoms)))
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        coeff = self.net(z)
        bg_coeff, event_coeff = coeff[:, :8], coeff[:, 8:]
        if self.kind in ("morph", "symmetric_positive"):
            event_coeff = F.softplus(event_coeff-4.0)
        background = bg_coeff @ self.background_basis
        event = event_coeff @ self.event_basis
        return background+event, {"background": background, "event": event}


def reconstruction_loss(pred, target, observed):
    """Observed-only, per-window mean Huber loss. Entirely missing windows contribute zero."""
    weight = observed.to(pred.dtype)
    count = weight.sum(dim=1)
    valid = count > 0
    per_window = (F.smooth_l1_loss(pred.float(), target.float(), reduction="none")*weight).sum(dim=1)
    if not valid.any():
        return pred.sum()*0
    return (per_window[valid]/count[valid]).mean()
