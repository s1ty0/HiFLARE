"""Batch-wise mmap access. No future event arrays enter the model interface."""
from pathlib import Path

import numpy as np
import torch

from .common import array_digest, digest
from gf_data import build_channels
from gf_modules import rate_features


class Split:
    def __init__(self, directory, task="activity", flags=None, load_labels=True, lightcurve=True,
                 event_sequence=False, event_mask=False):
        self.directory = Path(directory)
        self.event_sequence = bool(event_sequence)
        self.event_mask = bool(event_mask)
        self.H = np.load(self.directory / "history.npy", mmap_mode="r")
        with np.load(self.directory / "events.npz") as ev:
            # Future fields are deliberately never accessed here.
            self.N = np.asarray(ev["past_total"], dtype=np.float32)
            self.T = np.asarray(ev["obs_span"], dtype=np.float32)
            self.Pdt = np.asarray(ev["past_dt"], dtype=np.float32) if self.event_sequence else None
            self.Pamp = np.asarray(ev["past_amp"], dtype=np.float32) if self.event_sequence else None
            self.Pcnt = np.asarray(ev["past_cnt"], dtype=np.int64) if self.event_sequence else None
        self.n = len(self.H)
        self.task, self.lightcurve = task, lightcurve
        self.y = None
        self.valid = np.arange(self.n, dtype=np.int64)
        if load_labels:
            old = {h: np.load(self.directory / ("y%d.npy" % h), mmap_mode="r") for h in (48, 480)}
            if task == "activity":
                self.y = old
            elif task == "onset":
                if flags is None:
                    raise ValueError("onset needs aligned E1_onset_flags_<split>.npz")
                flag_file = Path(flags) / ("E1_onset_flags_%s.npz" % self.directory.name)
                with np.load(flag_file) as f:
                    for h in (48, 480):
                        if not np.array_equal(f["y%d" % h], old[h]):
                            raise ValueError("Onset flags do not match activity rows/labels")
                    starts = np.load(self.directory / "t_start.npy", mmap_mode="r")
                    if not np.array_equal(f["start"], starts):
                        raise ValueError("Onset flags do not match t_start row order")
                    # Common, known cohort for both heads. Unknown labels are never set to zero.
                    known = (f["on_known48"] == 1) & (f["on_known480"] == 1)
                    self.valid = np.flatnonzero(known).astype(np.int64)
                    self.y = {h: np.asarray(f["on_new%d" % h], dtype=np.int64) for h in (48, 480)}
            else:
                raise ValueError("Unknown task")
            if any(len(y) != self.n or not np.isin(y, [0, 1]).all() for y in self.y.values()):
                raise ValueError("Invalid labels")
        if lightcurve:
            self.X = np.load(self.directory / "X.npy", mmap_mode="r")
            self.Xh = np.load(self.directory / "Xhat.npy", mmap_mode="r")
            self.M = np.load(self.directory / "mask.npy", mmap_mode="r")
            if self.X.shape != (self.n, 1, 512) or self.Xh.shape != self.X.shape or self.M.shape != (self.n, 512):
                raise ValueError("This release supports aligned 512-cadence arrays only")
            self.W = np.load(self.directory / "wlabel.npy", mmap_mode="r") if self.event_mask else None
            if self.event_mask and (self.W.shape != (self.n, 512) or self.W.dtype != np.uint8):
                raise ValueError("wlabel must be aligned [N,512] uint8")
        if self.H.shape != (self.n, 5) or len(self.N) != self.n or len(self.T) != self.n:
            raise ValueError("Past-input rows/shapes differ")
        if self.event_sequence:
            if (self.Pdt.shape != (self.n, 64) or self.Pamp.shape != (self.n, 64) or
                    self.Pcnt.shape != (self.n,)):
                raise ValueError("Past-event arrays must be aligned [N,64]/[N]")
            if not ((self.Pcnt >= 0).all() and (self.Pcnt <= 64).all()):
                raise ValueError("past_cnt is outside [0,64]")

    def history(self, rows):
        h = torch.from_numpy(np.asarray(self.H[rows], dtype=np.float32).copy())
        a = rate_features(torch.from_numpy(self.N[rows].copy()), torch.from_numpy(self.T[rows].copy()))
        if not torch.isfinite(h).all() or not torch.isfinite(a).all():
            raise ValueError("Nonfinite historical inputs")
        return h, a

    def batch(self, rows, device):
        h, a = self.history(rows)
        out = {"hist": h.to(device), "act": a.to(device)}
        if self.lightcurve:
            x = np.asarray(self.X[rows], dtype=np.float32)
            xh = np.asarray(self.Xh[rows], dtype=np.float32)
            m = np.asarray(self.M[rows])
            if not np.isin(m, [0, 1]).all():
                raise ValueError("mask must use 1=missing, 0=observed")
            m = m.astype(np.uint8)
            if not np.isfinite(x[:, 0][m == 0]).all() or not np.isfinite(xh).all():
                raise ValueError("Observed flux/interpolated flux contains nonfinite values")
            x = np.nan_to_num(x, nan=0.0)
            x[:, 0][m == 1] = 0.0
            out["x4"] = torch.from_numpy(build_channels(x, xh, m)).to(device)
            if self.event_mask:
                wl = np.asarray(self.W[rows], dtype=np.uint8)
                if not np.isin(wl, [0, 1]).all():
                    raise ValueError("wlabel must be binary")
                out["wlabel"] = torch.from_numpy(wl.copy()).to(device)
        else:
            out["x4"] = None
        if self.event_sequence:
            dt = np.asarray(self.Pdt[rows], dtype=np.float32)
            amp = np.asarray(self.Pamp[rows], dtype=np.float32)
            cnt = np.asarray(self.Pcnt[rows], dtype=np.int64)
            valid = np.arange(64)[None, :] < cnt[:, None]
            if (not np.isfinite(dt).all() or not np.isfinite(amp).all() or
                    np.any(dt[valid] < 0) or np.any(np.diff(dt, axis=1)[valid[:, 1:]] < -1e-5)):
                raise ValueError("Invalid past-event values/order")
            out["past_dt"] = torch.from_numpy(dt.copy()).to(device)
            out["past_amp"] = torch.from_numpy(amp.copy()).to(device)
            out["past_valid"] = torch.from_numpy(valid.copy()).to(device)
        if self.y is not None:
            for horizon in (48, 480):
                out["y%d" % horizon] = torch.from_numpy(np.asarray(self.y[horizon][rows], dtype=np.int64).copy()).to(device)
        return out

    def kids(self, rows):
        # Existing object npy is a trusted local artifact. Use the original tu environment.
        return np.load(self.directory / "kid.npy", allow_pickle=True)[rows].astype(str)

    def identity(self, rows):
        files = ["history.npy", "events.npz", "kid.npy"]
        if self.lightcurve:
            files += ["X.npy", "Xhat.npy", "mask.npy"]
        if self.event_mask:
            files += ["wlabel.npy"]
        meta = {name: {"bytes": (self.directory / name).stat().st_size,
                       "mtime_ns": (self.directory / name).stat().st_mtime_ns} for name in files}
        out = {"directory": str(self.directory.resolve()), "task": self.task,
               "event_sequence": self.event_sequence, "event_mask": self.event_mask,
               "n_total": self.n, "n_used": int(len(rows)), "rows_sha256": array_digest(rows),
               "file_metadata": meta, "large_files_fully_hashed": False}
        if self.y is not None:
            out["label_sha256"] = {str(h): array_digest(self.y[h][rows]) for h in (48, 480)}
        if self.event_sequence:
            out["past_event_sha256"] = {
                "past_dt": array_digest(self.Pdt[rows]),
                "past_amp": array_digest(self.Pamp[rows]),
                "past_cnt": array_digest(self.Pcnt[rows]),
            }
        if self.event_mask:
            out["historical_event_target_sha256"] = array_digest(self.W[rows])
        return out


def training_rows(split, subset):
    rows = np.load(subset)
    if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError("Training subset must be an integer vector")
    rows = rows.astype(np.int64)
    if len(rows) != len(np.unique(rows)) or len(rows) == 0 or rows.min() < 0 or rows.max() >= split.n:
        raise ValueError("Training subset is empty, duplicated or out of bounds")
    rows = rows[np.isin(rows, split.valid)]
    if not len(rows):
        raise ValueError("No eligible training rows")
    return rows


def masked_photometry(x4, rng, fraction=0.15, block=8):
    """Hide observed past points, then rebuild ALL four channels.

    Reusing original Xhat would reveal the hidden flux through interpolation.
    No future-time data is used. Pretraining is purely photometric.
    """
    x = x4[:, 0].detach().cpu().numpy().copy()
    m = x4[:, 2].detach().cpu().numpy().astype(np.uint8).copy()
    hidden = np.zeros_like(m, dtype=bool)
    for i in range(len(x)):
        candidates = np.flatnonzero(m[i] == 0)
        if len(candidates) < 4:
            continue
        n = min(len(candidates) - 2, max(1, int(len(candidates)*fraction)))
        blocks = rng.permutation(np.arange(0, 512, block))
        for start in blocks:
            hidden[i, start:start+block] = m[i, start:start+block] == 0
            if int(hidden[i].sum()) >= n:
                break
        positions = np.flatnonzero(hidden[i])
        hidden[i, positions[n:]] = False
        m[i, hidden[i]] = 1
        x[i, m[i] == 1] = 0.0
    xh = np.zeros_like(x)
    grid = np.arange(512)
    for i in range(len(x)):
        visible = m[i] == 0
        if visible.any():
            xh[i] = np.interp(grid, grid[visible], x[i, visible])
    channels = build_channels(x[:, None], xh[:, None], m)
    return torch.from_numpy(channels).to(x4.device), torch.from_numpy(hidden).to(x4.device)
