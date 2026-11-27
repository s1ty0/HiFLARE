"""Shared helpers for the FLARE S48 input-contract and adaptation stage.

All functions are read-only with respect to the project data.  Test arrays are
never opened by this package.
"""
import hashlib
import json
import math
import os
import platform
import sys
from pathlib import Path

import numpy as np

VERSION = "EX-FLARE-F3-20261019-v1"
CADENCE_MIN = 29.4244
SEQ_LEN = 512


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_digest(a):
    a = np.ascontiguousarray(a)
    if a.dtype.hasobject:
        payload = json.dumps(a.astype(str).tolist(), ensure_ascii=False).encode()
    else:
        payload = str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()
    return hashlib.sha256(payload).hexdigest()


def read_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_json(path, obj, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x" if exclusive else "w", encoding="utf-8") as f:
        json.dump(json_safe(obj), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def canonical_kid(value):
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8", "replace")
    s = str(value).strip()
    try:
        f = float(s)
    except (TypeError, ValueError):
        return s
    return str(int(f)) if f.is_integer() else repr(f)


def load_kids(path):
    raw = np.load(path, allow_pickle=True)
    if raw.dtype.kind in "fiu":
        return np.asarray([canonical_kid(x) for x in raw], dtype=object)
    return np.asarray([canonical_kid(x) for x in raw.astype(str)], dtype=object)


def verify_package(root):
    root = Path(root).resolve()
    manifest = root / "PACKAGE_MANIFEST.sha256"
    if not manifest.is_file():
        raise FileNotFoundError("Missing PACKAGE_MANIFEST.sha256")
    seen = set()
    for line in manifest.read_text(encoding="ascii").splitlines():
        if not line.strip():
            continue
        sha, name = line.split("  ", 1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name in seen:
            raise ValueError("Invalid manifest member: " + name)
        seen.add(name)
        path = root / relative
        if not path.is_file() or sha256_file(path) != sha:
            raise ValueError("Package changed: " + name)
    return sorted(seen)


def source_manifest(root, extra_roots=()):
    root = Path(root).resolve()
    out = {}
    for path in sorted(root.glob("*.py")):
        out[path.name] = sha256_file(path)
    for other in extra_roots:
        other = Path(other).resolve()
        for path in sorted(other.rglob("*.py")):
            out[str(path.relative_to(other.parent))] = sha256_file(path)
    return out


def environment():
    import torch
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _average_precision(y, score):
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    score = score[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    last = np.r_[np.flatnonzero(np.diff(score) != 0), len(score) - 1]
    tp = tp[last]
    fp = fp[last]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(tp[-1]), 1)
    previous = 0.0
    ap = 0.0
    for p, r in zip(precision, recall):
        ap += (float(r) - previous) * float(p)
        previous = float(r)
    return float(ap)


def _auroc(y, score):
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    ranks = np.empty(len(score), dtype=np.float64)
    start = 0
    while start < len(score):
        end = start + 1
        while end < len(score) and sorted_score[end] == sorted_score[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    positive = y == 1
    n_pos = int(positive.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def metrics(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    both = len(np.unique(y)) == 2
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "n": int(len(y)),
        "positive": int(y.sum()),
        "prevalence": float(y.mean()),
        "ap": _average_precision(y, p) if both else None,
        "auroc": _auroc(y, p) if both else None,
        "brier": float(np.mean((y - p) ** 2)),
        "log_loss": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
    }


def state_digest(state):
    h = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def seed_everything(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
