"""Artifact helpers; never records passwords or the complete environment."""
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
VENDOR = PACKAGE_ROOT / "vendor" / "gf"
sys.path.insert(0, str(VENDOR))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_digest(a):
    a = np.ascontiguousarray(a)
    if a.dtype.hasobject:
        return hashlib.sha256(json.dumps(a.astype(str).tolist(), ensure_ascii=False).encode()).hexdigest()
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def write_json(path, obj, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x" if exclusive else "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def read_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def load_checkpoint(path):
    # Only load checkpoints created in this project; pickle is not a safe untrusted format.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def source_manifest():
    roots = [PACKAGE_ROOT / "src", PACKAGE_ROOT / "vendor"]
    return {str(p.relative_to(PACKAGE_ROOT)): digest(p)
            for root in roots for p in sorted(root.rglob("*.py"))}


def environment():
    import sklearn
    return {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
            "sklearn": sklearn.__version__, "platform": platform.platform(),
            "transformers": importlib.metadata.version("transformers"),
            "cuda_runtime": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def metrics(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
    y, p = np.asarray(y), np.asarray(p)
    both = len(np.unique(y)) == 2
    return {"n": int(len(y)), "positive": int(y.sum()), "prevalence": float(y.mean()),
            "ap": float(average_precision_score(y, p)) if both else None,
            "auroc": float(roc_auc_score(y, p)) if both else None,
            "brier": float(np.mean((y-p)**2)),
            "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1-1e-7), labels=[0, 1]))}
