"""Freeze nested training sets and a shared validation subset on our Kepler split."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np


COUNTS = {25: 437_574, 50: 875_148, 75: 1_312_722, 100: 1_750_297}
INPUTS = ("X.npy", "Xhat.npy", "mask.npy", "wlabel.npy", "meta.npy", "history.npy",
          "events.npz", "kid.npy", "t_start.npy", "y48.npy", "y480.npy")
MODEL_DIR = Path("StellarFcast-main/LLMProejct/models")


def archived_model_path(root, archived_path):
    parts = PurePosixPath(archived_path.replace("\\", "/")).parts
    relative = Path(*parts[-4:])
    if relative.parent != MODEL_DIR:
        raise ValueError(f"Archived model is outside the StellarF model directory: {archived_path}")
    directory = (root / relative).resolve(strict=True)
    directory.relative_to(root.resolve(strict=True))
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    return str(directory)


def matches_saved_file(stat, expected):
    if stat.st_size != expected["bytes"]:
        return False
    frozen = expected["mtime_ns"]
    seconds = 1_000_000_000
    return stat.st_mtime_ns == frozen or (frozen % seconds == 0 and stat.st_mtime_ns // seconds * seconds == frozen)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def save_rows(out, filename, rows):
    path = out / filename
    with path.open("xb") as stream:
        np.save(stream, rows, allow_pickle=False)
    return {"path": filename, "sha256": sha(path), "rows": len(rows)}


def load_split(path, size, root):
    metadata = {}
    for name in INPUTS:
        file = path / name
        file.resolve(strict=True).relative_to(root)
        stat = file.stat()
        metadata[name] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    # These star IDs are the existing project-generated Kepler artifact.
    kids = np.load(path / "kid.npy", allow_pickle=True).astype(np.int64)
    times = np.load(path / "t_start.npy", mmap_mode="r", allow_pickle=False)
    labels = {h: np.load(path / f"y{h}.npy", mmap_mode="r", allow_pickle=False) for h in (48, 480)}
    assert kids.shape == times.shape == labels[48].shape == labels[480].shape == (size,)
    assert np.isfinite(times).all() and np.all(times >= 0) and np.all(times == np.floor(times))
    assert all(np.isin(y, (0, 1)).all() for y in labels.values())
    assert not np.any(labels[48] > labels[480])
    shapes = {"X.npy": (size, 1, 512), "mask.npy": (size, 512), "wlabel.npy": (size, 512),
              "meta.npy": (size, 35), "history.npy": (size, 5), "Xhat.npy": (size, 1, 512)}
    for name, shape in shapes.items():
        assert np.load(path / name, mmap_mode="r", allow_pickle=False).shape == shape, name
    stamps = {name: sha(path / name) for name in ("kid.npy", "t_start.npy", "y48.npy", "y480.npy")}
    return kids, labels, {"file_metadata": metadata, "row_reference_hashes": stamps}


def describe(rows, kids, labels):
    return {
        "stars": int(len(np.unique(kids[rows]))),
        "positive": {str(h): int(labels[h][rows].sum()) for h in (48, 480)},
        "prevalence": {str(h): float(labels[h][rows].mean()) for h in (48, 480)},
    }


def main(root, out):
    dataset = root / "unified" / "kepler"
    dataset.resolve(strict=True).relative_to(root)
    contract_path = root / "B/outputs/EX-FLARE-F1-20261019-v1/a04/audit/contract.json"
    contract_path.resolve(strict=True).relative_to(root)
    with contract_path.open(encoding="utf-8") as stream:
        contract = json.load(stream)
    assert contract["core_pass"]
    source = dataset / "train" / "sub_idx25.npy"
    source.resolve(strict=True).relative_to(root)
    original = np.load(source, allow_pickle=False).astype(np.int64)
    assert sha(source) == contract["train_subset"]["sha256"]
    assert original.shape == (COUNTS[25],) and len(np.unique(original)) == len(original)
    assert original.min() >= 0 and original.max() < COUNTS[100]
    train_kids, train_y, train_identity = load_split(dataset / "train", COUNTS[100], root)
    val_kids, val_y, val_identity = load_split(dataset / "val", 210506, root)
    assert len(np.unique(train_kids)) == 2736 and len(np.unique(val_kids)) == 342
    assert not np.intersect1d(train_kids, val_kids).size
    assert train_identity["row_reference_hashes"]["y48.npy"] == (
        "1eecb3172b34eb150ac345fe18a680eb2dc25fb04ec6d87139c8c56fffa993ff")
    assert val_identity["row_reference_hashes"]["y48.npy"] == (
        "72b8dafa139379b65ecf00077895f7d1677c1c83169d636a2563253f8f6dc251")

    selected = np.zeros(COUNTS[100], dtype=bool)
    selected[original] = True
    remainder = np.flatnonzero(~selected)
    order = np.concatenate([original, np.random.default_rng(42).permutation(remainder)])
    assert len(order) == len(np.unique(order)) == COUNTS[100]
    assert np.array_equal(order[:len(original)], original)
    result = {
        "status": "PASS", "dataset": "unified/kepler", "test_opened": False,
        "task": "Activity in the next 48/480 points after the 512-point input",
        "source_contract_sha256": sha(contract_path), "legacy25_sha256": sha(source),
        "nesting_seed": 42, "identities": {"train": train_identity, "val": val_identity},
        "nesting_rule": "Preserve old 25% order, then append one permutation of all remaining train rows.",
        "training": {},
    }
    for percent, size in COUNTS.items():
        rows = order[:size]
        entry = save_rows(out, f"train{percent}.npy", rows)
        entry.update(describe(rows, train_kids, train_y))
        result["training"][str(percent)] = entry
    result["validation"] = {}
    val_rows = np.arange(len(val_kids), dtype=np.int64)
    pilot_rows = np.unique(np.linspace(0, len(val_kids) - 1, 20000).astype(np.int64))
    for tag, rows in (("pilot", pilot_rows), ("full", val_rows)):
        entry = save_rows(out, f"val_{tag}.npy", rows)
        entry.update(describe(rows, val_kids, val_y))
        result["validation"][tag] = entry
    write_json(out / "data_contract.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    args.out.resolve(strict=True).relative_to(root / "B" / "outputs" / "PASP-scale-v1")
    main(root, args.out.resolve())
