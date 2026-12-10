"""Rebuild the training and development arrays from the pinned public shards."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from benchmark_config import GEOMETRY, SELECTION
from fetch_inputs import SOURCES, TRAINING, file_digest, read_json, verify_file


LENGTH, MAX_HORIZON, STRIDE, MAX_WINDOWS = 512, 480, 48, 500
HISTORY_CADENCE_DAYS = 29.42 / 1440.0
FROZEN_ROWS = TRAINING / "frozen-rows"
CONTRACT = read_json(FROZEN_ROWS / "data_contract.json")

ARRAYS = {
    "X.npy": ("<f4", (1, LENGTH)),
    "Xhat.npy": ("<f4", (1, LENGTH)),
    "mask.npy": ("u1", (LENGTH,)),
    "wlabel.npy": ("u1", (LENGTH,)),
    "history.npy": ("<f4", (5,)),
    "meta.npy": ("<f4", (35,)),
    "kid.npy": ("<i8", ()),
    "t_start.npy": ("<f8", ()),
    "y48.npy": ("<i8", ()),
    "y480.npy": ("<i8", ()),
}
EVENT_ARRAYS = {"past_total": "<i4", "obs_span": "<f4"}


@dataclass
class Segment:
    source: int
    kid: str
    quarter: int
    end_day: float
    flux: np.ndarray
    label: np.ndarray
    starts: np.ndarray


def array_digest(array):
    """Hash the stored numeric values without depending on the .npy header."""
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def row_starts(flux):
    end = len(flux) - LENGTH - MAX_HORIZON
    starts = np.arange(0, end + 1, STRIDE, dtype=np.int64)
    missing = np.r_[0, np.cumsum(np.isnan(flux))]
    future = starts + LENGTH
    good = missing[future + MAX_HORIZON] - missing[future] <= MAX_HORIZON // 2
    return starts[good][:MAX_WINDOWS]


def segment_end(name):
    stamp = re.search(r"-(\d{13})_llc\.fits$", name)
    if stamp is None:
        raise ValueError(f"Missing Kepler timestamp in {name}")
    y, doy, h, m, s = map(int, (stamp[1][:4], stamp[1][4:7], stamp[1][7:9], stamp[1][9:11], stamp[1][11:13]))
    instant = datetime(y, 1, 1) + timedelta(days=doy - 1, hours=h, minutes=m, seconds=s)
    return (instant - datetime(1, 1, 1)).total_seconds() / 86400.0


def load_segments(inputs):
    # Shard names are the publisher's labels. The benchmark's split is by star.
    shards = [inputs / f"{name}-00000-of-00001.parquet" for name in SOURCES["publisher_merge_order"]]
    metadata = [pq.ParquetFile(path).read(columns=["metadata"], use_threads=False)[0].to_pylist()
                for path in shards]
    stars = np.array(sorted({str(row["kic_id"]) for shard in metadata for row in shard}))
    if len(stars) != 3420 or sum(map(len, metadata)) != 33214:
        raise ValueError("The Kepler source star or segment count differs from the frozen corpus")
    np.random.RandomState(42).shuffle(stars)
    role = {star: "train" for star in stars[:2736]}
    role.update((star, "val") for star in stars[2736:3078])

    segments = {"train": [], "val": []}
    offset = 0
    for path, shard in zip(shards, metadata):
        selected = {row["file_name"]: offset + i for i, row in enumerate(shard) if str(row["kic_id"]) in role}
        offset += len(shard)
        table = ds.dataset(path, format="parquet")
        file_type = table.schema.field("metadata").type.field("file_name").type
        scanner = table.scanner(columns=["metadata", "flux_norm", "label"],
                                filter=ds.field(("metadata", "file_name")).isin(pa.array(list(selected), type=file_type)),
                                use_threads=False, batch_size=64)
        for batch in scanner.to_batches():
            for item in batch.to_pylist():
                row = item["metadata"]
                file = row["file_name"]
                kid = str(row["kic_id"])
                flux = np.asarray(item["flux_norm"], dtype=np.float32)
                label = np.asarray(item["label"], dtype=np.bool_)
                if flux.shape != label.shape or np.isinf(flux).any():
                    raise ValueError(f"Invalid archived photometry in {file}")
                starts = row_starts(flux)
                if starts.size:
                    segments[role[kid]].append(Segment(selected[file], kid, int(row["quarter"][1:]),
                                                       segment_end(file), flux, label, starts))
        print(f"Read {path.name} for training and development", flush=True)
    for group in segments.values():
        group.sort(key=lambda row: row.source)
    return segments


def stellar_properties(inputs):
    rows = np.load(inputs / "kepler_meta_feats3.npy", allow_pickle=False)
    kids = np.load(inputs / "kids.npy", allow_pickle=False)
    if rows.shape != (7164, 36) or kids.shape != (7164,):
        raise ValueError("The original FLARE stellar table must have 7,164 rows and 35 attributes plus KIC")
    values = rows[:, 1:].astype(np.float32)
    attributes = {str(int(float(kid))): row for kid, row in zip(kids, values)}
    attributes.update((str(int(float(kid))), row) for kid, row in zip(rows[:, 0], values))
    return attributes


def interpolate(values):
    observed = ~np.isnan(values)
    count = observed.sum()
    if count < 2:
        return np.full_like(values, values[observed][0] if count else 0.0)
    steps = np.arange(len(values))
    return np.interp(steps, steps[observed], values[observed])


def recent_history(label, starts):
    history = np.zeros((len(starts), 5), dtype=np.float32)
    active = np.flatnonzero(label)
    for i, end in enumerate(starts + LENGTH - 1):
        past = active[active <= end]
        if past.size:
            elapsed = end - past
            history[i, :4] = [past.size, elapsed[-1], np.exp(-elapsed / 48.0).sum(), np.exp(-elapsed / 480.0).sum()]
            if past.size > 1:
                history[i, 4] = np.diff(past).mean()
    return history


def long_history(segments):
    by_star = defaultdict(list)
    for segment in segments:
        by_star[segment.kid].append(segment)
    features = {}
    for group in by_star.values():
        events = np.empty(0, dtype=np.float64)
        first_day = None
        for segment in sorted(group, key=lambda row: row.end_day):
            days = (segment.end_day - len(segment.flux) * HISTORY_CADENCE_DAYS) + np.arange(len(segment.flux)) * HISTORY_CADENCE_DAYS
            if first_day is None:
                first_day = days[0]
            ends = days[segment.starts + LENGTH - 1]
            starts = np.flatnonzero(np.diff(np.r_[0, segment.label.astype(np.int8), 0]) == 1)
            events = np.sort(np.r_[events, days[starts]], kind="stable")
            features[segment.source] = (np.searchsorted(events, ends, side="left"), ends - first_day)
    return features


def build_split(split, folder, segments, attributes):
    expected = CONTRACT["training"]["100"] if split == "train" else CONTRACT["validation"]["full"]
    count = sum(len(segment.starts) for segment in segments)
    if count != expected["rows"] or len({segment.kid for segment in segments}) != expected["stars"]:
        raise ValueError(f"Unexpected window or star count in {split}")
    folder.mkdir()
    arrays = {name: np.lib.format.open_memmap(folder / name, mode="w+", dtype=dtype, shape=(count, *shape))
              for name, (dtype, shape) in ARRAYS.items()}
    history = long_history(segments)
    events = {name: np.empty(count, dtype=dtype) for name, dtype in EVENT_ARRAYS.items()}
    sources, quarters = np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int64)
    offset = 0
    for index, segment in enumerate(segments, 1):
        start = segment.starts
        target = slice(offset, offset + len(start))
        offset = target.stop
        flux = sliding_window_view(segment.flux, LENGTH)[start].astype(np.float64)
        arrays["X.npy"][target, 0] = np.nan_to_num(flux, nan=0.0)
        arrays["Xhat.npy"][target, 0] = [interpolate(window) for window in flux]
        arrays["mask.npy"][target] = np.isnan(flux)
        arrays["wlabel.npy"][target] = sliding_window_view(segment.label, LENGTH)[start]
        arrays["history.npy"][target] = recent_history(segment.label, start)
        arrays["meta.npy"][target] = attributes[segment.kid]
        arrays["kid.npy"][target] = int(segment.kid)
        arrays["t_start.npy"][target] = start
        activity = np.r_[0, np.cumsum(segment.label)]
        for horizon in (48, 480):
            arrays[f"y{horizon}.npy"][target] = activity[start + LENGTH + horizon] > activity[start + LENGTH]
        events["past_total"][target], events["obs_span"][target] = history[segment.source]
        sources[target], quarters[target] = segment.source, segment.quarter
        if index % 4000 == 0:
            print(f"{split}: {index:,}/{len(segments):,} segments", flush=True)

    if split == "val":
        with (np.load(GEOMETRY, allow_pickle=False) as geometry,
              np.load(SELECTION / "selection-inputs.npz", allow_pickle=False) as reference):
            np.testing.assert_array_equal(geometry["source"], sources)
            np.testing.assert_array_equal(geometry["start"], arrays["t_start.npy"])
            np.testing.assert_array_equal(reference["stars"], arrays["kid.npy"])
            np.testing.assert_array_equal(reference["quarter"], quarters)
            np.testing.assert_array_equal(reference["y48"], arrays["y48.npy"])
    for array in arrays.values():
        array.flush()
    np.savez(folder / "events.npz", **events)
    print(f"Built {count:,} {split} windows", flush=True)


def checked_digests(data):
    reference = read_json(TRAINING / "kepler-array-sha256.json")
    digests = {}
    for split in ("train", "val"):
        folder = data / split
        count = CONTRACT["training"]["100"]["rows"] if split == "train" else CONTRACT["validation"]["full"]["rows"]
        digest = {}
        for file, (dtype, dimensions) in ARRAYS.items():
            array = np.load(folder / file, mmap_mode="r", allow_pickle=False)
            if array.shape != (count, *dimensions) or array.dtype != np.dtype(dtype):
                raise ValueError(f"Unexpected shape or dtype for {split}/{file}")
            digest[file] = array_digest(array)
        with np.load(folder / "events.npz", allow_pickle=False) as events:
            for key, dtype in EVENT_ARRAYS.items():
                if events[key].shape != (count,) or events[key].dtype != np.dtype(dtype):
                    raise ValueError(f"Unexpected shape or dtype for {split}/events.npz:{key}")
                digest[key] = array_digest(events[key])
        differences = [file for file, observed in digest.items() if observed != reference[split][file]]
        if differences:
            raise ValueError(f"Rebuilt {split} arrays differ from the saved training inputs: {', '.join(differences)}")
        digests[split] = digest
        print(f"Verified {split}: {len(digest)} full-array reference digests", flush=True)
    summary = data / "data-summary.json"
    if summary.exists() and read_json(summary)["arrays_sha256"] != digests:
        raise ValueError("The prepared corpus differs from its full-array fingerprints at build time")
    return digests


def checked_rows(fraction):
    training = CONTRACT["training"][str(fraction)]
    path = FROZEN_ROWS / training["path"]
    if file_digest(path) != training["sha256"]:
        raise ValueError(f"The frozen {fraction}% row list was modified")
    return np.load(path, allow_pickle=False), np.arange(CONTRACT["validation"]["full"]["rows"], dtype=np.int64)


def prepare(inputs, output):
    if output.exists():
        raise FileExistsError(f"{output} exists. Use --verify-only to check it or choose a new output directory.")
    for name, spec in SOURCES["data"].items():
        verify_file(inputs / name, spec)
    output.parent.mkdir(parents=True, exist_ok=True)
    segments, attributes = load_segments(inputs), stellar_properties(inputs)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".kepler-", ignore_cleanup_errors=True) as scratch:
        stage = Path(scratch) / "corpus"
        stage.mkdir()
        for split in ("train", "val"):
            build_split(split, stage / split, segments[split], attributes)
        digests = checked_digests(stage)
        rows, validation = checked_rows(100)
        summary = {"publisher_revision": SOURCES["kepler_revision"], "project_test_exported": False,
                   "train_windows": len(rows), "development_windows": len(validation),
                   "arrays_sha256": digests}
        (stage / "data-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        checked_digests(args.output)
    elif args.input:
        prepare(args.input, args.output)
    else:
        parser.error("--input is required to build the corpus")
