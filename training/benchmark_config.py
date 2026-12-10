"""Shared definitions for the train-from-data and evaluation entry points."""

import sys

import numpy as np

from fetch_inputs import REPO, file_digest, read_json


ARMS = ("flare_matched", "hiflare")
HORIZONS = {"hiflare": (48, 480), "flare_matched": (48,)}
CAP, BATCH, SEED = 34, 64, 42
SEED_42_INITIALIZATION = {
    "flare_matched": "76076b31457a20267daa0ce9a773d3d2934d6aec9657c4f42675d3e4cb20109b",
    "hiflare": "b5206e29522f0d9584bf4eda74cf6d7759d25bd3e054404974a2b1076c3f6be9",
}
ARCHIVE = REPO / "evidence/pasp-20261202"
SELECTION = REPO / "B/incoming/PASP-scale-v1/nov26-best-common34-v1"
GEOMETRY = REPO / "PASP-HiFALRE/证据/native-onset.TSHSeBnJ/evidence/result/native_validation_onsets.npz"
HISTORICAL_CODE = REPO / "B/code/pasp-scale-v1"
FLARE_ADAPTER = REPO / "B/controls/EX-FLARE-F3-20261019-v1"


def add_archived_helpers():
    for directory in (HISTORICAL_CODE, FLARE_ADAPTER, REPO / "PASP-HiFALRE/代码/shape48"):
        if str(directory) not in sys.path:
            sys.path.append(str(directory))


def development_inputs():
    protocol = read_json(SELECTION / "protocol.json")
    source = SELECTION / "selection-inputs.npz"
    if file_digest(source) != protocol["early_inputs_sha256"] or file_digest(GEOMETRY) != protocol["validation_geometry_sha256"]:
        raise ValueError("Development row manifest or coverage geometry differs from the paper archive")
    with np.load(source, allow_pickle=False) as archive, np.load(GEOMETRY, allow_pickle=False) as geometry:
        design, geometry = dict(archive), dict(geometry)
    np.testing.assert_array_equal(design["rows"], geometry["formal_rows"])
    np.testing.assert_array_equal(design["stars"], geometry["star"])
    early = (design["quarter"] >= 1) & (design["quarter"] <= 6)
    folds = read_json(ARCHIVE / "folds.json")
    for fold in folds.values():
        if len(set(fold["select"])) != 86 or len(set(fold["evaluate"])) != 171:
            raise ValueError("Unexpected selection or evaluation fold size")
        if set(fold["select"]) & set(fold["evaluate"]):
            raise ValueError("Selection and evaluation stars intersect")
    return design, geometry, {name: early & np.isin(design["stars"], fold["select"]) for name, fold in folds.items()}, folds
