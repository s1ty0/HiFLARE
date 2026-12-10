"""Read-only adapter from unified/kepler to the original FLARE model.

The original model is imported from FLARE-main without editing its files.  The
adapter reconstructs the three official input channels that the official loader
would have produced:

  lc_time  : segment-relative elapsed days (start cadence index + offset)
  lc_flux  : X with missing positions set to 1.0 (official fill value)
  lc_label : in-window flare activity mask (wlabel)

The future/hidden label argument of the official signature is a zero placeholder:
the original model never reads it.  Only cross-entropy on y48 supervises the run.
"""
from argparse import Namespace
from pathlib import Path
import contextlib
import importlib
import sys

import numpy as np
import torch

from stage_common import CADENCE_MIN, SEQ_LEN, canonical_kid, load_kids, read_json, sha256_file

OFFICIAL_SOURCES = {
    "LC_model.py": "dea7d450cccdfaf7572f209c815149c9b25a0545ea2b00c511d0d1d37628d827",
    "dataLoader_my.py": "2f6c804b6d2885dcc5751d078a1e89f1b429925d1d70d43d6de02c0d1b088a0e",
    "Configs.py": "4b6c79b99bf2940b501fb58674b908fed401de8cc21ba9489463999d2583c2bc",
    "models/gpt4tsV41V4.py": "bfe5bb9f2bc300567ca2d8a8eea00c61ca7cc07551b1ca82369374a31e676bbc",
    "models/decompose.py": "bfc6db6440ea329970c4d8a01310dd4fb534f5ca6bcfa5fc4d1cb79f087d2593",
    "models/Embed.py": "765f5e2f64e7c06e0cad29cc4872840cdd4bc4f0cea4a1609b27b14f4287714d",
    "models/PromptEncoder.py": "4f4a41808334b588593d8cdec63ca76196f5de05517f491a2331c3e1f8dfc683",
    "utils.py": "2b09a3afa3be0f574b38abacb0f1e79992860079c73dc188a9534195ddf54728",
}

BERT_IDENTIFIERS = ("google-bert/bert-base-uncased", "bert-base-uncased")
PUBLIC_CONFIG_SHA256 = "ccc566835850a168c495a1fa17762dbbaa059d1de4fb3c10916c060948612408"


def verify_official(project, *, public_checkout=False):
    official = Path(project) / "FLARE-main"
    for relative, expected in OFFICIAL_SOURCES.items():
        if public_checkout and relative == "Configs.py":
            # The benchmark passes its own model arguments. The archival Configs.py
            # differs in formatting and unused author-specific dataset paths.
            expected = PUBLIC_CONFIG_SHA256
        path = official / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError("Official FLARE source differs: " + relative)
    return official


def model_arguments(device="cuda"):
    return Namespace(
        dim_hid=128, gpt_layers=3, patch_size=16, stride=8, dropout=0.1,
        llm_model="BERT", tslm_model="BERT", timestamp_type="fixed",
        ifLoRA=True, ifP_tuning=True, device=torch.device(device), ifAdapter=False,
        if_addtoken_grad=False, if_only_metavec=False, flare_process_type="FE",
        id_process_type="same", out_proj="First", ifNorm=False,
    )


def _resolve_bert(bert):
    from transformers import BertConfig
    candidates = [bert] if bert else list(BERT_IDENTIFIERS)
    for candidate in candidates:
        try:
            BertConfig.from_pretrained(candidate, local_files_only=True)
            return candidate
        except Exception:
            continue
    raise FileNotFoundError(
        "No cached BERT-base-uncased config found. Pass --bert with a local directory.")


def construct(project, bert=None, *, device="cuda", public_checkout=False):
    """Build the original MYModel with all major modules active.

    Only the pretrained-file location is redirected to a local/cached copy; no
    architecture file is patched or rewritten.
    """
    from transformers import BertConfig, BertModel, BertTokenizer
    from stage_common import environment

    official = verify_official(project, public_checkout=public_checkout)
    identifier = _resolve_bert(bert)
    sys.path.insert(0, str(official))
    before = {relative: sha256_file(official / relative) for relative in OFFICIAL_SOURCES}

    @contextlib.contextmanager
    def local_pretrained():
        patches = []
        try:
            for owner in (BertConfig, BertModel, BertTokenizer):
                original = owner.from_pretrained

                def loader(name, *args, _original=original, **kwargs):
                    if str(name) not in BERT_IDENTIFIERS:
                        raise ValueError("Unexpected pretrained identifier: " + str(name))
                    kwargs["local_files_only"] = True
                    return _original(identifier, *args, **kwargs)

                patches.append((owner, original))
                owner.from_pretrained = loader
            yield
        finally:
            for owner, original in patches:
                owner.from_pretrained = original

    with local_pretrained():
        module = importlib.import_module("LC_model")
        if Path(module.__file__).resolve() != (official / "LC_model.py").resolve():
            raise ValueError("Imported another LC_model")
        model = module.MYModel("gpt_allzi", model_arguments(device)).to(device)
    for relative, expected in before.items():
        if sha256_file(official / relative) != expected:
            raise ValueError("Official architecture file changed during construction: " + relative)

    network = model.model
    if network.NoiseFlareFusion.residual_global_layer[0].out_features != SEQ_LEN * 16:
        raise ValueError("Official full-width residual fusion was reduced")
    if not network.ifP_tuning or not network.ifLoRA:
        raise ValueError("P-tuning or LoRA is disabled")
    if network.flare_process_type != "FE" or network.id_process_type != "same":
        raise ValueError("Official FE fusion / shared-ID adaptation is not active")
    if network.ifNorm or network.seq_len != SEQ_LEN or network.timestamp_type != "fixed":
        raise ValueError("Official normalization/sequence/time setting differs")
    if network.out_proj != "First" or network.patch_size != 16 or network.stride != 8:
        raise ValueError("Official projection/patch setting differs")
    if network.tokenizer_len != 230:
        raise ValueError("Unexpected official prompt length: %s" % network.tokenizer_len)
    if not any("lora_" in name and parameter.requires_grad
               for name, parameter in model.named_parameters()):
        raise ValueError("No active LoRA parameters")
    return model, {"bert": identifier, "environment": environment()}


class UnifiedOfficialData:
    """train/val only; never writes to source arrays."""

    def __init__(self, folder, mapping, cadence_min=CADENCE_MIN):
        self.folder = Path(folder)
        if self.folder.name not in ("train", "val"):
            raise ValueError("This stage accepts train/val only")
        self.x = np.load(self.folder / "X.npy", mmap_mode="r")
        self.mask = np.load(self.folder / "mask.npy", mmap_mode="r")
        self.record = np.load(self.folder / "wlabel.npy", mmap_mode="r")
        self.meta = np.load(self.folder / "meta.npy", mmap_mode="r")
        self.start = np.load(self.folder / "t_start.npy", mmap_mode="r")
        self.kid = load_kids(self.folder / "kid.npy")
        self.y = {h: np.load(self.folder / ("y%d.npy" % h), mmap_mode="r") for h in (48, 480)}
        self.n = len(self.kid)
        if (self.x.shape != (self.n, 1, SEQ_LEN) or self.mask.shape != (self.n, SEQ_LEN)
                or self.record.shape != self.mask.shape or self.meta.shape != (self.n, 35)
                or self.start.shape != (self.n,)):
            raise ValueError("Unified FLARE input shapes differ")
        self.mapping = mapping
        self.cadence_day = float(cadence_min) / 1440.0

    def batch(self, rows, device):
        mask = np.asarray(self.mask[rows], dtype=np.uint8)
        record = np.asarray(self.record[rows], dtype=np.float32)
        if not np.isin(mask, [0, 1]).all() or not np.isin(record, [0, 1]).all():
            raise ValueError("Observation/flare masks must be binary")
        flux = np.asarray(self.x[rows, 0], dtype=np.float32).copy()
        if not np.isfinite(flux[mask == 0]).all():
            raise ValueError("Observed flux must be finite")
        flux[mask == 1] = 1.0
        meta = np.asarray(self.meta[rows], dtype=np.float32).copy()
        if np.isinf(meta).any():
            raise ValueError("Infinite stellar property")
        start = np.asarray(self.start[rows], dtype=np.int64)
        if not np.equal(start, np.rint(start)).all() or np.any(start < 0):
            raise ValueError("t_start is not a nonnegative cadence index")
        times = (start[:, None] + np.arange(SEQ_LEN, dtype=np.int64)[None, :]) * self.cadence_day
        if times.max() >= 1.0e5:
            raise ValueError("Elapsed times exceed the official digit-embedding range")
        labels = np.asarray(self.y[48][rows], dtype=np.int64).copy()
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Invalid y48 label")
        ids = np.asarray([self.mapping[k] for k in self.kid[rows]], dtype=np.int64)
        tensors = [torch.from_numpy(value).to(device) for value in (
            times.astype(np.float32), flux, record, mask.astype(np.float32), meta, ids, labels)]
        time, flux, past_record, missing, meta, ids, labels = tensors
        model_args = (time, flux, past_record, missing, torch.zeros_like(labels),
                      meta, self.kid[rows].tolist(), ids)
        return model_args, labels

    def source_metadata(self):
        names = ("X.npy", "mask.npy", "wlabel.npy", "meta.npy", "t_start.npy",
                 "kid.npy", "y48.npy", "y480.npy")
        return {name: {"bytes": (self.folder / name).stat().st_size,
                       "mtime_ns": (self.folder / name).stat().st_mtime_ns} for name in names}


def load_mapping(contract_path):
    contract = read_json(contract_path)
    mapping_path = Path(contract_path).parent / "star_mapping.json"
    raw = read_json(mapping_path)["mapping"]
    return {canonical_kid(k): int(v) for k, v in raw.items()}, contract


def smoke_rows(train, subset_path, updates, batch, seed):
    rows = np.load(subset_path).astype(np.int64)
    rng = np.random.RandomState(seed)
    order = rng.permutation(rows)
    needed = updates * batch
    while len(order) < needed:
        order = np.concatenate([order, rng.permutation(rows)])
    return order[:needed]


def val_rows(n, count):
    rows = np.unique(np.linspace(0, n - 1, min(count, n)).astype(np.int64))
    return rows
