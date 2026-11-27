"""Fit a matched full-data HiFLARE arm with one historical input set to zero."""

import argparse
from inspect import signature
from pathlib import Path
import sys

import torch

from pilot import hiflare_arm, read, sha
from train_scale import train


HISTORY_KEYS = {"h": "hist", "a": "act"}


class MaskedHistory:
    def __init__(self, base, key):
        self.base = base
        self.key = key

    def batch(self, rows, device):
        record = self.base.batch(rows, device)
        record[self.key] = torch.zeros_like(record[self.key])
        return record


def verify_mask_adapter(reference, candidate):
    original = reference.read_text(encoding="utf-8")
    edited = candidate.read_text(encoding="utf-8")
    if edited == original:
        return
    changes = (
        ("def train(root, run, arm, fraction, seed, until, continuing):",
         "def train(root, run, arm, fraction, seed, until, continuing, prepare_hiflare=hiflare_arm, run_metadata=None):"),
        ("settings = hiflare_arm(root, corpus, training, labels, probe)",
         "settings = prepare_hiflare(root, corpus, training, labels, probe)"),
        ('    output = run / f"{arm}-{fraction}-s{seed}"',
         '    if run_metadata is not None:\n'
         '        identity["additional_protocol"] = run_metadata\n'
         '    output = run / f"{arm}-{fraction}-s{seed}"'),
    )
    for plain, hook in changes:
        assert original.count(plain) == 1
        original = original.replace(plain, hook, 1)
    assert edited == original, "The masking adapter changed the reference trainer beyond the intended hooks"


def main(root, run, scale, masked, resume, seed=42):
    from stage_common import state_digest

    reference = read(scale / f"hiflare-100-s{seed}/run.json")
    known = reference["identity"]
    contract = scale / "data/data_contract.json"
    assert known["arm"] == "hiflare" and known["fraction"] == "100" and known["seed"] == seed
    assert known["steps_per_epoch"] == 27349 and known["batch"] == 64 and not reference["test_opened"]
    assert known["data_contract_sha256"] == sha(contract) == sha(run / "data/data_contract.json")
    for name in ("pilot.py", "prepare.py"):
        assert sha(Path(__file__).with_name(name)) == known["code_sha256"][name], name

    trainer = Path(__file__).with_name("train_scale.py")
    upstream = scale / "code/train_scale.py"
    assert sha(upstream) == known["code_sha256"]["train_scale.py"]
    if masked == "none":
        assert sha(trainer) == sha(upstream)
        assert resume and reference["status"] == "BUDGET_COMPLETE" and reference["epochs_done"] == 1
        train(root, run, "hiflare", "100", seed, 3, True)
        return

    verify_mask_adapter(upstream, trainer)
    assert {"prepare_hiflare", "run_metadata"} <= set(signature(train).parameters)
    key = HISTORY_KEYS[masked]

    def prepare(project, corpus, subset, labels, rows):
        settings = list(hiflare_arm(project, corpus, subset, labels, rows))
        model, count, original, valid, forward, readiness = settings[:6]
        assert count == known["parameters"] and state_digest(model.state_dict()) == known["initialization_sha256"]
        training_view, valid_view = MaskedHistory(original, key), MaskedHistory(valid, key)

        def audit():
            raw = original.batch(rows, "cuda")
            hidden = training_view.batch(rows, "cuda")
            assert torch.count_nonzero(raw[key]) and not torch.count_nonzero(hidden[key])
            for field in ("x4", "act" if key == "hist" else "hist", "y48", "y480"):
                assert torch.equal(raw[field], hidden[field])
            p, _ = forward(training_view, rows)
            assert all(torch.isfinite(logit).all() for logit in p.values())
            return {**readiness(), "masked_input": masked, "masked_input_is_zero": True,
                    "other_history_light_curve_and_labels_identical": True}

        settings[2:4] = [training_view, valid_view]
        settings[5] = audit
        return settings

    metadata = {"masked_input": masked, "target_epochs": 3, "history_source_info_ablation": True,
                "wrapper_sha256": sha(Path(__file__)), "reference_initialization_sha256": known["initialization_sha256"],
                "reference_train_scale_sha256": known["code_sha256"]["train_scale.py"],
                "mask_adapter_sha256": sha(trainer)}
    train(root, run, "hiflare", "100", seed, 3, resume, prepare_hiflare=prepare, run_metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "run", "scale"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--masked", choices=(*HISTORY_KEYS, "none"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root, run, scale = (getattr(args, name).resolve(strict=True) for name in ("root", "run", "scale"))
    run.relative_to(root / "PASP-HiFALRE/runs")
    scale.relative_to(root / "B/outputs/PASP-scale-v1")
    sys.path.insert(0, str(root / "B/controls/EX-FLARE-F3-20261019-v1"))
    main(root, run, scale, args.masked, args.resume, args.seed)
