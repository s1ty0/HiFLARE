"""Resume a frozen FLARE run when a remount reveals finer file timestamps."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from prepare import sha, write_json
from verify import read


NS_PER_SECOND = 1_000_000_000
REPLAY_TOLERANCE = 2e-4


class ValidationReplayFinished(Exception):
    """Exit the continuation before it writes a training record."""


def compatible_timestamp(saved, observed):
    if saved == observed:
        return True
    return saved % NS_PER_SECOND == 0 and saved == observed // NS_PER_SECOND * NS_PER_SECOND


def verify_data_after_remount(root, run, corpus, fraction, validation):
    contract_path = run / "data/data_contract.json"
    contract = read(contract_path)
    assert contract["status"] == "PASS" and contract["test_opened"] is False
    assert corpus.resolve(strict=True) == root / "unified/kepler"
    groups = contract["training"][fraction], contract["validation"][validation]
    row_files = [(run / "data" / group["path"]).resolve(strict=True) for group in groups]
    for file, group in zip(row_files, groups):
        file.relative_to(run / "data")
        assert sha(file) == group["sha256"], file

    checked, row_digests = {}, {}
    for split in ("train", "val"):
        block = contract["identities"][split]
        for name, expected in block["file_metadata"].items():
            file = (corpus / split / name).resolve(strict=True)
            file.relative_to(root)
            stat = file.stat()
            assert stat.st_size == expected["bytes"], file
            assert compatible_timestamp(expected["mtime_ns"], stat.st_mtime_ns), file
            checked[f"{split}/{name}"] = {"bytes": stat.st_size, "frozen_mtime_ns": expected["mtime_ns"],
                                          "current_mtime_ns": stat.st_mtime_ns}
        for name, expected in block["row_reference_hashes"].items():
            actual = sha(corpus / split / name)
            assert actual == expected, f"{split}/{name}"
            row_digests[f"{split}/{name}"] = actual
    return (*(np.load(file, allow_pickle=False) for file in row_files), sha(contract_path), checked, row_digests)


def archived_score_replay(output, record, model, data, forward):
    result = record["validation"][-1]
    assert result["step"] == record["updates"] and result["epoch_end"]
    file = (output / f"validation_{result['step']}.npz").resolve(strict=True)
    file.relative_to(output)
    count = record["identity"]["full_validation_windows"]
    batch = record["identity"]["batch"]
    anchors = np.linspace(0, (count - 1) // batch, 8, dtype=np.int64) * batch
    replayed, error_max = 0, 0.
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode(), torch.random.fork_rng(devices=[0]), np.load(file, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["rows"], np.arange(count))
            expected, outcomes = archive["p48"], archive["y48"]
            for start in anchors:
                rows = np.arange(start, min(start + batch, count), dtype=np.int64)
                predictions, labels = forward(data, rows)
                scores = torch.softmax(predictions[48].float(), dim=-1)[:, 1].cpu().numpy()
                np.testing.assert_array_equal(labels[48].cpu().numpy(), outcomes[rows])
                np.testing.assert_allclose(scores, expected[rows], rtol=0., atol=REPLAY_TOLERANCE)
                error_max = max(error_max, float(np.max(np.abs(scores - expected[rows]))))
                replayed += len(rows)
    finally:
        model.train(was_training)
    return {"saved_update": result["step"], "validation_rows_replayed": replayed,
            "maximum_probability_difference": error_max, "validation_scores_sha256": sha(file)}


def resume(root, run, fraction, end, report, *, reuse_stellar_text=False, verify_only=False, await_handoff=False):
    code = (run / "code").resolve(strict=True)
    code.relative_to(run)
    output = (run / f"flare_matched-{fraction}-s42").resolve(strict=True)
    output.relative_to(run)
    original = read(output / "run.json")
    for name in ("train_scale.py", "pilot.py", "prepare.py"):
        file = (code / name).resolve(strict=True)
        file.relative_to(code)
        assert sha(file) == original["identity"]["code_sha256"][name], file
    assert original["test_opened"] is False
    sys.path.insert(0, str(code))
    import train_scale

    assert Path(train_scale.__file__).resolve() == code / "train_scale.py"
    sys.path.insert(0, str(root / "B/controls/EX-FLARE-F3-20261019-v1"))
    resume_frozen, create_arm = train_scale.resume, train_scale.flare_arm
    evidence, inputs = {}, {}

    def verify_data(project, run_dir, corpus, percent, split):
        train, val, contract, stamps, rows = verify_data_after_remount(project, run_dir, corpus, percent, split)
        assert contract == original["identity"]["data_contract_sha256"]
        evidence.update(contract_sha256=contract, data_stamps=stamps, row_digests=rows)
        return train, val, contract

    def flare_arm(*args, **kwargs):
        result = create_arm(*args, **kwargs)
        inputs.update(validation=result[3], forward=result[4])
        if reuse_stellar_text:
            from profile_flare_prompt_reuse import StellarText
            from verify_flare_prompt_reuse import verify_text

            cache = StellarText(result[0].model)
            evidence["stellar_text_reuse"] = {
                "training": verify_text(result[2], cache),
                "validation": verify_text(result[3], cache),
                "implementation_sha256": sha(Path(__file__).with_name("profile_flare_prompt_reuse.py")),
            }
            cache.activate(True)
        return result

    def resume_and_audit(directory, model, optimizer, scheduler, identity):
        record = resume_frozen(directory, model, optimizer, scheduler, identity)
        evidence.update(archived_score_replay(directory, record, model, inputs["validation"], inputs["forward"]))
        if verify_only:
            evidence["verify_only"] = True
        write_json(report, {"status": "REMOUNT_REPLAY_MATCHED", "test_opened": False, "project_root": str(root),
                            "fraction": fraction, "wrapper_sha256": sha(Path(__file__)), **evidence})
        print(f"Verified new mount at saved step {record['updates']} on {evidence['validation_rows_replayed']} validation rows",
              flush=True)
        if verify_only:
            raise ValidationReplayFinished
        if await_handoff and sys.stdin.readline() != "start\n":
            raise RuntimeError("The previous training process did not release this run")
        return record

    train_scale.verify_data = verify_data
    train_scale.flare_arm = flare_arm
    train_scale.resume = resume_and_audit
    try:
        train_scale.train(root, run, "flare_matched", fraction, 42, end, True)
    except ValidationReplayFinished:
        assert verify_only


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--fraction", choices=("25", "50", "75", "100"), required=True)
    parser.add_argument("--until-epoch", type=int, choices=(40, 80), required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--reuse-stellar-text", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--await-handoff", action="store_true")
    args = parser.parse_args()
    root, run = args.root.resolve(strict=True), args.run.resolve(strict=True)
    area = root / "B/outputs/PASP-scale-v1"
    report = args.report.resolve()
    run.relative_to(area)
    report.relative_to(area)
    assert not report.exists() and (args.fraction == "100") == (args.until_epoch == 80)
    resume(root, run, args.fraction, args.until_epoch, report, reuse_stellar_text=args.reuse_stellar_text,
           verify_only=args.verify_only, await_handoff=args.await_handoff)
