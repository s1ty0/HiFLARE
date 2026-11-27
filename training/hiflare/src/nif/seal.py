"""Pin the human-selected validation-stage shortlist BEFORE test evaluation."""
import argparse
from pathlib import Path
import time

from .common import digest, read_json, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rationale", required=True)
    a = p.parse_args()
    records = []
    for name in a.runs:
        directory = Path(name).resolve()
        m = read_json(directory / "run.json")
        if m["status"] != "COMPLETE" or m["is_smoke"] or m["stage"] != "train":
            raise ValueError("Shortlist needs completed nonsmoke trained runs")
        if (directory / "predictions" / "test.npz").exists():
            raise ValueError("This run has already been tested; not a new pre-test selection")
        if not (directory / "metrics" / "val.json").exists():
            raise ValueError("Missing validation results")
        records.append({"run_id": m["run_id"], "directory": str(directory),
                        "checkpoint_sha256": digest(directory / m.get("checkpoint_file", "best.pt")),
                        "run_json_sha256": digest(directory / "run.json"),
                        "config": m["config"], "validation": read_json(directory / "metrics" / "val.json")})
    if len({r["run_id"] for r in records}) != len(records):
        raise ValueError("Duplicate run IDs")
    write_json(a.out, {"created_unix": time.time(), "rationale": a.rationale,
                       "test_information_used_for_this_selection": False,
                       "note": "Original project test set was previously examined. This lock is workflow evidence, not a new untouched test set.",
                       "runs": records}, exclusive=True)
    print("Pinned %d runs: %s" % (len(records), a.out))


if __name__ == "__main__":
    main()
