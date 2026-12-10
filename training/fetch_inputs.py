"""Fetch and verify the public inputs for the Kepler development benchmark."""

import argparse
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen


TRAINING = Path(__file__).resolve().parent
REPO = TRAINING.parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


SOURCES = read_json(TRAINING / "input-sources.json")


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def verify_file(path, spec):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See docs/reproduction.md for download instructions.")
    if path.stat().st_size != spec["bytes"] or file_digest(path) != spec["sha256"]:
        raise ValueError(f"Size or SHA-256 differs for {path}. Expected {spec['bytes']} bytes and {spec['sha256']}.")


def receive(url, stream, start, length, total, ranged):
    headers = {"User-Agent": "HiFLARE-reproduction/1.0"}
    end = start + length - 1
    if ranged:
        headers["Range"] = f"bytes={start}-{end}"
        # Distinct URLs keep intermediate caches from reusing a different byte range.
        url += f"&repro-range={start}-{end}"
    request = Request(url, headers=headers)
    for attempt in range(3):
        stream.seek(start)
        stream.truncate()
        try:
            with urlopen(request, timeout=45) as response:
                if ranged and (response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}"):
                    raise ValueError("The source returned an unexpected byte range")
                size = 0
                for chunk in iter(lambda: response.read(2**20), b""):
                    size += len(chunk)
                    if size > length:
                        raise ValueError("Download exceeds its pinned size")
                    stream.write(chunk)
                if size != length:
                    raise ValueError(f"Expected {length} bytes, received {size}")
            return
        except (OSError, ValueError, HTTPException):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def fetch(path, spec, url, verify_only):
    if path.exists() or verify_only:
        verify_file(path, spec)
        print(f"Verified {path.name}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name} ({spec['bytes']:,} bytes)", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".download-") as folder:
        partial = Path(folder) / path.name
        total = spec["bytes"]
        block = spec.get("range_bytes", total)
        try:
            with partial.open("wb") as stream:
                for start in range(0, total, block):
                    length = min(block, total - start)
                    receive(url, stream, start, length, total, block != total)
                    end = start + length
                    if block != total and (end % (block * 4) == 0 or end == total):
                        print(f"  {end:,}/{total:,} bytes", flush=True)
            verify_file(partial, spec)
        except (OSError, ValueError, HTTPException) as error:
            raise RuntimeError(f"Could not verify {path.name} from {url}. See docs/reproduction.md.") from error
        if path.exists():
            verify_file(path, spec)
        else:
            partial.replace(path)
        print(f"Verified {path.name}", flush=True)


def verify_flare_checkout(path):
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCES["flare_revision"]:
        raise ValueError(f"FLARE at {path} must be at {SOURCES['flare_revision']}, found {revision}")
    if subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True):
        raise ValueError(f"FLARE has changes to tracked files at {path}. Use a clean upstream checkout.")


def fetch_flare(work, verify_only):
    target = work / "FLARE-main"
    if not target.exists() and not verify_only:
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work, prefix=".flare-") as folder:
            checkout = Path(folder) / "source"
            subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
            git = ["git", "-C", str(checkout)]
            subprocess.run([*git, "config", "core.autocrlf", "false"], check=True)
            subprocess.run([*git, "fetch", "--quiet", "--depth=1", SOURCES["flare_repository"],
                            SOURCES["flare_revision"]], check=True)
            subprocess.run([*git, "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
            verify_flare_checkout(checkout)
            checkout.rename(target)
    verify_flare_checkout(target)
    print(f"Verified FLARE revision {SOURCES['flare_revision']}", flush=True)
    bert_url = f"https://huggingface.co/google-bert/bert-base-uncased/resolve/{SOURCES['bert_revision']}"
    for name, spec in SOURCES["bert"].items():
        fetch(work / "bert-base-uncased" / name, spec, f"{bert_url}/{name}?download=true", verify_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--assets", choices=("data", "flare", "all"), default="all")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.assets in ("data", "all"):
        for name, spec in SOURCES["data"].items():
            fetch(args.work / "input" / name, spec, spec["url"], args.verify_only)
    if args.assets in ("flare", "all"):
        fetch_flare(args.work, args.verify_only)
