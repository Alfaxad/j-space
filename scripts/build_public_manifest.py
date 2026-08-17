"""Build a deterministic SHA-256 manifest for the public release."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "manifests" / "public_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    files = {
        path.relative_to(ROOT).as_posix(): sha256(path)
        for path in sorted(ROOT.rglob("*"))
        if path.is_file()
        and path != OUTPUT
        and ".git" not in path.relative_to(ROOT).parts
        and "__pycache__" not in path.relative_to(ROOT).parts
    }
    payload = {
        "dataset_revision": "88308a0ae24f28100bf57b75022c6d471a39f6a8",
        "files": files,
        "generated_utc": "2026-08-18T00:00:00Z",
        "lens_revision": "a4114d7752d11eb546e6cf372213d7e75526d3a1",
        "model_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "project": "j-space",
        "release": "0.1.0",
        "source_private_commit": "310ce0b",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
