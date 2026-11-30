#!/usr/bin/env python3
"""Prepare pinned FiNER bytes and record a validation-overlap training filter."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import tempfile

import requests


REPOSITORY = "metaevo-ai/mce-artifact"
PINNED_REVISION = "c63300daef93404e22e2569b3d08e72843e7123b"
EXPECTED_COUNTS = {"train": 200, "val": 100, "test": 100}
ASSETS = [*(f"env/finer/data/{split}.jsonl" for split in EXPECTED_COUNTS),
          "env/finer/finer_environment.py", "env/finer/finer_context.py"]


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def fetch_assets(session: requests.Session, revision: str) -> dict[str, bytes]:
    """Try raw GitHub twice overall, then use the pinned GitHub tarball."""
    assets: dict[str, bytes] = {}
    failures = 0
    for asset in ASSETS:
        while asset not in assets and failures < 2:
            try:
                response = session.get(
                    f"https://raw.githubusercontent.com/{REPOSITORY}/{revision}/{asset}",
                    timeout=(15, 90),
                )
                response.raise_for_status()
                assets[asset] = response.content
            except requests.RequestException:
                failures += 1
        if failures >= 2:
            break
    if len(assets) == len(ASSETS):
        return assets
    response = session.get(
        f"https://codeload.github.com/{REPOSITORY}/tar.gz/{revision}",
        timeout=(15, 180),
    )
    response.raise_for_status()
    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
        for asset in ASSETS:
            matches = [member for member in archive.getmembers()
                       if member.isfile() and member.name.partition("/")[2] == asset]
            if len(matches) != 1:
                raise ValueError(f"Pinned archive does not contain exactly one {asset}")
            stream = archive.extractfile(matches[0])
            if stream is None:
                raise ValueError(f"Cannot read {asset} from pinned archive")
            assets[asset] = stream.read()
    return assets


def local_assets(source_dir: Path) -> dict[str, bytes]:
    """Accept an already downloaded pinned checkout or flat source cache."""
    assets = {}
    for asset in ASSETS:
        path = source_dir / asset
        if not path.is_file():
            path = source_dir / Path(asset).name
        assets[asset] = path.read_bytes()
    return assets


def inspect_datasets(assets: dict[str, bytes]) -> dict:
    """Check schema and hash question identities; never display held-out rows.

    Source duplicates are reported, not rewritten. Training rows sharing a
    normalized question with validation receive an explicit exclusion manifest.
    """
    query_splits: dict[str, set[str]] = {}
    split_fingerprints: dict[str, list[str]] = {}
    files: dict[str, dict] = {}
    duplicate_rows: dict[str, int] = {}
    for split, expected_count in EXPECTED_COUNTS.items():
        asset = f"env/finer/data/{split}.jsonl"
        content = assets[asset]
        rows = [json.loads(line) for line in content.decode("utf-8").splitlines()
                if line.strip()]
        if len(rows) != expected_count:
            raise ValueError(f"{split}: expected {expected_count} rows, found {len(rows)}")
        fingerprints = []
        for ordinal, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"{split} row {ordinal}: expected an object")
            query, label = row.get("question"), row.get("target")
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"{split} row {ordinal}: question must be nonempty text")
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{split} row {ordinal}: target must be nonempty text")
            fingerprint = sha256(" ".join(query.split()).encode("utf-8"))
            fingerprints.append(fingerprint)
            query_splits.setdefault(fingerprint, set()).add(split)
        split_fingerprints[split] = fingerprints
        duplicate_rows[split] = len(fingerprints) - len(set(fingerprints))
        files[f"{split}.jsonl"] = {
            "source_path": asset, "sha256": sha256(content),
            "bytes": len(content), "count": len(rows),
            "unique_questions": len(set(fingerprints)),
        }
    overlap_count = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap_count[f"{left}_{right}"] = len(
            set(split_fingerprints[left]) & set(split_fingerprints[right]))
    validation_hashes = set(split_fingerprints["val"])
    excluded_ids = [str(index) for index, fingerprint in enumerate(split_fingerprints["train"])
                    if fingerprint in validation_hashes]
    for stem in ("finer_environment", "finer_context"):
        asset = f"env/finer/{stem}.py"
        source = assets[asset]
        ast.parse(source.decode("utf-8"))
        files[f"upstream_{stem}.py"] = {
            "source_path": asset, "sha256": sha256(source), "bytes": len(source),
        }
    return {
        "files": files,
        "duplicate_rows": duplicate_rows,
        "overlap_count": overlap_count,
        "cross_split_duplicate_queries": sum(len(splits) > 1 for splits in query_splits.values()),
        "train_excluded_ids_for_validation_overlap": excluded_ids,
        "effective_train_count": EXPECTED_COUNTS["train"] - len(excluded_ids),
        "question_identity": "sha256(UTF-8 question with whitespace collapsed)",
    }


def prepare(output: Path, revision: str = PINNED_REVISION,
            source_dir: Path | None = None) -> dict:
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("--revision must be a full 40-character Git commit SHA")
    revision = revision.lower()
    if revision != PINNED_REVISION:
        raise ValueError("This adapter requires its reviewed PINNED_REVISION")
    if source_dir is not None:
        assets = local_assets(source_dir)
    else:
        session = requests.Session()
        session.trust_env = False
        session.headers["User-Agent"] = "rsi-context-project-data-preparation/1"
        try:
            assets = fetch_assets(session, revision)
        finally:
            session.close()
    report = inspect_datasets(assets)
    manifest = {
        "schema_version": 1,
        "repository": f"https://github.com/{REPOSITORY}",
        "revision": revision, "expected_counts": EXPECTED_COUNTS,
        "acquisition": "local-source" if source_dir is not None else "github-pinned",
        **report,
    }
    output.mkdir(parents=True, exist_ok=True)
    # All assets pass validation before any final file is replaced.
    with tempfile.TemporaryDirectory(prefix=".prepare-finer-", dir=output) as staging:
        staging_path = Path(staging)
        for filename, metadata in report["files"].items():
            (staging_path / filename).write_bytes(assets[metadata["source_path"]])
        (staging_path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for filename in [*report["files"], "manifest.json"]:
            (staging_path / filename).replace(output / filename)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument("--output", type=Path, default=Path("data/finer"))
    parser.add_argument("--source-dir", type=Path,
                        help="Existing pinned checkout or flat five-file source cache")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.revision, args.source_dir), indent=2))


if __name__ == "__main__":
    main()
