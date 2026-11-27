"""New-output-only filesystem and source identity helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .contracts import canonical_bytes, digest


def file_hash(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def source_identity(path: Path, row_key: str, episode: str,
                    *, episode_namespace: str) -> dict:
    """Use one declared run/episode namespace across all artifacts of a run.

    File hashes distinguish samples; episodes deliberately do not use file
    hashes, so copies/adapters of one run cannot cross train/evaluation sets.
    The source adapter must resolve run aliases before calling this helper.
    """
    if not row_key or not episode or not episode_namespace:
        raise ValueError("source row, episode and shared episode namespace required")
    artifact = file_hash(path)
    return {
        "source_path": str(Path(path).resolve()), "source_sha256": artifact,
        "source_row_key": row_key,
        "sample_id": digest([artifact, row_key]),
        "episode_namespace": episode_namespace,
        "episode_id": digest([episode_namespace, episode]),
    }


def read_jsonl(path: Path) -> list[dict]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON value: {value}")

    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank JSONL row at {path}:{line_number}")
            value = json.loads(line, parse_constant=reject_constant)
            if not isinstance(value, dict):
                raise ValueError(f"non-object JSONL row at {path}:{line_number}")
            rows.append(value)
    return rows


def new_directory(path: Path, *, protected_inputs: Iterable[Path] = ()) -> Path:
    path = Path(path).resolve()
    if any(part.casefold() in {"runs", "paper_assets", "my_paper"} for part in path.parts):
        raise ValueError("output must be outside protected historical roots")
    for source in protected_inputs:
        source = Path(source).resolve()
        source_root = source if source.is_dir() else source.parent
        if path == source_root or source_root in path.parents:
            raise ValueError("output overlaps a source directory")
    # exist_ok=False rejects resume/overwrite, including partially written jobs.
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: Path, value: Any) -> None:
    payload = canonical_bytes(value).decode("utf-8")
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload + "\n")


def write_jsonl(path: Path, values: Iterable[dict]) -> None:
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        for value in values:
            handle.write(canonical_bytes(value).decode("utf-8") + "\n")
