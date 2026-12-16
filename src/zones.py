"""Landing and archive zones, shared by every source module.

Landing is a temporary drop zone: a payload sits there, exactly as received,
only until it has been archived, curated and registered. Then it is deleted.

Archive is the permanent, immutable record: a gzip copy of the exact bytes,
plus a .meta.json sidecar describing the request. Files are never edited;
a re-fetch is stored as a new *version* next to the old one.

    landing/<dataset>/<batch_id>/<name>                 payload
    landing/<dataset>/<batch_id>/<name>.meta.json       sidecar (written last = item complete)
    archive/<dataset>/year=YYYY/<name>.gz               gzip of the payload
    archive/<dataset>/year=YYYY/<name>.meta.json        sidecar
"""
import gzip
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import config as C


def now_utc() -> str:
    """Current UTC time as an ISO-8601 string, e.g. '2026-12-16T13:30:00Z'."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp() -> str:
    """Compact UTC timestamp for file names and batch ids, e.g. '20261216T133000Z'."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256(data: bytes) -> str:
    """Hex SHA-256 of a byte string; used to prove archive copies are exact."""
    return hashlib.sha256(data).hexdigest()


def rel(path: Path) -> str:
    """Path relative to the lake root with forward slashes (portable across Windows/Linux).

    The catalog stores these, so the lake folder can be moved without breaking it.
    """
    return Path(path).resolve().relative_to(C.LAKE.resolve()).as_posix()


def lake_path(relative: str) -> Path:
    """Inverse of rel(): turn a catalog path back into a real path on disk."""
    return C.LAKE / Path(relative)


def land(dataset: str, batch_id: str, name: str, payload: bytes, meta: dict) -> tuple[Path, dict]:
    """Write a payload into landing exactly as received, plus its sidecar.

    Args:
        dataset: e.g. 'earthquakes'.
        batch_id: the ingestion run this item belongs to.
        name: file name, e.g. 'earthquakes_2023_20261216T133000Z.csv'.
        payload: raw response bytes.
        meta: request/response facts (url, params, status, ...).

    Returns:
        (path of the landed payload, completed meta dict incl. size and sha256).
    """
    folder = C.LANDING / dataset / batch_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(payload)
    meta = {**meta, "dataset": dataset, "batch_id": batch_id, "name": name,
            "raw_bytes": len(payload), "sha256": sha256(payload), "landed_at": now_utc()}
    # The sidecar is written LAST: its presence means "this item landed completely".
    (folder / f"{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return path, meta


def archive(landing_path: Path, meta: dict, partition: str) -> tuple[Path, dict]:
    """Copy a landed payload into the archive as gzip, verify it, write its sidecar.

    The gzip is first written to a .tmp file, decompressed again and checked
    against the sha256 taken at landing; only then is it renamed into place.
    A crash therefore never leaves a half-written archive file behind.

    Args:
        landing_path: payload in landing.
        meta: sidecar dict returned by land().
        partition: partition folder, e.g. 'year=2023'.

    Returns:
        (archive file path, meta extended with archive size and time).
    """
    dest = C.ARCHIVE / meta["dataset"] / partition / f"{meta['name']}.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = landing_path.read_bytes()
    tmp = dest.with_name(dest.name + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=9) as f:
        f.write(data)
    with gzip.open(tmp, "rb") as f:
        if sha256(f.read()) != meta["sha256"]:
            tmp.unlink()
            raise IOError(f"checksum mismatch while archiving {landing_path.name}")
    tmp.replace(dest)
    meta = {**meta, "partition": partition, "archived_at": now_utc(),
            "archive_bytes": dest.stat().st_size}
    (dest.parent / f"{meta['name']}.meta.json").write_text(json.dumps(meta, indent=1),
                                                          encoding="utf-8")
    return dest, meta


def quarantine(landing_path: Path, reason: str) -> Path:
    """Move a payload that failed validation to landing/_failed/ with a reason file.

    Nothing invalid ever reaches the archive, but the evidence is kept for debugging.
    """
    dataset = landing_path.parent.parent.name
    dest_dir = C.FAILED / dataset
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / landing_path.name
    shutil.move(str(landing_path), dest)
    sidecar = landing_path.with_name(landing_path.name + ".meta.json")
    if sidecar.exists():
        shutil.move(str(sidecar), dest_dir / sidecar.name)
    (dest_dir / f"{landing_path.name}.reason.txt").write_text(reason, encoding="utf-8")
    _remove_if_empty(landing_path.parent)
    return dest


def clear_landing(landing_path: Path) -> None:
    """Delete a payload and its sidecar from landing once it is safely archived + registered."""
    landing_path.unlink(missing_ok=True)
    landing_path.with_name(landing_path.name + ".meta.json").unlink(missing_ok=True)
    _remove_if_empty(landing_path.parent)


def read_archived(path: Path) -> bytes:
    """Return the original payload bytes of an archived .gz file."""
    with gzip.open(path, "rb") as f:
        return f.read()


def _remove_if_empty(folder: Path) -> None:
    """Remove an empty batch folder so landing does not fill up with empty directories."""
    if folder.exists() and not any(folder.iterdir()):
        folder.rmdir()
