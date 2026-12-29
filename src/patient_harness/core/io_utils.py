"""Atomic I/O, ROUND_HALF_UP formatting, checksums, 0600 secrets, and fcntl locking."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterator, Literal
import uuid

from pydantic import BaseModel


class WorkspaceLockError(RuntimeError):
    """Raised when a single-instance workspace flock is already held."""


def _json_default(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def atomic_write_bytes(
    path: Path | str,
    data: bytes,
    *,
    mode: int | None = None,
) -> Path:
    """Atomically write bytes via a sibling *.part temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    create_mode = mode if mode is not None else 0o644
    fd = os.open(part_path, flags, create_mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(part_path, mode)
        os.replace(part_path, target)
    except BaseException:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def atomic_write_text(
    path: Path | str,
    text: str,
    *,
    encoding: str = "utf-8",
    mode: int | None = None,
) -> Path:
    """Atomically write UTF-8 text via *.part + os.replace."""
    return atomic_write_bytes(path, text.encode(encoding), mode=mode)


def atomic_write_json(
    path: Path | str,
    payload: Any,
    *,
    indent: int = 2,
    sort_keys: bool = True,
    mode: int | None = None,
) -> Path:
    """Atomically write deterministic JSON via *.part + os.replace."""
    if isinstance(payload, BaseModel):
        serialized = json.dumps(
            payload.model_dump(mode="json"),
            indent=indent,
            sort_keys=sort_keys,
            ensure_ascii=False,
        )
    else:
        serialized = json.dumps(
            payload,
            indent=indent,
            sort_keys=sort_keys,
            ensure_ascii=False,
            default=_json_default,
        )
    return atomic_write_text(path, serialized + "\n", mode=mode)


def round_half_up(value: int | float | str | Decimal, decimals: int = 1) -> Decimal:
    """Single-step Decimal.ROUND_HALF_UP rounding (avoids float binary/double-rounding drift)."""
    if decimals < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals}")
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    quant = Decimal("1") if decimals == 0 else Decimal("1").scaleb(-decimals)
    return dec.quantize(quant, rounding=ROUND_HALF_UP)


def format_half_up(value: int | float | str | Decimal, decimals: int = 1) -> str:
    """Format a number with exact Decimal.ROUND_HALF_UP to fixed decimal places."""
    return f"{round_half_up(value, decimals=decimals):.{decimals}f}"


def compute_bytes_sha256(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute lowercase hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def compute_md5(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute lowercase hex MD5 checksum of a file."""
    h = hashlib.md5()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(
    path: Path | str,
    expected: str,
    algorithm: Literal["sha256", "md5"] = "sha256",
) -> bool:
    """Verify file checksum against expected hex digest (case-insensitive)."""
    algo = str(algorithm).strip().lower()
    if algo == "sha256":
        actual = compute_sha256(path)
    elif algo == "md5":
        actual = compute_md5(path)
    else:
        raise ValueError(
            f"Unsupported checksum algorithm {algorithm!r}; expected 'sha256' or 'md5'"
        )
    return actual.lower() == expected.strip().lower()


def write_secret_file(path: Path | str, secret_value: str) -> Path:
    """Atomically write a secret file strictly with chmod 0600 permissions from creation."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    written = atomic_write_bytes(target, secret_value.encode("utf-8"), mode=0o600)
    os.chmod(written, 0o600)
    return written


def secure_delete_secret_file(path: Path | str) -> bool:
    """Overwrite secret file bytes with zeros, fsync, and unlink safely (never follows symlinks)."""
    target = Path(path)
    if target.is_symlink():
        target.unlink(missing_ok=True)
        return True
    if not target.exists():
        return False
    try:
        flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(target, flags)
        with os.fdopen(fd, "r+b") as fh:
            size = os.fstat(fh.fileno()).st_size
            if size > 0:
                fh.write(b"\x00" * size)
                fh.flush()
                os.fsync(fh.fileno())
    finally:
        target.unlink(missing_ok=True)
    return True


@contextmanager
def ephemeral_secret_file(directory: Path | str, filename: str, secret_value: str) -> Iterator[Path]:
    """Context manager creating a 0600 secret file and guaranteeing deletion in finally."""
    path = write_secret_file(Path(directory) / filename, secret_value)
    try:
        yield path
    finally:
        secure_delete_secret_file(path)


def append_jsonl_locked(path: Path | str, record: dict[str, Any] | BaseModel) -> None:
    """Process-safe append of one compact JSON line guarded by fcntl.flock."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(record, BaseModel):
        payload = record.model_dump(mode="json")
    else:
        payload = record
    line = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=_json_default) + "\n"
    with target.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read all non-empty JSON objects from a JSONL file."""
    target = Path(path)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


@contextmanager
def workspace_lock(lock_path: Path | str) -> Iterator[Path]:
    """Acquire a non-blocking single-instance fcntl.flock on lock_path."""
    target = Path(lock_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fh = target.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise WorkspaceLockError(f"Workspace lock already held: {target}") from exc
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid={os.getpid()}\n")
        fh.flush()
        yield target
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()
