from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Mapping

from .model_escalation import ModelEscalationRequest


_SCHEMA = "1.0"
_STATUSES = {"pending", "claimed", "completed", "abandoned"}
_PHASES = {"task_understanding", "planning", "execution"}
_TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


class ModelEscalationHandoffError(RuntimeError):
    """Invalid or conflicting durable model-escalation handoff."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ModelEscalationHandoffError(f"{name} must be non-empty text.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ModelEscalationHandoffError(f"Invalid {name}.") from exc
    if parsed.tzinfo is None or parsed.utcoffset().total_seconds() != 0:
        raise ModelEscalationHandoffError(f"{name} must use UTC.")
    return value


def _nonnegative(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelEscalationHandoffError(
            f"{name} must be a non-negative integer."
        )
    return value


def _text(value: Any, name: str, maximum: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelEscalationHandoffError(f"{name} must be non-empty text.")
    if len(value) > maximum:
        raise ModelEscalationHandoffError(f"{name} is too long.")
    return value


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ModelEscalationHandoffError(
                f"Duplicate JSON field: {key}"
            )
        result[key] = value
    return result


@dataclass(frozen=True, slots=True)
class ModelEscalationHandoff:
    handoff_id: str
    task_id: str
    step_id: str
    plan_revision: int
    source_task_revision: int
    request: ModelEscalationRequest
    phase: str
    revision: int = 0
    status: str = "pending"
    claim_id: str | None = None
    claim_expires_at: str | None = None
    fencing_token: int = 0
    schema_version: str = "1.1"
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self):
        _text(self.handoff_id, "handoff_id", 128)
        if not isinstance(self.task_id, str) or not _TASK_ID.fullmatch(self.task_id):
            raise ModelEscalationHandoffError("Invalid task_id.")
        _text(self.step_id, "step_id", 128)
        if self.phase not in _PHASES:
            raise ModelEscalationHandoffError("Invalid phase.")
        if not isinstance(self.request, ModelEscalationRequest):
            raise ModelEscalationHandoffError("Invalid escalation request.")
        if isinstance(self.plan_revision, bool) or not isinstance(
            self.plan_revision, int
        ) or self.plan_revision < 1:
            raise ModelEscalationHandoffError("Invalid plan_revision.")
        _nonnegative(self.source_task_revision, "source_task_revision")
        _nonnegative(self.revision, "revision")
        if self.status not in _STATUSES:
            raise ModelEscalationHandoffError("Invalid handoff status.")
        if self.claim_id is not None:
            _text(self.claim_id, "claim_id", 128)
        if self.status == "pending" and self.claim_id is not None:
            raise ModelEscalationHandoffError(
                "Pending handoff cannot have a claim_id."
            )
        if self.status != "pending" and self.claim_id is None:
            raise ModelEscalationHandoffError(
                "Claimed or terminal handoff requires claim_id."
            )
        if self.schema_version not in {"1.0", "1.1"}:
            raise ModelEscalationHandoffError("Unsupported schema version.")
        _nonnegative(self.fencing_token, "fencing_token")
        if self.schema_version == "1.1":
            if self.status != "pending" and self.claim_expires_at is None:
                raise ModelEscalationHandoffError("Claim lease is required.")
            if self.status == "pending" and self.claim_expires_at is not None:
                raise ModelEscalationHandoffError("Pending handoff cannot have a lease.")
            if self.status != "pending" and self.fencing_token < 1:
                raise ModelEscalationHandoffError("Claim fencing token must be positive.")
        if self.claim_expires_at is not None:
            _timestamp(self.claim_expires_at, "claim_expires_at")
        if self.created_at:
            _timestamp(self.created_at, "created_at")
        if self.updated_at:
            _timestamp(self.updated_at, "updated_at")

    def to_dict(self) -> dict[str, Any]:
        request = self.request
        data = {
            "schema_version": self.schema_version,
            "handoff_id": self.handoff_id,
            "task_id": self.task_id,
            "step_id": self.step_id,
            "plan_revision": self.plan_revision,
            "source_task_revision": self.source_task_revision,
            "phase": self.phase,
            "request": {
                "reason": request.reason,
                "unresolved_problem": request.unresolved_problem,
                "attempted_approaches": list(request.attempted_approaches),
                "remaining_objective": request.remaining_objective,
                "context_summary": request.context_summary,
            },
            "revision": self.revision,
            "status": self.status,
            "claim_id": self.claim_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        if self.schema_version == "1.1":
            data["claim_expires_at"] = self.claim_expires_at
            data["fencing_token"] = self.fencing_token
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]):
        if not isinstance(data, Mapping):
            raise ModelEscalationHandoffError("Record must be a mapping.")

        schema = data.get("schema_version")
        common = {
            "schema_version", "handoff_id", "task_id", "step_id",
            "plan_revision", "source_task_revision", "phase", "request",
            "revision", "status", "claim_id", "created_at", "updated_at",
        }

        if schema == "1.0":
            expected = common
            lease_expiry = None
            fencing_token = 0
        elif schema == "1.1":
            expected = common | {"claim_expires_at", "fencing_token"}
            lease_expiry = data.get("claim_expires_at")
            fencing_token = data.get("fencing_token")
        else:
            raise ModelEscalationHandoffError("Unsupported schema version.")

        if set(data) != expected:
            raise ModelEscalationHandoffError("Invalid handoff record fields.")

        request_data = data["request"]
        request_fields = {
            "reason", "unresolved_problem", "attempted_approaches",
            "remaining_objective", "context_summary",
        }
        if not isinstance(request_data, dict) or set(request_data) != request_fields:
            raise ModelEscalationHandoffError("Invalid request fields.")

        approaches = request_data["attempted_approaches"]
        if not isinstance(approaches, list):
            raise ModelEscalationHandoffError("Invalid attempted_approaches.")

        request = ModelEscalationRequest(
            reason=request_data["reason"],
            unresolved_problem=request_data["unresolved_problem"],
            attempted_approaches=tuple(approaches),
            remaining_objective=request_data["remaining_objective"],
            context_summary=request_data["context_summary"],
        )

        return cls(
            handoff_id=data["handoff_id"],
            task_id=data["task_id"],
            step_id=data["step_id"],
            plan_revision=data["plan_revision"],
            source_task_revision=data["source_task_revision"],
            phase=data["phase"],
            request=request,
            revision=data["revision"],
            status=data["status"],
            claim_id=data["claim_id"],
            claim_expires_at=lease_expiry,
            fencing_token=fencing_token,
            schema_version=schema,
            created_at=_timestamp(data["created_at"], "created_at"),
            updated_at=_timestamp(data["updated_at"], "updated_at"),
        )



@contextmanager
def _file_lock(path: Path):
    key = str(path.resolve())
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(key, threading.RLock())

    with lock:
        lock_path = path.with_suffix(path.suffix + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class ModelEscalationHandoffStore:
    """Independent atomic JSON store with revision CAS and process locks."""

    def __init__(self, directory: str | Path, *, clock=None, lease_seconds: int = 60):
        if not isinstance(directory, (str, Path)):
            raise TypeError("directory must be a path.")
        if not isinstance(directory, (str, Path)):
            raise TypeError("directory must be a path.")
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or not 5 <= lease_seconds <= 3600:
            raise ValueError("lease_seconds must be between 5 and 3600.")
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._clock = clock if clock is not None else (lambda: datetime.now(timezone.utc))
        self.lease_seconds = lease_seconds

    def _now(self) -> datetime:
        value = self._clock()
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ModelEscalationHandoffError("Clock must return an aware UTC datetime.")
        return value.astimezone(timezone.utc)

    def _now_text(self) -> str:
        return self._now().isoformat()

    def _path(self, task_id: str, step_id: str, plan_revision: int) -> Path:
        if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
            raise ModelEscalationHandoffError("Invalid task_id.")
        _text(step_id, "step_id", 128)
        if isinstance(plan_revision, bool) or not isinstance(plan_revision, int) or plan_revision < 1:
            raise ModelEscalationHandoffError("Invalid plan_revision.")
        digest = hashlib.sha256(step_id.encode("utf-8")).hexdigest()
        path = (self.directory / f"{task_id}-p{plan_revision}-{digest}.json").resolve()
        if path.parent != self.directory:
            raise ModelEscalationHandoffError("Handoff path escapes directory.")
        return path

    def _read_unlocked(self, path: Path, task_id: str, step_id: str):
        if not path.is_file():
            raise ModelEscalationHandoffError("Handoff not found.")
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw, object_pairs_hook=_unique_pairs)
            record = ModelEscalationHandoff.from_dict(data)
        except ModelEscalationHandoffError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ModelEscalationHandoffError(
                f"Cannot read handoff: {type(exc).__name__}: {exc}"
            ) from exc
        if record.task_id != task_id or record.step_id != step_id:
            raise ModelEscalationHandoffError("Handoff identity mismatch.")
        return record

    def _write_unlocked(self, path: Path, record: ModelEscalationHandoff):
        payload = json.dumps(
            record.to_dict(), ensure_ascii=False, sort_keys=True,
            separators=(",", ":"),
        ) + "\n"
        fd, temporary = tempfile.mkstemp(
            prefix=path.name + ".", suffix=".tmp", dir=str(self.directory)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def create(
        self, *, task_id: str, step_id: str, plan_revision: int,
        source_task_revision: int, request: ModelEscalationRequest,
        phase: str,
    ) -> ModelEscalationHandoff:
        import uuid
        path = self._path(task_id, step_id, plan_revision)
        now = self._now_text()
        record = ModelEscalationHandoff(
            handoff_id=uuid.uuid4().hex,
            task_id=task_id,
            step_id=step_id,
            plan_revision=plan_revision,
            source_task_revision=source_task_revision,
            request=request,
            phase=phase,
            revision=0,
            status="pending",
            claim_id=None,
            created_at=now,
            updated_at=now,
            schema_version="1.1",
        )
        with _file_lock(path):
            if path.exists():
                raise ModelEscalationHandoffError(
                    "A handoff already exists for this task step and plan revision."
                )
            self._write_unlocked(path, record)
        return record

    def load(self, *, task_id: str, step_id: str, plan_revision: int = 1) -> ModelEscalationHandoff:
        path = self._path(task_id, step_id, plan_revision)
        with _file_lock(path):
            return self._read_unlocked(path, task_id, step_id)

    def load_if_exists(
        self, *, task_id: str, step_id: str, plan_revision: int = 1
    ) -> ModelEscalationHandoff | None:
        """Return None only when no handoff file exists.

        Existing but malformed records remain hard errors. A dangling
        symlink is not treated as an absent record.
        """
        path = self._path(task_id, step_id, plan_revision)
        with _file_lock(path):
            if not path.exists() and not path.is_symlink():
                return None
            return self._read_unlocked(path, task_id, step_id)

    def _owned_claim(
        self, current: ModelEscalationHandoff, *,
        expected_revision: int, claim_id: str, fencing_token: int,
    ) -> None:
        _nonnegative(expected_revision, "expected_revision")
        _text(claim_id, "claim_id", 128)
        _nonnegative(fencing_token, "fencing_token")

        if current.revision != expected_revision:
            raise ModelEscalationHandoffError("Stale handoff revision.")
        if current.status != "claimed":
            raise ModelEscalationHandoffError("Handoff is not claimed.")
        if current.schema_version != "1.1" or current.claim_expires_at is None:
            raise ModelEscalationHandoffError("Legacy claimed handoff requires manual intervention.")
        if current.claim_id != claim_id:
            raise ModelEscalationHandoffError("Claim owner mismatch.")
        if current.fencing_token != fencing_token:
            raise ModelEscalationHandoffError("Stale fencing token.")

        expiry = datetime.fromisoformat(current.claim_expires_at.replace("Z", "+00:00"))
        if self._now() >= expiry:
            raise ModelEscalationHandoffError("Claim lease has expired.")

    def claim(
        self, *, task_id: str, step_id: str, plan_revision: int,
        expected_revision: int, claim_id: str,
    ) -> ModelEscalationHandoff:
        _nonnegative(expected_revision, "expected_revision")
        _text(claim_id, "claim_id", 128)
        path = self._path(task_id, step_id, plan_revision)

        with _file_lock(path):
            current = self._read_unlocked(path, task_id, step_id)
            if current.revision != expected_revision:
                raise ModelEscalationHandoffError("Stale handoff revision.")
            if current.status != "pending":
                raise ModelEscalationHandoffError("Only pending handoffs can be claimed.")

            now = self._now()
            updated = replace(
                current,
                revision=current.revision + 1,
                status="claimed",
                claim_id=claim_id,
                claim_expires_at=(now + timedelta(seconds=self.lease_seconds)).isoformat(),
                fencing_token=current.fencing_token + 1,
                schema_version="1.1",
                updated_at=now.isoformat(),
            )
            self._write_unlocked(path, updated)
            return updated

    def renew_claim(
        self, *, task_id: str, step_id: str, plan_revision: int,
        expected_revision: int, claim_id: str, fencing_token: int,
    ) -> ModelEscalationHandoff:
        path = self._path(task_id, step_id, plan_revision)

        with _file_lock(path):
            current = self._read_unlocked(path, task_id, step_id)
            self._owned_claim(
                current,
                expected_revision=expected_revision,
                claim_id=claim_id,
                fencing_token=fencing_token,
            )
            now = self._now()
            updated = replace(
                current,
                revision=current.revision + 1,
                claim_expires_at=(now + timedelta(seconds=self.lease_seconds)).isoformat(),
                updated_at=now.isoformat(),
            )
            self._write_unlocked(path, updated)
            return updated

    def reclaim_expired(
        self, *, task_id: str, step_id: str, plan_revision: int,
        expected_revision: int, claim_id: str,
    ) -> ModelEscalationHandoff:
        _nonnegative(expected_revision, "expected_revision")
        _text(claim_id, "claim_id", 128)
        path = self._path(task_id, step_id, plan_revision)

        with _file_lock(path):
            current = self._read_unlocked(path, task_id, step_id)
            if current.revision != expected_revision:
                raise ModelEscalationHandoffError("Stale handoff revision.")
            if current.status != "claimed":
                raise ModelEscalationHandoffError("Only claimed handoffs can be reclaimed.")
            if current.schema_version != "1.1" or current.claim_expires_at is None:
                raise ModelEscalationHandoffError("Legacy claimed handoff requires manual intervention.")

            now = self._now()
            expiry = datetime.fromisoformat(current.claim_expires_at.replace("Z", "+00:00"))
            if now < expiry:
                raise ModelEscalationHandoffError("Claim lease has not expired.")

            updated = replace(
                current,
                revision=current.revision + 1,
                claim_id=claim_id,
                claim_expires_at=(now + timedelta(seconds=self.lease_seconds)).isoformat(),
                fencing_token=current.fencing_token + 1,
                updated_at=now.isoformat(),
            )
            self._write_unlocked(path, updated)
            return updated

    def complete(
        self, *, task_id: str, step_id: str, plan_revision: int,
        expected_revision: int, claim_id: str, fencing_token: int,
    ) -> ModelEscalationHandoff:
        return self._finish(
            task_id=task_id,
            step_id=step_id,
            plan_revision=plan_revision,
            expected_revision=expected_revision,
            claim_id=claim_id,
            fencing_token=fencing_token,
            status="completed",
        )

    def abandon(
        self, *, task_id: str, step_id: str, plan_revision: int,
        expected_revision: int, claim_id: str, fencing_token: int,
    ) -> ModelEscalationHandoff:
        return self._finish(
            task_id=task_id,
            step_id=step_id,
            plan_revision=plan_revision,
            expected_revision=expected_revision,
            claim_id=claim_id,
            fencing_token=fencing_token,
            status="abandoned",
        )

    def _finish(
        self, *, task_id: str, step_id: str, plan_revision: int,
        expected_revision: int, claim_id: str, fencing_token: int,
        status: str,
    ) -> ModelEscalationHandoff:
        path = self._path(task_id, step_id, plan_revision)

        with _file_lock(path):
            current = self._read_unlocked(path, task_id, step_id)
            self._owned_claim(
                current,
                expected_revision=expected_revision,
                claim_id=claim_id,
                fencing_token=fencing_token,
            )
            updated = replace(
                current,
                revision=current.revision + 1,
                status=status,
                updated_at=self._now_text(),
            )
            self._write_unlocked(path, updated)
            return updated
