"""Durable storage for complete MCP tool results."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


class ToolResultStoreError(RuntimeError):
    """Invalid, missing, or corrupted tool result artifact."""


_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.RLock:
    key = str(path)
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


def _encode(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ToolResultStoreError(
            f"Tool result is not valid JSON data: {exc}"
        ) from exc


class ToolResultStore:
    """Store complete tool results separately from task-state JSON."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_id(value: str, name: str) -> str:
        if not isinstance(value, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value
        ):
            raise ToolResultStoreError(f"Invalid {name}.")
        return value

    def _task_directory(self, task_id: str) -> Path:
        task_id = self._validate_id(task_id, "task_id")
        path = (self.directory / task_id).resolve()
        if path.parent != self.directory:
            raise ToolResultStoreError("Task path escapes result directory.")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _artifact_path(self, task_id: str, artifact_id: str) -> Path:
        if not isinstance(artifact_id, str) or not re.fullmatch(
            r"[a-f0-9]{64}", artifact_id
        ):
            raise ToolResultStoreError("Invalid artifact_id.")
        directory = self._task_directory(task_id)
        path = (directory / f"{artifact_id}.json").resolve()
        if path.parent != directory:
            raise ToolResultStoreError("Artifact path escapes task directory.")
        return path

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        fd, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=str(path.parent),
        )
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise

    def put(
        self,
        *,
        task_id: str,
        step_id: str,
        tool_call_id: str,
        tool_name: str,
        result: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist one complete successful tool result and return its manifest."""
        step_id = self._validate_id(step_id, "step_id")
        tool_call_id = self._validate_id(tool_call_id, "tool_call_id")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ToolResultStoreError("tool_name must be non-empty.")
        if not isinstance(result, Mapping):
            raise ToolResultStoreError("result must be a mapping.")

        raw = _encode(dict(result))
        digest = hashlib.sha256(raw).hexdigest()
        identity = "\0".join((task_id, step_id, tool_call_id)).encode("utf-8")
        artifact_id = hashlib.sha256(identity).hexdigest()

        envelope = {
            "schema_version": "1",
            "artifact_id": artifact_id,
            "task_id": task_id,
            "step_id": step_id,
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "sha256": digest,
            "size_bytes": len(raw),
            "result": json.loads(raw.decode("utf-8")),
        }
        encoded = _encode(envelope)
        path = self._artifact_path(task_id, artifact_id)

        with _lock_for(path):
            if path.exists():
                existing = self._load_envelope(path)
                if (
                    existing.get("sha256") != digest
                    or existing.get("tool_name") != tool_name
                ):
                    raise ToolResultStoreError(
                        "Artifact identity collision or conflicting retry."
                    )
                return self._manifest(existing)

            self._atomic_write(path, encoded)

        return self._manifest(envelope)

    @staticmethod
    def _manifest(envelope: Mapping[str, Any]) -> dict[str, Any]:
        result = envelope["result"]
        return {
            "artifact_id": envelope["artifact_id"],
            "task_id": envelope["task_id"],
            "step_id": envelope["step_id"],
            "tool_call_id": envelope["tool_call_id"],
            "tool_name": envelope["tool_name"],
            "sha256": envelope["sha256"],
            "size_bytes": envelope["size_bytes"],
            "top_level_keys": (
                sorted(str(key) for key in result.keys())
                if isinstance(result, Mapping) else []
            ),
        }

    @staticmethod
    def _load_envelope(path: Path) -> dict[str, Any]:
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ToolResultStoreError(
                f"Unable to read artifact: {type(exc).__name__}: {exc}"
            ) from exc

        if not isinstance(envelope, dict) or "result" not in envelope:
            raise ToolResultStoreError("Artifact envelope is invalid.")

        raw = _encode(envelope["result"])
        actual = hashlib.sha256(raw).hexdigest()
        if actual != envelope.get("sha256"):
            raise ToolResultStoreError("Artifact SHA-256 verification failed.")
        if len(raw) != envelope.get("size_bytes"):
            raise ToolResultStoreError("Artifact size verification failed.")
        return envelope

    def get(self, task_id: str, artifact_id: str) -> dict[str, Any]:
        """Return the complete original result after integrity verification."""
        path = self._artifact_path(task_id, artifact_id)
        if not path.is_file():
            raise ToolResultStoreError("Artifact does not exist.")
        envelope = self._load_envelope(path)
        if envelope.get("task_id") != task_id:
            raise ToolResultStoreError("Artifact task_id mismatch.")
        return envelope["result"]

    def read(
        self,
        task_id: str,
        artifact_id: str,
        *,
        path: str = "",
        offset: int = 0,
        limit: int = 100,
        max_bytes: int = 8192,
    ) -> dict[str, Any]:
        """Read bounded JSON data; paginate arrays by item count and bytes."""
        if not isinstance(path, str):
            raise ToolResultStoreError("path must be a string.")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ToolResultStoreError("offset must be a non-negative integer.")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ToolResultStoreError("limit must be between 1 and 100.")
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or not 256 <= max_bytes <= 8192
        ):
            raise ToolResultStoreError("max_bytes must be between 256 and 8192.")

        value: Any = self.get(task_id, artifact_id)
        if path:
            for part in path.split("."):
                if not part:
                    raise ToolResultStoreError("Field path contains an empty segment.")

                if isinstance(value, Mapping) and part in value:
                    value = value[part]
                elif isinstance(value, list) and part.isdigit():
                    index = int(part)
                    if index >= len(value):
                        raise ToolResultStoreError(
                            f"Array index out of range: {index}"
                        )
                    value = value[index]
                else:
                    raise ToolResultStoreError(
                        f"Field path not found: {part!r}"
                    )

        if isinstance(value, list):
            items = []
            used_bytes = 2
            next_index = offset

            while next_index < len(value) and len(items) < limit:
                item = value[next_index]
                item_bytes = len(_encode(item))
                separator_bytes = 1 if items else 0

                if used_bytes + separator_bytes + item_bytes > max_bytes:
                    if not items:
                        raise ToolResultStoreError(
                            f"Array item at offset {next_index} exceeds the "
                            f"{max_bytes}-byte read budget. Read a smaller "
                            "nested field using its numeric array index."
                        )
                    break

                items.append(item)
                used_bytes += separator_bytes + item_bytes
                next_index += 1

            has_more = next_index < len(value)
            return {
                "artifact_id": artifact_id,
                "path": path,
                "total": len(value),
                "offset": offset,
                "limit": limit,
                "returned": len(items),
                "next_offset": next_index if has_more else None,
                "has_more": has_more,
                "serialized_bytes": used_bytes,
                "items": items,
            }

        if offset != 0:
            raise ToolResultStoreError("offset is only valid for list values.")

        value_bytes = len(_encode(value))
        if value_bytes > max_bytes:
            raise ToolResultStoreError(
                f"Value at path {path!r} is {value_bytes} bytes, exceeding "
                f"the {max_bytes}-byte read budget. Read a smaller nested "
                "field using path."
            )

        return {
            "artifact_id": artifact_id,
            "path": path,
            "serialized_bytes": value_bytes,
            "value": value,
        }

    def manifest(self, task_id: str, artifact_id: str) -> dict[str, Any]:
        """Return metadata without returning the full tool result."""
        path = self._artifact_path(task_id, artifact_id)
        if not path.is_file():
            raise ToolResultStoreError("Artifact does not exist.")
        envelope = self._load_envelope(path)
        if envelope.get("task_id") != task_id:
            raise ToolResultStoreError("Artifact task_id mismatch.")
        return self._manifest(envelope)
