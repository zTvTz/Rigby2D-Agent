"""Append-only JSONL persistence for model-tier audit events."""

import json
import threading
from pathlib import Path

from rigby2d_agent.model_tier_coordinator import ModelTierEvent


class JsonlModelAuditSink:
    """Thread-safe, append-only JSONL audit writer."""

    def __init__(self, path: str | Path):
        if not isinstance(path, (str, Path)):
            raise TypeError("path must be a string or Path.")
        if not str(path).strip():
            raise ValueError("path must not be empty.")

        self.path = Path(path)
        if self.path.exists() and self.path.is_dir():
            raise ValueError("audit path must identify a file.")

        self._lock = threading.Lock()

    def __call__(self, event: ModelTierEvent) -> None:
        if not isinstance(event, ModelTierEvent):
            raise TypeError("event must be a ModelTierEvent.")

        record = json.dumps(
            event.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

        with self._lock:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(record + "\n")
                stream.flush()
