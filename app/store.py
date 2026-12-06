"""Atomic JSON checkpoint storage with an in-process reentrant lock.

The studio serialises every read-modify-write sequence under its own lock and
then persists through :meth:`JsonCheckpointStore.save`, which writes a temp
file and atomically ``os.replace``\\ s it into place.  The Compose deployment
runs a single Gunicorn worker (with threads), so the in-process lock is the
concurrency boundary; the file is the durable checkpoint.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any


class JsonCheckpointStore:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, Any] | None:
        with self._lock:
            if not self.path.exists():
                return None
            with self.path.open("r", encoding="utf-8") as handle:
                return json.load(handle)

    def save(self, state: dict[str, Any]) -> None:
        with self._lock:
            tmp_path = self.path.with_name(self.path.name + ".tmp")
            with tmp_path.open("w", encoding="utf-8") as handle:
                json.dump(state, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path)
