"""SQLite result cache.

Key = sha256(catalog hash, task hash, model, sample seed, prompt version, strategy, temperature).

The catalog hash covers *every* tool's name, description and schema, because adding or editing any
tool can change which tool the model picks for any task — that is exactly the interference being
measured. So the sound default is: any catalog change invalidates every entry for that catalog,
while re-running an unchanged catalog (or the baseline side of a PR) is free.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .models import canonical_json, sha256


def cache_key(**parts: Any) -> str:
    return sha256(canonical_json(parts))


class Cache:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path is None:
            self._db = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY, model TEXT, value TEXT, "
                         "created TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
        self._db.commit()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM results WHERE key = ?", (key,)).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(row[0])

    def put(self, key: str, model: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO results (key, model, value) VALUES (?, ?, ?)",
                             (key, model, json.dumps(value)))
            self._db.commit()

    def stats(self) -> dict[str, int]:
        with self._lock:
            n = self._db.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        return {"entries": n, "hits": self.hits, "misses": self.misses}

    def clear(self, model: str | None = None) -> int:
        with self._lock:
            cur = self._db.execute("DELETE FROM results" + (" WHERE model = ?" if model else ""),
                                   (model,) if model else ())
            self._db.commit()
            return cur.rowcount
