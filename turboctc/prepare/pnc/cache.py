"""SQLite resume cache for restored punctuation & truecasing transcripts."""

import os
import sqlite3
from typing import Dict, Sequence, Tuple


class PncCacheStore:
    """Single-file SQLite resume cache mapping `utt_id` -> restored P&C transcript."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(db_path, timeout=60.0, check_same_thread=False)
        for pragma in (
            "PRAGMA journal_mode=WAL;",
            "PRAGMA synchronous=NORMAL;",
            "PRAGMA temp_store=MEMORY;",
            "PRAGMA cache_size=-64000;",
            "PRAGMA busy_timeout=60000;",
        ):
            self._conn.execute(pragma)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS pnc_cache (utt_id TEXT PRIMARY KEY, text TEXT NOT NULL)"
        )
        self._conn.commit()

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM pnc_cache").fetchone()
        return int(row[0]) if row is not None else 0

    def get_many(self, utt_ids: Sequence[str]) -> Dict[str, str]:
        if not utt_ids:
            return {}
        found: Dict[str, str] = {}
        for start in range(0, len(utt_ids), 900):
            batch = list(utt_ids[start : start + 900])
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT utt_id, text FROM pnc_cache WHERE utt_id IN ({placeholders})", batch
            ).fetchall()
            for uid, txt in rows:
                found[str(uid)] = str(txt)
        return found

    def put_batch(self, rows: Sequence[Tuple[str, str]]) -> None:
        if not rows:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO pnc_cache (utt_id, text) VALUES (?, ?)",
            [(str(uid), str(txt)) for uid, txt in rows],
        )
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
