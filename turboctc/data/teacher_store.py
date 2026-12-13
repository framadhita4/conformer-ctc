"""SQLite BLOB store for precomputed LLM teacher tokens and top-K distributions."""

import json
import os
import sqlite3
from typing import Any, Dict, Optional, Sequence, Set, Tuple

import numpy as np
import torch


class TeacherTopKStore:
    """Single-file SQLite BLOB store for precomputed LLM teacher tokens and top-K distributions.

    Uses compact int32/float16 NumPy buffers so thousands of utterances can be read quickly
    with zero small-file overhead and worker-safe lazy read-only connections.
    """

    def __init__(self, db_path: str, read_only: bool = True) -> None:
        self.db_path = db_path
        self.read_only = read_only
        self._conn: Optional[sqlite3.Connection] = None

    def __getstate__(self) -> Dict[str, Any]:
        return {"db_path": self.db_path, "read_only": self.read_only}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.db_path = state["db_path"]
        self.read_only = state["read_only"]
        self._conn = None

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            if self.read_only:
                wal_exists = os.path.exists(f"{self.db_path}-wal")
                uri_flags = "mode=ro" if wal_exists else "mode=ro&immutable=1"
                self._conn = sqlite3.connect(
                    f"file:{self.db_path}?{uri_flags}",
                    uri=True,
                    check_same_thread=False,
                )
            else:
                parent = os.path.dirname(os.path.abspath(self.db_path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS teacher_topk (
                        utt_id TEXT PRIMARY KEY,
                        seq_len INTEGER NOT NULL,
                        top_k INTEGER NOT NULL,
                        tokens BLOB NOT NULL,
                        topk_ids BLOB NOT NULL,
                        topk_probs BLOB NOT NULL
                    )
                    """
                )
                self._conn.commit()
        return self._conn

    def set_metadata(self, meta: Dict[str, Any]) -> None:
        conn = self._get_conn()
        conn.executemany(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            [(str(k), json.dumps(v) if not isinstance(v, str) else v) for k, v in meta.items()],
        )
        conn.commit()

    def get_metadata(self) -> Dict[str, str]:
        conn = self._get_conn()
        try:
            rows = conn.execute("SELECT key, value FROM metadata").fetchall()
            return {str(k): str(v) for k, v in rows}
        except sqlite3.OperationalError:
            return {}

    def existing_ids(self) -> Set[str]:
        conn = self._get_conn()
        return {str(r[0]) for r in conn.execute("SELECT utt_id FROM teacher_topk").fetchall()}

    def count(self) -> int:
        conn = self._get_conn()
        row = conn.execute("SELECT COUNT(*) FROM teacher_topk").fetchone()
        return int(row[0]) if row is not None else 0

    def has(self, utt_id: str) -> bool:
        conn = self._get_conn()
        row = conn.execute("SELECT 1 FROM teacher_topk WHERE utt_id = ?", (utt_id,)).fetchone()
        return row is not None

    def put_batch(self, rows: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]) -> None:
        if not rows:
            return
        conn = self._get_conn()
        encoded = []
        for utt_id, tokens, topk_ids, topk_probs in rows:
            tok_arr = np.ascontiguousarray(tokens, dtype=np.int32)
            ids_arr = np.ascontiguousarray(topk_ids, dtype=np.int32)
            probs_arr = np.ascontiguousarray(topk_probs, dtype=np.float16)
            seq_len, top_k = ids_arr.shape
            encoded.append(
                (
                    str(utt_id),
                    int(seq_len),
                    int(top_k),
                    tok_arr.tobytes(),
                    ids_arr.tobytes(),
                    probs_arr.tobytes(),
                )
            )
        conn.executemany(
            """
            INSERT OR REPLACE INTO teacher_topk
                (utt_id, seq_len, top_k, tokens, topk_ids, topk_probs)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            encoded,
        )
        conn.commit()

    def get(self, utt_id: str) -> Optional[Dict[str, torch.Tensor]]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT seq_len, top_k, tokens, topk_ids, topk_probs FROM teacher_topk WHERE utt_id = ?",
            (utt_id,),
        ).fetchone()
        if row is None:
            return None
        seq_len, top_k, tok_blob, ids_blob, probs_blob = row
        tok_np = np.frombuffer(tok_blob, dtype=np.int32).copy()
        ids_np = np.frombuffer(ids_blob, dtype=np.int32).reshape(seq_len, top_k).copy()
        probs_np = np.frombuffer(probs_blob, dtype=np.float16).reshape(seq_len, top_k).copy()
        return {
            "teacher_tokens": torch.from_numpy(tok_np).long(),
            "teacher_topk_ids": torch.from_numpy(ids_np).long(),
            "teacher_topk_probs": torch.from_numpy(probs_np).float(),
        }

    def close(self) -> None:
        if self._conn is not None:
            if not self.read_only:
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except sqlite3.DatabaseError:
                    pass
            self._conn.close()
            self._conn = None
