"""TSV transcript parsing and read-only SQLite lookup index for large corpora."""

from contextlib import contextmanager
import os
import sqlite3
import tempfile
from typing import Dict, Iterator, List, Optional, Tuple

from turboctc.prepare.io_progress import make_progress_bar

SQLITE_TSV_THRESHOLD_BYTES = 10 * 1024 * 1024


def parse_tsv_map_file(local_path: str) -> Dict[str, str]:
    """Load `<segment_id>\\t<text>` lines into an in-memory dictionary."""
    mapping: Dict[str, str] = {}
    with open(local_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) < 2:
                continue
            seg_id = parts[0].strip()
            text = parts[1].strip()
            if seg_id:
                mapping[seg_id] = text
    return mapping


def build_sqlite_tsv_index(tsv_local_path: str, db_path: str) -> int:
    """Index a large `<segment_id>\\t<text>` TSV into a compact read-only SQLite file."""
    conn = sqlite3.connect(db_path)
    count = 0
    file_size = os.path.getsize(tsv_local_path) if os.path.exists(tsv_local_path) else None
    pbar = make_progress_bar("[Prepare] Indexing TSV", total=file_size, unit="B", unit_scale=True)
    bytes_since_update = 0
    try:
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("CREATE TABLE tsv (id TEXT PRIMARY KEY, text TEXT)")
        batch: List[Tuple[str, str]] = []
        with open(tsv_local_path, "r", encoding="utf-8") as f:
            for line in f:
                bytes_since_update += len(line.encode("utf-8"))
                line = line.rstrip("\r\n")
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) < 2:
                    continue
                seg_id = parts[0].strip()
                text = parts[1].strip()
                if seg_id:
                    batch.append((seg_id, text))
                    count += 1
                    if len(batch) >= 50_000:
                        conn.executemany("INSERT OR REPLACE INTO tsv (id, text) VALUES (?, ?)", batch)
                        batch.clear()
                        if pbar is not None:
                            pbar.update(bytes_since_update)
                            pbar.set_postfix(rows=f"{count:,}", refresh=False)
                            bytes_since_update = 0
            if batch:
                conn.executemany("INSERT OR REPLACE INTO tsv (id, text) VALUES (?, ?)", batch)
            if pbar is not None and bytes_since_update > 0:
                pbar.update(bytes_since_update)
                pbar.set_postfix(rows=f"{count:,}", refresh=False)
        conn.commit()
    finally:
        if pbar is not None:
            pbar.close()
        conn.close()
    return count


class TsvLookup:
    """Low-memory TSV transcript lookup supporting either an in-memory dict or shared SQLite index."""

    def __init__(
        self,
        tsv_map: Optional[Dict[str, str]] = None,
        sqlite_path: Optional[str] = None,
    ) -> None:
        self.tsv_map = tsv_map
        self.sqlite_path = sqlite_path
        self._conn: Optional[sqlite3.Connection] = None

    def _get_conn(self) -> Optional[sqlite3.Connection]:
        if self.sqlite_path is None:
            return None
        if self._conn is None:
            self._conn = sqlite3.connect(
                f"file:{self.sqlite_path}?mode=ro&immutable=1",
                uri=True,
                check_same_thread=False,
            )
        return self._conn

    @property
    def is_available(self) -> bool:
        return (self.tsv_map is not None and len(self.tsv_map) > 0) or self.sqlite_path is not None

    def lookup(self, seg_id: str, audio_path: Optional[str] = None) -> str:
        candidates: List[str] = [seg_id]
        base_seg = os.path.basename(seg_id)
        if base_seg and base_seg not in candidates:
            candidates.append(base_seg)
        if audio_path:
            inner_path = str(audio_path).split("::", 1)[0]
            alt_full = os.path.splitext(inner_path)[0]
            alt_base = os.path.splitext(os.path.basename(inner_path))[0]
            for cand in (alt_full, alt_base):
                if cand and cand not in candidates:
                    candidates.append(cand)

        if self.tsv_map is not None:
            for cand in candidates:
                text = self.tsv_map.get(cand, "")
                if text:
                    return text
            return ""

        conn = self._get_conn()
        if conn is None:
            return ""
        for cand in candidates:
            row = conn.execute("SELECT text FROM tsv WHERE id = ?", (cand,)).fetchone()
            if row is not None and row[0]:
                return row[0]
        return ""

    def sample_keys(self, limit: int = 3) -> List[str]:
        if self.tsv_map is not None:
            return list(self.tsv_map.keys())[:limit]
        conn = self._get_conn()
        if conn is None:
            return []
        return [r[0] for r in conn.execute("SELECT id FROM tsv LIMIT ?", (limit,)).fetchall()]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


@contextmanager
def open_gs2_tsv_lookup(
    tsv_filename: Optional[str],
    *,
    temp_parent_dir: str,
    num_workers: int = 1,
    log_prefix: str = "[Prepare]",
) -> Iterator[Tuple[Optional[Dict[str, str]], Optional[str]]]:
    """Download GS2 transcript TSV and expose either `(tsv_map, None)` or `(None, sqlite_path)`."""
    if tsv_filename is None:
        yield None, None
        return

    tmp_dir: Optional[tempfile.TemporaryDirectory] = None
    tsv_map: Optional[Dict[str, str]] = None
    tsv_sqlite_path: Optional[str] = None
    try:
        try:
            from huggingface_hub import hf_hub_download

            print(f"{log_prefix} Loading HF transcript table `{tsv_filename}`...", flush=True)
            local_tsv = hf_hub_download(
                repo_id="speechcolab/gigaspeech2",
                filename=tsv_filename,
                repo_type="dataset",
            )
            if os.path.getsize(local_tsv) >= SQLITE_TSV_THRESHOLD_BYTES:
                os.makedirs(temp_parent_dir, exist_ok=True)
                tmp_dir = tempfile.TemporaryDirectory(prefix="gs2_tsv_", dir=temp_parent_dir)
                tsv_sqlite_path = os.path.join(tmp_dir.name, "tsv_index.sqlite")
                n_entries = build_sqlite_tsv_index(local_tsv, tsv_sqlite_path)
                print(
                    f"{log_prefix} Indexed {n_entries:,} transcripts into shared SQLite cache "
                    f"for {num_workers} workers.",
                    flush=True,
                )
            else:
                tsv_map = parse_tsv_map_file(local_tsv)
                print(
                    f"{log_prefix} Loaded {len(tsv_map):,} transcripts from `{tsv_filename}`.",
                    flush=True,
                )
        except Exception as exc:
            print(f"{log_prefix} Warning: failed to load `{tsv_filename}` ({exc}).", flush=True)
        yield tsv_map, tsv_sqlite_path
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()
