"""Sequential writer for JSONL manifest + rotating WebDataset `.tar` shards."""

import io
import os
import tarfile
import time
from typing import Callable, Dict, Optional, Tuple

from turboctc.prepare.io_progress import make_progress_bar


class TarAndManifestWriter:
    """Sequential writer for JSONL manifest + rotating WebDataset `.tar` shards."""

    def __init__(
        self,
        output_dir: str,
        split_name: str,
        write_tar_shards: bool,
        shard_size_mb: int,
        max_hours: Optional[float],
        log_every: int,
        shard_subdir: Optional[str] = None,
        manifest_name: Optional[str] = None,
        on_shard_closed: Optional[Callable[[str], None]] = None,
    ) -> None:
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir
        self.split_name = split_name
        self.manifest_path = os.path.join(output_dir, manifest_name or f"{split_name}.jsonl")
        self.shard_dir = os.path.join(output_dir, shard_subdir or f"{split_name}_shards")
        self.write_tar_shards = write_tar_shards
        self.max_shard_bytes = shard_size_mb * 1024 * 1024
        self.max_hours = max_hours
        self.max_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
        self.log_every = log_every
        self.on_shard_closed = on_shard_closed
        self.start_time = time.monotonic()
        self.last_logged_seen = 0
        self.last_log_time = self.start_time
        self.last_pbar_update = 0.0
        self.stats: Dict[str, float] = {
            "total_seen": 0,
            "kept": 0,
            "dropped_duration": 0,
            "dropped_empty_text": 0,
            "dropped_ctc_length": 0,
            "kept_hours": 0.0,
        }
        self.scanned_rows = 0
        self.kept_sec = 0.0
        self.shard_idx = 0
        self.shard_bytes = 0
        self.mf = None
        self.tar_fh: Optional[tarfile.TarFile] = None
        self.current_shard_path: Optional[str] = None
        self.current_shard_has_data = False
        self.pbar = None

    def _open_next_shard(self) -> None:
        os.makedirs(self.shard_dir, exist_ok=True)
        self.current_shard_path = os.path.join(self.shard_dir, f"shard-{self.shard_idx:06d}.tar")
        self.tar_fh = tarfile.open(self.current_shard_path, "w")
        self.current_shard_has_data = False

    def _close_current_shard(self, *, notify: bool = True, advance: bool = False) -> None:
        if self.tar_fh is None:
            return
        closed_path = self.current_shard_path
        has_data = self.current_shard_has_data
        self.tar_fh.close()
        self.tar_fh = None
        self.current_shard_path = None
        self.current_shard_has_data = False
        if advance:
            self.shard_idx += 1
            self.shard_bytes = 0
        if notify and has_data and self.on_shard_closed is not None and closed_path is not None:
            self.on_shard_closed(closed_path)

    def __enter__(self) -> "TarAndManifestWriter":
        if self.write_tar_shards:
            os.makedirs(self.shard_dir, exist_ok=True)
        self.mf = open(self.manifest_path, "w", encoding="utf-8")
        total = round(self.max_hours, 3) if self.max_hours is not None else None
        unit = "h" if self.max_hours is not None else "utt"
        self.pbar = make_progress_bar(desc=f"[Gate 1] {self.split_name}", total=total, unit=unit)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None
        if self.mf is not None:
            self.mf.close()
            self.mf = None
        self._close_current_shard(notify=(exc_type is None))
        self.stats["kept_hours"] = round(self.kept_sec / 3600.0, 3)

    def _sync_progress_bar(self, force: bool = False) -> None:
        if self.pbar is None:
            return
        now = time.monotonic()
        if not force and (now - self.last_pbar_update) < 0.25:
            return
        self.last_pbar_update = now

        kept = int(self.stats["kept"])
        seen = int(self.stats["total_seen"])
        dropped = sum(
            int(self.stats[k]) for k in ("dropped_duration", "dropped_empty_text", "dropped_ctc_length")
        )
        if self.max_hours is not None:
            target = round(self.kept_sec / 3600.0, 3)
            self.pbar.n = min(self.pbar.total, target) if self.pbar.total is not None else target
        else:
            self.pbar.n = kept

        postfix = {"kept": f"{kept:,}", "seen": f"{seen:,}", "drop": f"{dropped:,}", "shards": self.shard_idx + 1}
        if self.max_hours is None:
            postfix["hrs"] = f"{self.kept_sec / 3600.0:.2f}"
        if self.scanned_rows > seen:
            postfix["scanned"] = f"{self.scanned_rows:,}"
        self.pbar.set_postfix(postfix, refresh=False)
        self.pbar.refresh() if force else self.pbar.update(0)

    def maybe_log_progress(self, force: bool = False) -> None:
        self._sync_progress_bar(force=force)
        if self.log_every <= 0:
            return
        now = time.monotonic()
        seen = int(self.stats["total_seen"])
        if force and seen == self.last_logged_seen:
            return
        hit_count = (seen - self.last_logged_seen) >= self.log_every
        hit_heartbeat = self.pbar is None and (now - self.last_log_time) >= 15.0
        if not force and not hit_count and not hit_heartbeat:
            return
        self.last_logged_seen = seen
        self.last_log_time = now
        if self.mf is not None:
            self.mf.flush()
        rate = seen / max(1e-6, now - self.start_time)
        hrs = self.kept_sec / 3600.0
        hours_str = (
            f"{hrs:.2f}/{self.max_hours:.2f}h ({min(100.0, 100.0 * hrs / max(self.max_hours, 1e-9)):.1f}%)"
            if self.max_hours is not None
            else f"{hrs:.2f}h"
        )
        scan_part = f" | scanned={self.scanned_rows:,}" if self.scanned_rows > seen else ""
        msg = (
            f"[Gate 1] `{self.split_name}` progress: seen={seen:,} ({rate:.1f}/s){scan_part} | "
            f"kept={int(self.stats['kept']):,} ({hours_str}) | "
            f"dropped(dur={int(self.stats['dropped_duration']):,}, "
            f"text={int(self.stats['dropped_empty_text']):,}, "
            f"ctc={int(self.stats['dropped_ctc_length']):,}) | "
            f"shards={self.shard_idx + 1}"
        )
        self.pbar.write(msg) if self.pbar is not None else print(msg, flush=True)

    def add_scanned(self, count: int) -> None:
        self.scanned_rows += count
        self.maybe_log_progress()

    def add_drop(self, status: str, count: int = 1) -> None:
        self.stats["total_seen"] += count
        self.scanned_rows += count
        self.stats[status] += count
        self.maybe_log_progress()

    def try_add_kept(self, payload: Tuple[str, float, str, Optional[bytes], Optional[str]]) -> bool:
        """Write one kept record. Returns False if `max_hours` budget would be exceeded."""
        key, dur, json_line, audio_bytes, audio_ext = payload
        self.stats["total_seen"] += 1
        self.scanned_rows += 1
        if self.kept_sec + dur > self.max_sec:
            return False

        assert self.mf is not None
        self.mf.write(json_line + "\n")

        if self.write_tar_shards:
            if self.tar_fh is None:
                self._open_next_shard()
            assert self.tar_fh is not None and audio_bytes is not None and audio_ext is not None
            meta_bytes = json_line.encode("utf-8")
            for fname, blob in ((f"{key}.{audio_ext}", audio_bytes), (f"{key}.json", meta_bytes)):
                info = tarfile.TarInfo(name=fname)
                info.size = len(blob)
                self.tar_fh.addfile(info, io.BytesIO(blob))
                self.shard_bytes += len(blob)
            self.current_shard_has_data = True
            if self.shard_bytes >= self.max_shard_bytes:
                self._close_current_shard(notify=True, advance=True)

        self.stats["kept"] += 1
        self.kept_sec += dur
        self.maybe_log_progress()
        return True
