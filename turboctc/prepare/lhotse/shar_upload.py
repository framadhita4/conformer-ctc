"""Rotating Lhotse Shar shard upload tracker and HFShardUploader factory."""

import os
import tempfile
from typing import Any, Dict, List, Optional

from turboctc.prepare.io import HFShardUploader
from turboctc.prepare.lhotse.shar_utils import _write_shar_index_file


class _SharUploadTracker:
    """Track rotating Lhotse Shar shard pairs, enqueue closed shards for upload, and emit `shar_index.json`."""

    def __init__(
        self,
        writer: Any,
        output_dir: str,
        audio_format: str,
        uploader: Optional[HFShardUploader] = None,
        keep_cuts_local: bool = False,
        shard_offset: int = 0,
    ) -> None:
        self.writer = writer
        self.output_dir = output_dir
        self.audio_format = audio_format
        self.uploader = uploader
        self.keep_cuts_local = keep_cuts_local
        self.shard_offset = int(shard_offset)
        self.cut_names: List[str] = []
        self.rec_names: List[str] = []
        self._enqueued = 0

    def _enqueue_pair(self, cut_path: str, rec_path: str) -> None:
        self.cut_names.append(os.path.basename(cut_path))
        self.rec_names.append(os.path.basename(rec_path))
        if self.uploader is not None:
            self.uploader.enqueue(rec_path, allow_delete=True)
            self.uploader.enqueue(cut_path, allow_delete=(not self.keep_cuts_local))

    def _flush(self, *, include_last: bool) -> None:
        cuts_writer = self.writer.writers.get("cuts")
        rec_writer = self.writer.writers.get("recording")
        if cuts_writer is None or rec_writer is None:
            return
        cuts_paths, rec_paths = cuts_writer.output_paths, rec_writer.output_paths
        limit = min(len(cuts_paths), len(rec_paths)) - (0 if include_last else 1)
        while self._enqueued < limit:
            cut_p, rec_p = cuts_paths[self._enqueued], rec_paths[self._enqueued]
            if not include_last or (os.path.exists(cut_p) and os.path.exists(rec_p)):
                self._enqueue_pair(cut_p, rec_p)
            self._enqueued += 1

    def enqueue_closed(self) -> None:
        self._flush(include_last=False)

    def finalize(self, kept_cuts: int, kept_sec: float) -> Dict[str, Any]:
        self._flush(include_last=True)
        uploaded_count = 0
        if self.uploader is not None:
            with tempfile.TemporaryDirectory() as meta_tmp:
                index_path = _write_shar_index_file(
                    output_dir=meta_tmp,
                    audio_format=self.audio_format,
                    kept_cuts=kept_cuts,
                    kept_sec=kept_sec,
                    cut_names=self.cut_names,
                    rec_names=self.rec_names,
                    shard_offset=self.shard_offset,
                )
                self.uploader.close(extra_files=[index_path])
            uploaded_count = len(self.uploader.uploaded_files)
        return {"num_shards": len(self.cut_names), "uploaded_files": uploaded_count}


def _maybe_create_uploader(
    hf_repo: Optional[str],
    output_dir: str,
    hf_path_prefix: Optional[str] = None,
    delete_after_upload: bool = True,
    max_pending_uploads: int = 2,
    batch_commit: bool = False,
) -> Optional[HFShardUploader]:
    if not hf_repo:
        return None
    return HFShardUploader(
        repo_id=hf_repo,
        base_dir=output_dir,
        delete_after_upload=delete_after_upload,
        max_pending=max_pending_uploads,
        path_prefix=hf_path_prefix,
        batch_commit=batch_commit,
    )
