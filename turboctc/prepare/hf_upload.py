"""Background Hugging Face Dataset Hub shard uploader with bounded local disk."""

import os
import queue as queue_mod
import threading
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple


class HFShardUploader:
    """Background uploader that pushes closed `.tar` shards to HF Hub with bounded local disk."""

    def __init__(
        self,
        repo_id: str,
        base_dir: str,
        delete_after_upload: bool = True,
        max_pending: int = 2,
        max_retries: int = 4,
        upload_fn: Optional[Callable[[str, str], None]] = None,
        path_prefix: Optional[str] = None,
        batch_commit: bool = False,
    ) -> None:
        self.repo_id = repo_id
        self.base_dir = os.path.abspath(base_dir)
        self.delete_after_upload = delete_after_upload
        self.max_retries = max(1, max_retries)
        self.path_prefix = (path_prefix or "").strip("/")
        self.batch_commit = bool(batch_commit)
        self._upload_fn = upload_fn or self._default_upload_fn
        self._queue: queue_mod.Queue = queue_mod.Queue(maxsize=max(1, max_pending))
        self._pending_batch: List[Tuple[str, bool]] = []
        self._error: Optional[BaseException] = None
        self.uploaded_files: List[str] = []

        if upload_fn is None:
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
            os.environ["HF_XET_DISABLE_PROGRESS_BARS"] = "1"
            try:
                from huggingface_hub.utils import disable_progress_bars

                disable_progress_bars()
            except Exception:
                pass
            from huggingface_hub import HfApi

            self._api = HfApi()
            self._api.create_repo(repo_id=self.repo_id, repo_type="dataset", exist_ok=True)
        else:
            self._api = None

        self._thread: Optional[threading.Thread] = None
        if not self.batch_commit:
            self._thread = threading.Thread(target=self._worker, name="hf-shard-uploader", daemon=True)
            self._thread.start()

    def _default_upload_fn(self, local_path: str, path_in_repo: str) -> None:
        assert self._api is not None
        self._api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=path_in_repo,
            repo_id=self.repo_id,
            repo_type="dataset",
        )

    def _with_retry(self, fn: Callable[[], None]) -> None:
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries):
            try:
                fn()
                return
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(30.0, 2.0 ** (attempt + 1)))
        assert last_exc is not None
        raise last_exc

    def _upload_with_retry(self, local_path: str, path_in_repo: str) -> None:
        self._with_retry(lambda: self._upload_fn(local_path, path_in_repo))

    def _commit_batch_with_retry(self, operations: Sequence[Any], commit_message: str) -> None:
        assert self._api is not None
        self._with_retry(
            lambda: self._api.create_commit(
                repo_id=self.repo_id,
                repo_type="dataset",
                operations=list(operations),
                commit_message=commit_message,
            )
        )

    def _repo_rel_path(self, local_path: str) -> str:
        rel_path = os.path.relpath(os.path.abspath(local_path), self.base_dir).replace(os.sep, "/")
        if rel_path.startswith(".."):
            rel_path = os.path.basename(local_path)
        if self.path_prefix:
            return f"{self.path_prefix}/{rel_path}"
        return rel_path

    def _finalize_uploaded(self, local_path: str, rel_path: str, allow_delete: bool) -> None:
        self.uploaded_files.append(rel_path)
        if allow_delete and self.delete_after_upload and os.path.exists(local_path):
            os.remove(local_path)

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            local_path, allow_delete = item
            try:
                rel_path = self._repo_rel_path(local_path)
                self._upload_with_retry(local_path, rel_path)
                self._finalize_uploaded(local_path, rel_path, allow_delete)
            except BaseException as exc:
                self._error = exc
            finally:
                self._queue.task_done()

    def enqueue(self, local_path: str, allow_delete: bool = True) -> None:
        if self.batch_commit:
            self._pending_batch.append((local_path, allow_delete))
            return
        while True:
            if self._error is not None:
                raise RuntimeError(f"HF shard upload failed: {self._error}") from self._error
            try:
                self._queue.put((local_path, allow_delete), timeout=0.5)
                return
            except queue_mod.Full:
                continue

    def _close_batch(self, extra_files: Sequence[str]) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join()

        items: List[Tuple[str, str, bool]] = [
            (local_path, self._repo_rel_path(local_path), allow_delete)
            for local_path, allow_delete in self._pending_batch
            if local_path and os.path.exists(local_path)
        ]
        items.extend(
            (fpath, self._repo_rel_path(fpath), False)
            for fpath in extra_files
            if fpath and os.path.exists(fpath)
        )
        self._pending_batch.clear()

        if items:
            if self._api is not None:
                from huggingface_hub import CommitOperationAdd

                operations = [
                    CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=local_path)
                    for local_path, rel_path, _ in items
                ]
                print(
                    f"[HF Upload] Creating single commit for {len(operations)} file(s) -> {self.repo_id}...",
                    flush=True,
                )
                self._commit_batch_with_retry(
                    operations, commit_message=f"Upload {len(operations)} file(s)"
                )
                for local_path, rel_path, allow_delete in items:
                    self._finalize_uploaded(local_path, rel_path, allow_delete)
            else:
                for local_path, rel_path, allow_delete in items:
                    self._upload_with_retry(local_path, rel_path)
                    self._finalize_uploaded(local_path, rel_path, allow_delete)

    def close(self, extra_files: Sequence[str] = ()) -> None:
        if self.batch_commit:
            self._close_batch(extra_files)
        else:
            while self._error is None:
                try:
                    self._queue.put(None, timeout=0.5)
                    break
                except queue_mod.Full:
                    continue
            if self._thread is not None:
                self._thread.join()
            if self._error is not None:
                raise RuntimeError(f"HF shard upload failed: {self._error}") from self._error
            for fpath in extra_files:
                if fpath and os.path.exists(fpath):
                    rel_path = self._repo_rel_path(fpath)
                    self._upload_with_retry(fpath, rel_path)
                    self.uploaded_files.append(rel_path)

        if self.uploaded_files:
            print(
                f"[HF Upload] Uploaded {len(self.uploaded_files)} file(s) -> {self.repo_id}",
                flush=True,
            )
