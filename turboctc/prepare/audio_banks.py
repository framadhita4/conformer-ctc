"""Archive download and audio bank directory scanning helpers (e.g., MUSAN)."""

import os
import tarfile
import urllib.request
import zipfile
from typing import List, Optional, Sequence, Tuple

from turboctc.preprocessing.audio import AUDIO_EXTENSIONS

MUSAN_OPENSLR_URL = "https://www.openslr.org/resources/17/musan.tar.gz"


def _safe_extract_tar(tar_path: str, dest_dir: str) -> None:
    dest_abs = os.path.abspath(dest_dir)
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            target = os.path.abspath(os.path.join(dest_abs, member.name))
            if os.path.commonpath([dest_abs, target]) != dest_abs:
                raise ValueError(f"Unsafe path in tar archive: {member.name}")
        tf.extractall(dest_abs)


def _safe_extract_zip(zip_path: str, dest_dir: str) -> None:
    dest_abs = os.path.abspath(dest_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = os.path.abspath(os.path.join(dest_abs, member.filename))
            if os.path.commonpath([dest_abs, target]) != dest_abs:
                raise ValueError(f"Unsafe path in zip archive: {member.filename}")
        zf.extractall(dest_abs)


def download_and_extract_archive(
    url: str,
    dest_dir: str,
    archive_name: Optional[str] = None,
    keep_archive: bool = False,
) -> str:
    """Download a `.tar.gz` or `.zip` dataset archive and safely extract it into `dest_dir`."""
    os.makedirs(dest_dir, exist_ok=True)
    fname = archive_name or os.path.basename(url.split("?", 1)[0])
    archive_path = os.path.join(dest_dir, fname)
    if not os.path.exists(archive_path):
        print(f"[Audio Bank] Downloading {url} -> {archive_path} ...", flush=True)
        urllib.request.urlretrieve(url, archive_path)

    print(f"[Audio Bank] Extracting {archive_path} -> {dest_dir} ...", flush=True)
    lower = archive_path.lower()
    if lower.endswith(".zip"):
        _safe_extract_zip(archive_path, dest_dir)
    elif lower.endswith((".tar.gz", ".tgz", ".tar")):
        _safe_extract_tar(archive_path, dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")

    if not keep_archive and os.path.exists(archive_path):
        os.remove(archive_path)
    return dest_dir


def scan_audio_directory(directory: str, source_tag: str) -> List[Tuple[str, str]]:
    """Recursively collect sorted `(audio_path, source_tag)` pairs from `directory`."""
    if not os.path.exists(directory):
        raise FileNotFoundError(f"Audio directory not found: {directory}")
    found: List[Tuple[str, str]] = []
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            if fname.lower().endswith(AUDIO_EXTENSIONS):
                found.append((os.path.join(root, fname), source_tag))
    found.sort(key=lambda item: item[0])
    return found


def scan_musan_directory(
    musan_dir: str,
    subsets: Sequence[str] = ("noise",),
) -> List[Tuple[str, str]]:
    """Scan a MUSAN root directory (or subset directory) for noise/music/speech clips."""
    if not os.path.exists(musan_dir):
        raise FileNotFoundError(f"MUSAN directory not found: {musan_dir}")

    candidate_root = musan_dir
    nested = os.path.join(musan_dir, "musan")
    if os.path.isdir(nested) and any(os.path.isdir(os.path.join(nested, s)) for s in subsets):
        candidate_root = nested

    results: List[Tuple[str, str]] = []
    matched_subset = False
    for subset in subsets:
        sub_dir = os.path.join(candidate_root, subset)
        if os.path.isdir(sub_dir):
            matched_subset = True
            results.extend(scan_audio_directory(sub_dir, f"musan_{subset}"))

    if not matched_subset:
        results.extend(scan_audio_directory(candidate_root, "musan"))
    return results
