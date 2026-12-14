"""Precompute offline LLM teacher top-K distributions & output head for Stage 2 distillation."""

import argparse
import json
import os
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from turboctc.data.streaming import open_tar_stream, resolve_shard_urls
from turboctc.data.teacher_store import TeacherTopKStore
from turboctc.prepare.lhotse import iter_lhotse_texts
from turboctc.preprocessing.text import normalize_text_for_mode


def iter_utterance_texts_from_manifest(
    manifest_path: str,
    normalize: bool = False,
    max_samples: Optional[int] = None,
    text_mode: str = "lowercase",
) -> Iterator[Tuple[str, str]]:
    """Yield `(utt_id, text)` pairs from a JSONL manifest without touching audio files."""
    count = 0
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if max_samples is not None and count >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = str(obj.get("text") or "").strip()
            if not text:
                continue
            if normalize:
                text = normalize_text_for_mode(text, text_mode=text_mode)
            if not text:
                continue
            audio_path = str(obj.get("audio_path") or "")
            utt_id = str(
                obj.get("id")
                or (os.path.splitext(os.path.basename(audio_path))[0] if audio_path else f"row_{line_idx}")
            )
            yield utt_id, text
            count += 1


def iter_utterance_texts_from_shards(
    shard_urls: str,
    normalize: bool = False,
    max_samples: Optional[int] = None,
    text_mode: str = "lowercase",
) -> Iterator[Tuple[str, str]]:
    """Yield `(utt_id, text)` pairs from WebDataset `.tar` shards without decoding audio."""
    shards = resolve_shard_urls(shard_urls)
    if not shards:
        raise FileNotFoundError(f"No tar shards matched: {shard_urls}")

    count = 0
    for shard_uri in shards:
        with open_tar_stream(shard_uri) as tf:
            for member in tf:
                if max_samples is not None and count >= max_samples:
                    return
                if not member.isfile():
                    continue
                stem, ext = os.path.splitext(member.name)
                ext = ext.lower()
                if ext not in (".json", ".txt"):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw = fobj.read().decode("utf-8")
                if ext == ".json":
                    meta = json.loads(raw)
                    text = str(meta.get("text") or "").strip()
                    utt_id = str(meta.get("id") or os.path.basename(stem))
                else:
                    text = raw.strip()
                    utt_id = os.path.basename(stem)
                if not text:
                    continue
                if normalize:
                    text = normalize_text_for_mode(text, text_mode=text_mode)
                if not text:
                    continue
                yield utt_id, text
                count += 1


def iter_utterance_texts_from_lhotse(
    cuts_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    normalize: bool = False,
    max_samples: Optional[int] = None,
    text_mode: str = "lowercase",
) -> Iterator[Tuple[str, str]]:
    """Yield `(utt_id, text)` pairs from Lhotse CutSet manifests or Shar metadata without decoding audio."""
    return iter_lhotse_texts(
        cuts_path=cuts_path,
        shar_dir=shar_dir,
        normalize=normalize,
        max_samples=max_samples,
        text_mode=text_mode,
    )


def _resolve_torch_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "fp32":
        return torch.float32
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "bf16":
        return torch.bfloat16
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def _resolve_special_token_ids(tokenizer: Any, model: Any) -> Tuple[int, int, int]:
    config = getattr(model, "config", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None and config is not None:
        eos_id = getattr(config, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0]
    eos_id = int(eos_id if eos_id is not None else 0)

    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None and config is not None:
        bos_id = getattr(config, "bos_token_id", None)
    if isinstance(bos_id, (list, tuple)):
        bos_id = bos_id[0]
    bos_id = int(bos_id if bos_id is not None else eos_id)

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None and config is not None:
        pad_id = getattr(config, "pad_token_id", None)
    pad_id = int(pad_id if pad_id is not None else eos_id)
    return bos_id, pad_id, eos_id


def save_teacher_head(
    model: Any,
    tokenizer: Any,
    model_name: str,
    head_output_path: str,
) -> Dict[str, Any]:
    """Extract and save the teacher's output projection (`lm_head`) for Stage 2."""
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if out_emb is None:
        out_emb = getattr(model, "lm_head", None)
    if out_emb is None:
        raise AttributeError("Teacher model does not expose `get_output_embeddings()` or `lm_head`.")

    weight = out_emb.weight.detach().cpu().to(torch.float16).contiguous()
    bias = getattr(out_emb, "bias", None)
    bias_tensor = bias.detach().cpu().to(torch.float16).contiguous() if bias is not None else None

    bos_id, pad_id, eos_id = _resolve_special_token_ids(tokenizer, model)
    vocab_size, hidden_size = int(weight.shape[0]), int(weight.shape[1])

    payload: Dict[str, Any] = {
        "weight": weight,
        "bias": bias_tensor,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "bos_token_id": bos_id,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
        "model_name": model_name,
    }
    parent = os.path.dirname(os.path.abspath(head_output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{head_output_path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, head_output_path)
    return payload


def _format_seconds(sec: float) -> str:
    """Format elapsed/ETA seconds into a compact human-readable string."""
    total = max(0, int(round(sec)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


@torch.inference_mode()
def extract_topk_from_causal_lm(
    model: Any,
    tokenizer: Any,
    items: Sequence[Tuple[str, str]],
    store: TeacherTopKStore,
    top_k: int = 10,
    batch_size: int = 16,
    max_length: int = 256,
    device: Optional[torch.device] = None,
    skip_existing: bool = True,
    commit_every_batches: int = 10,
    log_every_batches: int = 20,
) -> int:
    """Run batched teacher forward passes and store per-token top-K probs in `store`."""
    model.eval()
    target_device = device or next(model.parameters()).device
    bos_id, pad_id, _ = _resolve_special_token_ids(tokenizer, model)

    existing = store.existing_ids() if skip_existing else set()
    pending = [(uid, txt) for uid, txt in items if uid not in existing]
    print(
        f"[Teacher Extract] Total={len(items)} existing={len(existing)} "
        f"pending={len(pending)} batch_size={batch_size} top_k={top_k} "
        f"max_length={max_length} bos_id={bos_id} pad_id={pad_id}",
        flush=True,
    )
    if not pending:
        print("[Teacher Extract] All utterances already present in DB; nothing to extract.", flush=True)
        return 0

    total_written = 0
    total_tokens = 0
    skipped_empty = 0
    pending_rows: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    num_batches = (len(pending) + batch_size - 1) // batch_size
    t0 = time.monotonic()

    for b_idx in range(num_batches):
        chunk = pending[b_idx * batch_size : (b_idx + 1) * batch_size]
        encoded_batch: List[Tuple[str, List[int]]] = []
        for uid, txt in chunk:
            tok_ids = tokenizer.encode(txt, add_special_tokens=False)
            if max_length > 1:
                tok_ids = tok_ids[: max_length - 1]
            if tok_ids:
                encoded_batch.append((uid, tok_ids))
            else:
                skipped_empty += 1
        if not encoded_batch:
            continue

        seq_lens = [len(toks) for _, toks in encoded_batch]
        max_in_len = max(seq_lens) + 1
        input_ids = torch.full((len(encoded_batch), max_in_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(encoded_batch), max_in_len), dtype=torch.long)

        for i, (_, toks) in enumerate(encoded_batch):
            seq = [bos_id] + toks
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, : len(seq)] = 1

        input_ids = input_ids.to(target_device)
        attention_mask = attention_mask.to(target_device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

        pred_logits = logits[:, :-1, :].float()
        probs = F.softmax(pred_logits, dim=-1)
        k_eff = min(top_k, probs.shape[-1])
        topk_probs, topk_ids = torch.topk(probs, k=k_eff, dim=-1)

        topk_ids_cpu = topk_ids.cpu().numpy().astype(np.int32)
        topk_probs_cpu = topk_probs.cpu().numpy().astype(np.float16)

        for i, (uid, toks) in enumerate(encoded_batch):
            s_len = len(toks)
            total_tokens += s_len
            pending_rows.append(
                (
                    uid,
                    np.asarray(toks, dtype=np.int32),
                    topk_ids_cpu[i, :s_len],
                    topk_probs_cpu[i, :s_len],
                )
            )
            total_written += 1

        if (b_idx + 1) % commit_every_batches == 0 or (b_idx + 1) == num_batches:
            store.put_batch(pending_rows)
            pending_rows.clear()

        if (b_idx + 1) == 1 or (b_idx + 1) % log_every_batches == 0 or (b_idx + 1) == num_batches:
            elapsed = max(1e-3, time.monotonic() - t0)
            utt_rate = total_written / elapsed
            tok_rate = total_tokens / elapsed
            done_items = min(len(pending), (b_idx + 1) * batch_size)
            pct = 100.0 * done_items / max(1, len(pending))
            remaining_items = max(0, len(pending) - done_items)
            eta_sec = remaining_items / max(1e-6, done_items / elapsed)
            vram_str = ""
            if target_device.type == "cuda" and torch.cuda.is_available():
                alloc_gb = torch.cuda.memory_allocated(target_device) / (1024**3)
                peak_gb = torch.cuda.max_memory_allocated(target_device) / (1024**3)
                vram_str = f" vram={alloc_gb:.2f}G(peak={peak_gb:.2f}G)"
            print(
                f"[Teacher Extract] batch={b_idx + 1}/{num_batches} ({pct:.1f}%) "
                f"written={total_written}/{len(pending)} skipped_empty={skipped_empty} "
                f"speed={utt_rate:.1f} utt/s ({tok_rate:.0f} tok/s) "
                f"elapsed={_format_seconds(elapsed)} eta={_format_seconds(eta_sec)}{vram_str}",
                flush=True,
            )

    if pending_rows:
        store.put_batch(pending_rows)
    return total_written


def load_teacher_model_and_tokenizer(
    model_name: str,
    dtype: str = "auto",
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
):
    """Load HuggingFace causal LM teacher + tokenizer safely for T4/A100/CPU."""
    import importlib.util
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
    try:
        import huggingface_hub as hf_hub

        enable_fn = getattr(getattr(hf_hub, "utils", None), "enable_progress_bars", None)
        if callable(enable_fn):
            enable_fn()
    except Exception:
        pass

    has_hf_transfer = importlib.util.find_spec("hf_transfer") is not None
    if has_hf_transfer:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        print("[Teacher Extract] hf_transfer=enabled (fast parallel HF download).", flush=True)
    else:
        print(
            "[Teacher Extract] hf_transfer=not installed (install `hf_transfer` for 100+ MB/s HF downloads).",
            flush=True,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = _resolve_torch_dtype(dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model_kwargs: Dict[str, Any] = {"torch_dtype": torch_dtype}

    if load_in_4bit or load_in_8bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
            bnb_4bit_compute_dtype=torch_dtype,
        )
        model_kwargs["device_map"] = "auto"
    elif device.type == "cuda":
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    if "device_map" not in model_kwargs:
        model = model.to(device)
    return model, tokenizer, device


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute Granite LLM teacher top-K logits for Stage 2 distillation."
    )
    parser.add_argument("--manifest", type=str, default=None, help="JSONL manifest path")
    parser.add_argument("--shard_urls", type=str, default=None, help="WebDataset tar shard glob/URL")
    parser.add_argument("--lhotse_cuts", type=str, default=None, help="Lhotse CutSet manifest path")
    parser.add_argument("--lhotse_shar_dir", type=str, default=None, help="Lhotse Shar directory")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--output_db", type=str, required=True, help="Output SQLite path")
    parser.add_argument("--head_output", type=str, default=None)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--normalize_indonesian", action="store_true")
    parser.add_argument("--text_mode", choices=["lowercase", "pnc"], default="lowercase")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output_db by skipping already-stored utterance IDs (default unless --no_skip_existing)")
    parser.add_argument("--no_skip_existing", action="store_true")
    parser.add_argument("--commit_every_batches", type=int, default=10, help="SQLite commit interval in batches (set 1 to commit every batch)")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.manifest and not args.shard_urls and not args.lhotse_cuts and not args.lhotse_shar_dir:
        raise ValueError("Provide --manifest, --shard_urls, --lhotse_cuts, or --lhotse_shar_dir.")

    t_data = time.monotonic()
    src_desc = (
        f"lhotse_shar={args.lhotse_shar_dir}"
        if args.lhotse_shar_dir
        else (
            f"lhotse_cuts={args.lhotse_cuts}"
            if args.lhotse_cuts
            else (f"manifest={args.manifest}" if args.manifest else f"shards={args.shard_urls}")
        )
    )
    print(
        f"[Teacher Extract] Loading transcripts from {src_desc} "
        f"(text_mode={args.text_mode}, normalize={args.normalize_indonesian}, max_samples={args.max_samples})...",
        flush=True,
    )
    if args.lhotse_cuts or args.lhotse_shar_dir:
        items = list(
            iter_utterance_texts_from_lhotse(
                cuts_path=args.lhotse_cuts,
                shar_dir=args.lhotse_shar_dir,
                normalize=args.normalize_indonesian,
                max_samples=args.max_samples,
                text_mode=args.text_mode,
            )
        )
    elif args.manifest:
        items = list(
            iter_utterance_texts_from_manifest(
                args.manifest,
                normalize=args.normalize_indonesian,
                max_samples=args.max_samples,
                text_mode=args.text_mode,
            )
        )
    else:
        items = list(
            iter_utterance_texts_from_shards(
                args.shard_urls,
                normalize=args.normalize_indonesian,
                max_samples=args.max_samples,
                text_mode=args.text_mode,
            )
        )

    print(
        f"[Teacher Extract] Loaded {len(items)} utterance transcripts in {_format_seconds(time.monotonic() - t_data)}.",
        flush=True,
    )
    head_path = args.head_output or os.path.join(
        os.path.dirname(os.path.abspath(args.output_db)),
        "teacher_head.pt",
    )
    skip_existing = bool(args.resume or (not args.no_skip_existing))
    if skip_existing and os.path.exists(args.output_db):
        check_store = TeacherTopKStore(args.output_db, read_only=False)
        try:
            existing_ids = check_store.existing_ids()
        finally:
            check_store.close()
        pending_count = sum(1 for uid, _ in items if uid not in existing_ids)
        print(
            f"[Teacher Extract] Resume check: {len(existing_ids)} existing in DB, "
            f"{pending_count}/{len(items)} pending.",
            flush=True,
        )
        if pending_count == 0 and os.path.exists(head_path):
            print("[Teacher Extract] All utterances already extracted; skipping model load.", flush=True)
            return

    t_model = time.monotonic()
    print(
        f"[Teacher Extract] Loading teacher model={args.model_name} "
        f"(dtype={args.dtype}, 4bit={args.load_in_4bit}, 8bit={args.load_in_8bit})...",
        flush=True,
    )
    model, tokenizer, device = load_teacher_model_and_tokenizer(
        model_name=args.model_name,
        dtype=args.dtype,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
    )
    print(
        f"[Teacher Extract] Teacher loaded on device={device} in {_format_seconds(time.monotonic() - t_model)}.",
        flush=True,
    )

    head_meta = save_teacher_head(model, tokenizer, args.model_name, head_path)
    print(
        f"[Teacher Extract] Saved frozen head ({head_meta['vocab_size']}x{head_meta['hidden_size']}, "
        f"bos={head_meta['bos_token_id']}, pad={head_meta['pad_token_id']}, eos={head_meta['eos_token_id']}) "
        f"to {head_path}",
        flush=True,
    )

    store = TeacherTopKStore(args.output_db, read_only=False)
    try:
        store.set_metadata(
            {
                "model_name": args.model_name,
                "vocab_size": head_meta["vocab_size"],
                "hidden_size": head_meta["hidden_size"],
                "bos_token_id": head_meta["bos_token_id"],
                "pad_token_id": head_meta["pad_token_id"],
                "top_k": args.top_k,
                "text_mode": args.text_mode,
                "normalize_indonesian": bool(args.normalize_indonesian),
            }
        )
        written = extract_topk_from_causal_lm(
            model=model,
            tokenizer=tokenizer,
            items=items,
            store=store,
            top_k=args.top_k,
            batch_size=args.batch_size,
            max_length=args.max_length,
            device=device,
            skip_existing=skip_existing,
            commit_every_batches=max(1, int(args.commit_every_batches)),
        )
        print(f"[Teacher Extract] Done. Newly stored {written} utterances in {args.output_db}", flush=True)
    finally:
        store.close()


if __name__ == "__main__":
    main()
