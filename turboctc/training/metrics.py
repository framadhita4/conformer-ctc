"""ASR evaluation metrics: CER, WER (Sub/Del/Ins), CTC greedy collapse, and blank ratio."""

from typing import Dict, List, Optional, Sequence, Tuple

import torch


def _edit_ops(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int, int]:
    """Compute (substitutions, deletions, insertions) via Wagner-Fischer DP."""
    n = len(ref)
    m = len(hyp)
    prev: List[Tuple[int, int, int, int]] = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        curr: List[Tuple[int, int, int, int]] = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * m
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            if r_tok == hyp[j - 1]:
                curr[j] = prev[j - 1]
            else:
                sub_c = prev[j - 1]
                del_c = prev[j]
                ins_c = curr[j - 1]
                cand_sub = (sub_c[0] + 1, sub_c[1] + 1, sub_c[2], sub_c[3])
                cand_del = (del_c[0] + 1, del_c[1], del_c[2] + 1, del_c[3])
                cand_ins = (ins_c[0] + 1, ins_c[1], ins_c[2], ins_c[3] + 1)
                curr[j] = min(cand_sub, cand_del, cand_ins, key=lambda x: x[0])
        prev = curr
    _, sub, deletion, insertion = prev[m]
    return sub, deletion, insertion


def compute_cer_wer_breakdown(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> Dict[str, float]:
    """Compute CER and WER with Substitutions / Deletions / Insertions breakdown."""
    total_chars = 0
    char_errs = 0
    total_words = 0
    word_sub = 0
    word_del = 0
    word_ins = 0

    for ref, hyp in zip(references, hypotheses):
        ref_chars = list(ref.strip())
        hyp_chars = list(hyp.strip())
        c_sub, c_del, c_ins = _edit_ops(ref_chars, hyp_chars)
        total_chars += len(ref_chars)
        char_errs += c_sub + c_del + c_ins

        ref_words = ref.strip().split()
        hyp_words = hyp.strip().split()
        w_sub, w_del, w_ins = _edit_ops(ref_words, hyp_words)
        total_words += len(ref_words)
        word_sub += w_sub
        word_del += w_del
        word_ins += w_ins

    denom_c = max(1, total_chars)
    denom_w = max(1, total_words)
    return {
        "cer": char_errs / denom_c,
        "wer": (word_sub + word_del + word_ins) / denom_w,
        "wer_sub": word_sub / denom_w,
        "wer_del": word_del / denom_w,
        "wer_ins": word_ins / denom_w,
        "ref_words": float(total_words),
        "ref_chars": float(total_chars),
    }


def ctc_greedy_collapse(pred_ids: Sequence[int], blank_id: int = 0) -> List[int]:
    """Collapse consecutive duplicates and strip CTC blank tokens."""
    collapsed: List[int] = []
    prev: Optional[int] = None
    for tok in pred_ids:
        t = int(tok)
        if t != prev and t != blank_id:
            collapsed.append(t)
        prev = t
    return collapsed


def compute_blank_ratio(logits: torch.Tensor, output_lengths: torch.Tensor, blank_id: int = 0) -> float:
    """Fraction of valid encoder output frames whose argmax prediction is `<blank>`."""
    preds = logits.argmax(dim=-1)
    valid_mask = torch.arange(preds.shape[1], device=preds.device).unsqueeze(0) < output_lengths.unsqueeze(1)
    total_frames = int(valid_mask.sum().item())
    if total_frames == 0:
        return 1.0
    blank_frames = int(((preds == blank_id) & valid_mask).sum().item())
    return blank_frames / float(total_frames)
