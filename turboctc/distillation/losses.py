"""Top-K KL distillation loss for Stage 2 LLM knowledge distillation."""

import torch


def compute_topk_distillation_loss(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_probs: torch.Tensor,
    teacher_lengths: torch.Tensor,
) -> torch.Tensor:
    """KL divergence between teacher top-K softmax distribution and student distribution (Section 3.2)."""
    logits_f32 = student_logits.float()
    log_norm = torch.logsumexp(logits_f32, dim=-1, keepdim=True)
    student_topk_logits = torch.gather(logits_f32, dim=-1, index=teacher_topk_ids)
    student_topk_log_probs = student_topk_logits - log_norm

    teacher_probs = teacher_topk_probs.float().clamp(min=1e-12)
    teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True)
    teacher_log_probs = torch.log(teacher_probs)

    per_token_kl = (teacher_probs * (teacher_log_probs - student_topk_log_probs)).sum(dim=-1)

    seq_len = student_logits.shape[1]
    valid_mask = (
        torch.arange(seq_len, device=student_logits.device).unsqueeze(0)
        < teacher_lengths.unsqueeze(1)
    )
    masked_kl = torch.where(valid_mask, per_token_kl, torch.zeros_like(per_token_kl))
    return masked_kl.sum() / valid_mask.float().sum().clamp(min=1.0)
