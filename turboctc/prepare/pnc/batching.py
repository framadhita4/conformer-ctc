"""Token-budget batching and DataLoader collation for batched P&C inference."""

from typing import List, Sequence, Tuple

import torch
from torch.utils.data import Dataset


def build_token_budget_batches(
    lengths: Sequence[int],
    max_tokens_per_batch: int = 32768,
    max_batch_size: int = 512,
) -> List[List[int]]:
    """Group sequence indices sorted descending by length within a token budget per batch."""
    sorted_idx = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    batches: List[List[int]] = []
    current: List[int] = []
    batch_max = 0

    for idx in sorted_idx:
        seq_len = max(1, int(lengths[idx]))
        fits = current and (len(current) + 1) * batch_max <= max_tokens_per_batch and len(current) < max_batch_size
        if fits:
            current.append(idx)
        else:
            if current:
                batches.append(current)
            current = [idx]
            batch_max = seq_len

    if current:
        batches.append(current)
    return batches


class WindowDataset(Dataset):
    """Lightweight indexable dataset of tokenized window IDs for DataLoader prefetching."""

    def __init__(self, window_ids: Sequence[Sequence[int]]) -> None:
        self.window_ids = window_ids

    def __len__(self) -> int:
        return len(self.window_ids)

    def __getitem__(self, idx: int) -> Tuple[int, Sequence[int]]:
        return idx, self.window_ids[idx]


class WindowBatchCollator:
    """Pad a batch of token ID windows with CLS/SEP and optional Tensor Core alignment."""

    def __init__(self, cls_id: int, sep_id: int, pad_id: int, pad_to_multiple_of: int = 8) -> None:
        self.cls_id = int(cls_id)
        self.sep_id = int(sep_id)
        self.pad_id = int(pad_id)
        self.pad_to_multiple_of = max(1, int(pad_to_multiple_of))

    def __call__(
        self, batch: Sequence[Tuple[int, Sequence[int]]]
    ) -> Tuple[List[int], List[int], torch.Tensor, torch.Tensor]:
        indices = [idx for idx, _ in batch]
        lengths = [len(ids) for _, ids in batch]
        max_len = max(lengths) + 2
        mult = self.pad_to_multiple_of
        padded_len = ((max_len + mult - 1) // mult) * mult

        input_ids = torch.full((len(batch), padded_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), padded_len), dtype=torch.long)
        for row_idx, ((_, ids), seq_len) in enumerate(zip(batch, lengths)):
            input_ids[row_idx, 0] = self.cls_id
            if seq_len > 0:
                input_ids[row_idx, 1 : 1 + seq_len] = torch.as_tensor(ids, dtype=torch.long)
            input_ids[row_idx, 1 + seq_len] = self.sep_id
            attention_mask[row_idx, : 2 + seq_len] = 1
        return indices, lengths, input_ids, attention_mask
