"""Reverse KL(student || teacher) against compact teacher rows: the teacher's Top-512, the special tokens and the rest.

A teacher row is SGLang's prefill logprobs at T = 1: the Top-512 IDs and logprobs, the logprobs of the special IDs
and the logprob of the remaining mass. Each row's classes are the Top-512 IDs, the special IDs not already among
them, and one tail class for the rest of the vocabulary; the loss sums ``p_s(c) * (log p_s(c) - log p_t(c))`` over
them. The student's tail is a logsumexp over the complement, never ``1 - sum``, so a tiny tail stays finite.
"""

import torch
from torch.utils.checkpoint import checkpoint

# the teacher's highest-logprob IDs per row
TOP_K = 512
# Qwen3.5's special tokens, scored by the teacher next to its Top-512
SPECIAL_IDS = range(248044, 248077)
# target rows whose student logits exist at once: a block's projection and loss are recomputed in the backward
TARGET_BLOCK_ROWS = 256


def top512_special_tail_reverse_kl(
    logits: torch.Tensor,
    top_ids: torch.Tensor,
    top_logprobs: torch.Tensor,
    special_logprobs: torch.Tensor,
    tail_logprob: torch.Tensor,
) -> torch.Tensor:
    """Per-row reverse KL ``[R]`` of the student ``logits`` ``[R, V]`` against the teacher rows, differentiable in
    ``logits``: ``top_ids``/``top_logprobs`` ``[R, 512]``, ``special_logprobs`` ``[R, len(SPECIAL_IDS)]``,
    ``tail_logprob`` ``[R]``. The caller passes a bounded block of rows, since the temporaries are ``[R, V]``."""
    x = logits.float()
    top_ids = top_ids.long()
    special = torch.arange(SPECIAL_IDS.start, SPECIAL_IDS.stop, device=x.device).expand(x.size(0), -1)
    class_ids = torch.cat([top_ids, special], dim=-1)
    in_class = torch.zeros_like(x, dtype=torch.bool).scatter_(-1, class_ids, True)
    log_tail = torch.logsumexp(x.masked_fill(in_class, -torch.inf), dim=-1, keepdim=True)
    log_s = torch.cat([x.gather(-1, class_ids), log_tail], dim=-1) - torch.logsumexp(x, dim=-1, keepdim=True)
    log_t = torch.cat([top_logprobs, special_logprobs, tail_logprob.unsqueeze(-1)], dim=-1)
    # a special among the Top-512 counts once
    duplicate = torch.zeros_like(log_s, dtype=torch.bool)
    duplicate[:, top_ids.size(1) : -1] = (top_ids.unsqueeze(-1) == special.unsqueeze(1)).any(dim=1)
    return (torch.exp(log_s) * (log_s - log_t)).masked_fill(duplicate, 0).sum(dim=-1)


def blockwise_top512_special_tail_reverse_kl(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    top_ids: torch.Tensor,
    top_logprobs: torch.Tensor,
    extra_logprobs: torch.Tensor,
) -> torch.Tensor:
    """``top512_special_tail_reverse_kl`` of the logits ``hidden @ weight.T`` (``hidden`` ``[R, H]``, the output
    layer's ``weight`` ``[V, H]``), ``[R]``, without building them: each block of ``TARGET_BLOCK_ROWS`` rows projects
    and scores under activation checkpointing, so forward and backward hold one block's logits at a time.
    ``extra_logprobs`` ``[R, len(SPECIAL_IDS) + 1]`` holds the special logprobs, then the tail logprob. With no rows,
    one empty block keeps ``hidden`` and ``weight`` in the graph, so a rank without targets still runs the backward."""

    def block(hidden, weight, top_ids, top_logprobs, extra_logprobs):
        return top512_special_tail_reverse_kl(
            hidden @ weight.T, top_ids, top_logprobs, extra_logprobs[:, :-1], extra_logprobs[:, -1]
        )

    blocks = zip(*(x.split(TARGET_BLOCK_ROWS) for x in (hidden, top_ids, top_logprobs, extra_logprobs)), strict=True)
    return torch.cat([checkpoint(block, h, weight, *teacher, use_reentrant=False) for h, *teacher in blocks])
