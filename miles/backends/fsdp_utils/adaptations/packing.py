"""Packed-document boundaries for the FSDP backend.

The FSDP backend packs several documents into one ``[1, T]`` forward row; stateful layers (Mamba2,
GatedDeltaNet) and attention must reset per document. ``get_batch`` records the boundaries
(``cu_seqlens``, ``max_seqlen``) and ``hf_attention_packing_kwargs`` / ``hf_packing_kwargs`` hand them
to HF modeling. NemotronH's patch only sees ``position_ids`` inside the model forward, so
``packed_seq_context`` re-derives them there.
"""

import functools
import itertools
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class PackedSeqContext:
    cu_seqlens: torch.Tensor  # int32 [num_docs + 1]
    seq_idx: torch.Tensor  # int32 [1, T]
    max_seqlen: int


def packed_seq_context(position_ids: torch.Tensor | None) -> PackedSeqContext | None:
    """Derive per-document boundaries from packed ``position_ids``, or ``None`` when not packing."""
    # FSDP requires context_parallel_size == 1, so this sees the full packed row, not a zigzag CP shard.
    if position_ids is None or position_ids.dim() != 2 or position_ids.shape[0] != 1:
        return None
    pos = position_ids.reshape(-1)
    starts = (pos == 0).nonzero(as_tuple=True)[0]
    if starts.numel() <= 1:
        return None  # single document -> packing is a no-op
    total = torch.tensor([pos.numel()], device=pos.device, dtype=starts.dtype)
    cu_seqlens = torch.cat([starts, total]).to(torch.int32)
    seq_idx = (torch.cumsum((pos == 0).to(torch.int32), dim=0) - 1).to(torch.int32).unsqueeze(0).contiguous()
    max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
    return PackedSeqContext(cu_seqlens=cu_seqlens, seq_idx=seq_idx, max_seqlen=max_seqlen)


HF_PACKING_KWARG_NAMES = frozenset({"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "seq_idx"})

# under state passing, the chain boundaries the GatedDeltaNet scan runs between (the other kwargs then hold segments)
GDN_CHAIN_KWARG = "gdn_cu_seq_lens"
# with --state-passing-fork-shared-prefix, the forked chains as (chain, stem start, stem end): the chain starts from
# the GatedDeltaNet state the scan of the chain before it has at the stem's end
GDN_FORK_KWARG = "gdn_fork_stems"


def hf_attention_packing_kwargs(
    *, cu_seqlens: torch.Tensor, cu_seqlens_host: tuple[int, ...], num_documents: int
) -> dict[str, object]:
    """The boundaries HF derives from ``position_ids``: the documents, then each pad token on its own.

    ``max_length`` is an int, since FlashAttention-4 rejects HF's tensor, and it covers every segment, since
    the kernel leaves rows past it unwritten. Keeping the pad tail as one segment would raise it, and the
    kernel's launch plan with it, away from what HF (and true-on-policy's bitwise match) uses.
    """
    pad = cu_seqlens_host[-1] - cu_seqlens_host[num_documents]
    # on the device from host lengths, so building it never syncs
    pad_ends = cu_seqlens[num_documents] + torch.arange(1, pad + 1, dtype=cu_seqlens.dtype, device=cu_seqlens.device)
    boundaries = torch.cat([cu_seqlens[: num_documents + 1], pad_ends])
    max_length = max(end - start for start, end in itertools.pairwise(cu_seqlens_host[: num_documents + 1]))
    return {
        "cu_seq_lens_q": boundaries,
        "cu_seq_lens_k": boundaries,
        "max_length_q": max_length,
        "max_length_k": max_length,
    }


def hf_packing_kwargs(
    *, cu_seqlens: torch.Tensor, cu_seqlens_host: tuple[int, ...], max_seqlen: int
) -> dict[str, object]:
    """The micro-batch's ``get_batch`` boundaries, as the kwargs HF's ``DataCollatorWithFlattening`` emits.

    HF models forward these through ``**kwargs`` to every layer: flash attention reads ``cu_seq_lens_*`` /
    ``max_length_*``, and linear-attention layers read ``seq_idx`` and ``cu_seq_lens_q``.
    """
    # the host-side length keeps repeat_interleave from syncing the device to size its output
    seq_idx = torch.repeat_interleave(
        torch.arange(cu_seqlens.numel() - 1, dtype=torch.int32, device=cu_seqlens.device),
        cu_seqlens.diff(),
        output_size=cu_seqlens_host[-1],
    )
    return {
        "cu_seq_lens_q": cu_seqlens,
        "cu_seq_lens_k": cu_seqlens,
        "max_length_q": max_seqlen,
        "max_length_k": max_seqlen,
        "seq_idx": seq_idx.unsqueeze(0),
    }


def state_passing_packing_kwargs(
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: tuple[int, ...],
    num_documents: int,
    segment_length: int,
    gdn_forks: list[int] | None = None,
) -> dict[str, object]:
    """``hf_packing_kwargs`` for state passing: each document is one chain cut every ``segment_length`` tokens.

    As in SGLang's state passing, attention, the causal conv and the positions restart at every segment, so
    ``cu_seq_lens_*``, ``max_length_*``, ``seq_idx`` and ``position_ids`` hold segments. Only the GatedDeltaNet scan
    runs between the chain boundaries under ``GDN_CHAIN_KWARG``, which carries its state, and its gradient, through
    a chain. The pad tail stays one segment and one chain of its own, so it is nobody's context.

    ``gdn_forks`` (--state-passing-fork-shared-prefix) holds how many tokens each document left out: whole segments it
    shares with the document before it, which is whole. As the hidden states of whole segments depend on their tokens
    only, the document starts from the state the scan has after them in the document before it, at the end of its stem.
    """
    documents = itertools.pairwise(cu_seqlens_host[: num_documents + 1])
    segments = sorted({*cu_seqlens_host, *(s for start, end in documents for s in range(start, end, segment_length))})
    bounds = torch.tensor(segments, dtype=cu_seqlens.dtype).to(cu_seqlens.device, non_blocking=True)
    kwargs = hf_packing_kwargs(
        cu_seqlens=bounds,
        cu_seqlens_host=tuple(segments),
        max_seqlen=max(end - start for start, end in itertools.pairwise(segments)),
    )
    segment_starts = bounds[:-1].repeat_interleave(bounds.diff(), output_size=segments[-1])
    kwargs["position_ids"] = (torch.arange(segments[-1], device=bounds.device) - segment_starts).unsqueeze(0)
    kwargs[GDN_CHAIN_KWARG] = cu_seqlens
    if gdn_forks is not None:
        kwargs[GDN_FORK_KWARG] = tuple(
            (chain, cu_seqlens_host[chain - 1], cu_seqlens_host[chain - 1] + int(fork))
            for chain, fork in enumerate(gdn_forks)
            if fork
        )
    return kwargs


def keep_packing_kwargs_out_of_vision(model: nn.Module) -> None:
    """Drop the language model's packing kwargs at the vision tower's forward; idempotent, and a no-op
    without a tower. HF hands the tower its ``**kwargs`` too, so ``seq_idx`` would otherwise reach it."""
    visual = getattr(
        getattr(model, "model", None), "visual", None
    )  # config-access-exempt: HF text-only and vision wrappers expose different model and visual modules
    if visual is None or getattr(
        visual.forward, "_drops_lm_packing_kwargs", False
    ):  # config-access-exempt: the wrapping function attaches this idempotence marker dynamically
        return
    vision_forward = visual.forward

    @functools.wraps(vision_forward)
    def forward(*args, **kwargs):
        return vision_forward(*args, **{k: v for k, v in kwargs.items() if k not in HF_PACKING_KWARG_NAMES})

    forward._drops_lm_packing_kwargs = True
    visual.forward = forward
