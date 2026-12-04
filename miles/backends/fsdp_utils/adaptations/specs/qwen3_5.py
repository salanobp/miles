"""Qwen3.5/3.6 and Qwen3-Next (GatedDeltaNet hybrids): per-document resets under packing come from HF's
own padding-free kwargs, which the vision tower must not see; Qwen3.5-MoE adds the routing-replay hook."""

import functools

import torch

from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
from miles.backends.fsdp_utils.adaptations.packing import (
    GDN_CHAIN_KWARG,
    GDN_FORK_KWARG,
    hf_packing_kwargs,
    keep_packing_kwargs_out_of_vision,
    state_passing_packing_kwargs,
)
from miles.backends.fsdp_utils.adaptations.routing_replay import RoutingReplayAdapter
from miles.backends.fsdp_utils.models.replay_routers import install_qwen3_router_replay


class Qwen35Adapter(ArchAdapter):
    model_types = frozenset({"qwen3_5", "qwen3_5_text", "qwen3_next"})

    def packing_kwargs(
        self, *, cu_seqlens, cu_seqlens_host, max_seqlen, num_documents, segment_length=None, gdn_forks=None
    ):
        # GatedDeltaNet reads seq_idx (causal conv) and cu_seq_lens_q (FLA chunk rule) from **kwargs.
        if segment_length is not None:
            return state_passing_packing_kwargs(
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
                num_documents=num_documents,
                segment_length=segment_length,
                gdn_forks=gdn_forks,
            )
        return hf_packing_kwargs(cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)

    def patch_model(self, model, args):
        keep_packing_kwargs_out_of_vision(model)
        if args is None or args.backend.state_passing_segment_length is None:
            return
        for layer in model.modules():
            if type(layer).__name__.endswith("DecoderLayer"):
                layer.register_forward_pre_hook(_route_gdn_chains, with_kwargs=True)
        if args.backend.state_passing_fork_shared_prefix:
            _fork_gdn_chains(model)


def _route_gdn_chains(layer, args, kwargs):
    """The GatedDeltaNet delta rule takes its scan boundaries from ``cu_seq_lens_q``, which attention reads too: a
    linear-attention layer gets the chains there, and the forked chains' stems, and no layer passes the chain kwarg
    on."""
    chains = kwargs.pop(GDN_CHAIN_KWARG, None)
    stems = kwargs.pop(GDN_FORK_KWARG, None)
    if layer.block_type == "linear_attention":
        if chains is not None:
            kwargs["cu_seq_lens_q"] = chains
        if stems is not None:
            kwargs[GDN_FORK_KWARG] = stems
    return args, kwargs


def _fork_gdn_chains(model) -> None:
    """Has the delta rule, which Qwen3.5's GatedDeltaNet calls by its module-level name, start each chain under
    ``GDN_FORK_KWARG`` from the state the scan of the chain before it has at the stem's end: a call over the stem
    alone yields it, and the gradient of the chain's start state flows back through it into the stem. Idempotent;
    HF's kernel wrapper would drop the kwarg silently, so the chain would start from zeros."""
    from transformers.models.qwen3_5 import modeling_qwen3_5

    if model.config.model_type not in ("qwen3_5", "qwen3_5_text"):
        raise ValueError(
            f"--state-passing-fork-shared-prefix forks Qwen3.5's delta rule, not {model.config.model_type}'s"
        )
    rule = modeling_qwen3_5.torch_chunk_gated_delta_rule
    if getattr(rule, "_forks_gdn_chains", False):  # config-access-exempt: the wrapper's own idempotence marker
        return

    @functools.wraps(rule)
    def forked(query, key, value, **kwargs):
        stems = kwargs.pop(GDN_FORK_KWARG, None)
        if stems:
            states = {}
            for chain, start, end in stems:
                stem = {
                    **kwargs,
                    "g": kwargs["g"][:, start:end],
                    "beta": kwargs["beta"][:, start:end],
                    "output_final_state": True,
                    "cu_seqlens": None,
                }
                states[chain] = rule(query[:, start:end], key[:, start:end], value[:, start:end], **stem)[1][0]
            zero = query.new_zeros(query.size(2), query.size(3), value.size(3), dtype=torch.float32)
            chains = range(kwargs["cu_seqlens"].numel() - 1)
            kwargs["initial_state"] = torch.stack([states.get(chain, zero) for chain in chains])
        return rule(query, key, value, **kwargs)

    forked._forks_gdn_chains = True
    modeling_qwen3_5.torch_chunk_gated_delta_rule = forked


class Qwen35MoeAdapter(Qwen35Adapter):
    model_types = frozenset({"qwen3_5_moe", "qwen3_5_moe_text"})
    routing_replay = RoutingReplayAdapter(
        name="qwen3_5_moe", module_cls_name="Qwen3_5MoeTopKRouter", install=install_qwen3_router_replay
    )
