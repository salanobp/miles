"""Qwen3.5/3.6 and Qwen3-Next (GatedDeltaNet hybrids): per-document resets under packing come from HF's
own padding-free kwargs, which the vision tower must not see; Qwen3.5-MoE adds the routing-replay hook."""

from miles.backends.fsdp_utils.adaptations.arch_adapter import ArchAdapter
from miles.backends.fsdp_utils.adaptations.packing import (
    GDN_CHAIN_KWARG,
    hf_packing_kwargs,
    keep_packing_kwargs_out_of_vision,
    state_passing_packing_kwargs,
)
from miles.backends.fsdp_utils.adaptations.routing_replay import RoutingReplayAdapter
from miles.backends.fsdp_utils.models.replay_routers import install_qwen3_router_replay


class Qwen35Adapter(ArchAdapter):
    model_types = frozenset({"qwen3_5", "qwen3_5_text", "qwen3_next"})

    def packing_kwargs(self, *, cu_seqlens, cu_seqlens_host, max_seqlen, num_documents, segment_length=None):
        # GatedDeltaNet reads seq_idx (causal conv) and cu_seq_lens_q (FLA chunk rule) from **kwargs.
        if segment_length is not None:
            return state_passing_packing_kwargs(
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
                num_documents=num_documents,
                segment_length=segment_length,
            )
        return hf_packing_kwargs(cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen)

    def patch_model(self, model, args):
        keep_packing_kwargs_out_of_vision(model)
        if args is None or args.backend.state_passing_segment_length is None:
            return
        for layer in model.modules():
            if type(layer).__name__.endswith("DecoderLayer"):
                layer.register_forward_pre_hook(_route_gdn_chains, with_kwargs=True)


def _route_gdn_chains(layer, args, kwargs):
    """The GatedDeltaNet delta rule takes its scan boundaries from ``cu_seq_lens_q``, which attention reads too: a
    linear-attention layer gets the chains there, and no layer passes the chain kwarg on."""
    chains = kwargs.pop(GDN_CHAIN_KWARG, None)
    if chains is not None and layer.block_type == "linear_attention":
        kwargs["cu_seq_lens_q"] = chains
    return args, kwargs


class Qwen35MoeAdapter(Qwen35Adapter):
    model_types = frozenset({"qwen3_5_moe", "qwen3_5_moe_text"})
    routing_replay = RoutingReplayAdapter(
        name="qwen3_5_moe", module_cls_name="Qwen3_5MoeTopKRouter", install=install_qwen3_router_replay
    )
