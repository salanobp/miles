"""FSDP2 parity of full logits and the blockwise output head on forked bf16 chains.

Run with torchrun on two CUDA ranks so the tied output weight is actually sharded.
"""

import os

import pytest
import torch
import torch.distributed as dist
from tests.fast.backends.fsdp_utils.test_sparse_reverse_kl_step import _actor
from tests.fast.fixtures.args_fixtures import make_trainer_args
from torch.distributed.device_mesh import init_device_mesh
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from miles.backends.fsdp_utils.actor import apply_fsdp2
from miles.backends.training_utils.data.rollout import DataIterator, get_batch
from miles.backends.training_utils.loss.hub.response_layout import response_layout
from miles.backends.training_utils.loss.objective import loss_function
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state


@pytest.mark.skipif("LOCAL_RANK" not in os.environ, reason="launch with torchrun on two GPUs")
def test_forked_policy_loss_matches_full_logits():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        size = dist.get_world_size()
        assert size == 2, "launch the test with torchrun on two GPUs"
        trivial = GroupInfo(rank=0, size=1, group=dist.new_group([rank], use_local_synchronization=True))
        dp = GroupInfo(rank=rank, size=size, group=dist.group.WORLD)
        set_parallel_state(
            ParallelState(
                intra_dp=dp, intra_dp_cp=dp, cp=trivial, tp=trivial, pp=trivial, ep=trivial, etp=trivial, indep_dp=trivial
            )
        )
        assert_forked_policy_loss_matches_full_logits(rank, size)
    finally:
        dist.destroy_process_group()


def assert_forked_policy_loss_matches_full_logits(rank, size, device="cuda"):
    gpu = torch.device(device).type == "cuda"
    args = make_trainer_args(
        train_backend="fsdp",
        loss_type="policy_loss",
        qkv_format="thd",
        state_passing_segment_length=64,
        state_passing_fork_shared_prefix=True,
        log_probs_chunk_size=32,
        global_batch_size=2,
        calculate_per_token_loss=False,
        skip_actor_forward_only=True,
        use_tis=True,
        eps_clip_high=0.2,
        entropy_coef=0.01,
        use_pytorch_profiler=False,
        record_memory_history=False,
    )
    torch.manual_seed(42)
    config = Qwen3_5TextConfig(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"] if gpu else ["full_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        tie_word_embeddings=True,
    )
    dtype = torch.bfloat16 if gpu else torch.float32
    attention = "flash_attention_4" if gpu else "sdpa"
    model = Qwen3_5ForCausalLM._from_config(config, attn_implementation=attention, dtype=dtype)
    model.float().to(device)
    model.gradient_checkpointing_enable()
    model.train()
    actor = _actor(model, args)
    actor.precision_policy.param_dtype = dtype
    apply_fsdp2(model, init_device_mesh(torch.device(device).type, (size,)), args=args, param_dtype=dtype)
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight

    # The second chain has its first segment removed. Each rank scores different tokens, and only the
    # first rank has targets, so both a multi-tile and an empty-selection backward enter FSDP.
    generator = torch.Generator(device=device).manual_seed(rank)
    masks = [torch.arange(length, device=device).remainder(3).ne(0).int() for length in (68, 61)]
    if rank:
        masks = [torch.zeros_like(mask) for mask in masks]
    total_targets = sum(mask.sum() for mask in masks).to(torch.float32)
    data = {
        "tokens": [torch.randint(1, config.vocab_size, (n,), device=device, generator=generator) for n in (170, 99)],
        "loss_masks": masks,
        "total_lengths": [170, 99],
        "response_lengths": [len(mask) for mask in masks],
        "gdn_forks": [0, 64],
        "advantages": [torch.full_like(mask, 0.5, dtype=torch.float32) for mask in masks],
        "rollout_log_probs": [torch.full_like(mask, -7.5, dtype=torch.float32) for mask in masks],
        "rollout_mask_sums": [total_targets, total_targets],
    }
    batch = get_batch(
        DataIterator(data, micro_batch_size=2),
        list(data),
        pad_multiplier=8,
        qkv_format="thd",
        get_position_ids=True,
    )
    active = torch.cat(masks).bool()

    results = {}
    for backend in (("torch", "fused_lm_head") if gpu else ("torch",)):
        args.log_probs_backend = backend
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            scores = actor._forward(batch)
            no_grad = response_layout(args, batch, scores).forward_log_probs(
                scores, with_entropy=True, use_sampling_mask=False
            )
        scores = actor._forward(batch)
        loss, _, log = loss_function(args, batch, 1, scores, apply_megatron_loss_scaling=False)
        loss.backward()
        gradients = {name: param.grad.full_tensor().float() for name, param in model.named_parameters()}
        results[backend] = (
            loss.detach(),
            torch.cat(no_grad["log_probs"])[active],
            torch.cat(no_grad["entropy"])[active],
            dict(zip(log["keys"], log["values"][1:].tolist(), strict=True)),
            gradients,
        )

    if not gpu:
        loss, _, _, _, gradients = results["torch"]
        assert torch.isfinite(loss) and any(gradient.abs().max().item() > 0 for gradient in gradients.values())
        return

    loss, log_probs, entropy, metrics, grads = results["fused_lm_head"]
    ref_loss, ref_log_probs, ref_entropy, ref_metrics, ref_grads = results["torch"]
    torch.testing.assert_close(loss, ref_loss, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(log_probs, ref_log_probs, atol=2e-3, rtol=0)
    torch.testing.assert_close(entropy, ref_entropy, atol=2e-3, rtol=0)
    for key in ("train_rollout_logprob_abs_diff", "train_rollout_kl", "tis", "tis_clipfrac"):
        torch.testing.assert_close(metrics[key], ref_metrics[key], atol=2e-3, rtol=2e-3)
    squared_error = sum((grads[name] - ref).square().sum() for name, ref in ref_grads.items())
    squared_norm = sum(ref.square().sum() for ref in ref_grads.values())
    relative_error = (squared_error / squared_norm).sqrt().item()
    embedding_name = next(name for name in ref_grads if "embed_tokens" in name)
    embedding_error = (
        (grads[embedding_name] - ref_grads[embedding_name]).norm() / ref_grads[embedding_name].norm()
    ).item()
    print(
        f"rank={rank} loss_delta={(loss - ref_loss).abs().item():.6g} grad_rel_l2={relative_error:.6g} "
        f"tied_embedding_grad_rel_l2={embedding_error:.6g}"
    )
    assert relative_error < 0.025
    assert embedding_error < 0.025
