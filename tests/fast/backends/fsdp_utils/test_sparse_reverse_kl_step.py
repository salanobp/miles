"""``--loss-type sparse_reverse_kl`` on CPU along its production path.

A sample's teacher rows travel through the rollout conversion, the DP split, a pickle round trip standing in for
ray.put/get and the trainer's batch to the FSDP actor's forward, which returns each target row's reverse KL from a
blockwise projection of only the hidden rows that predict a target. The step averages over every target of every rank
and micro-batch; an attempt split into more chains than its rollout's DP slots trains in one update of four CPU
processes, its rollout filled with rows without targets. The teacher scorer decodes the wire format of a local stand-in
for the patched SGLang, logs one KPI line per answered request and one per 4xx, which fails its attempt.
"""

import asyncio
import base64
import inspect
import json
import logging
import pickle
import time
from argparse import Namespace
from collections import Counter
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import numpy as np
import orjson
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing
from aiohttp import web
from tests.fast.backends.training_utils.loss.test_sparse_reverse_kl import _reference_kl, _teacher_rows
from tests.fast.examples.on_policy_distillation.test_native_attempt import (
    OUTPUTS,
    STOP,
    SYSTEM,
    TOOL_1,
    TOOL_2,
    _finish,
    _record,
    _timed_out_attempt,
)
from tests.fast.fixtures.args_fixtures import make_trainer_args
from tests.fast.ray.rollout.conftest import make_args, make_sample
from tests.fast.train_parallel_config_utils import make_train_parallel_config
from torch.distributed.device_mesh import init_device_mesh
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from examples.on_policy_distillation import native_attempt
from miles import platforms
from miles.backends.fsdp_utils.actor import FSDPTrainRayActor, apply_fsdp2
from miles.backends.fsdp_utils.adaptations.precision import PrecisionPolicy
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
from miles.backends.training_utils import parallel as parallel_module
from miles.backends.training_utils.data import rollout as data_module
from miles.backends.training_utils.loss.hub import sparse_reverse_kl
from miles.backends.training_utils.metrics import log_utils
from miles.backends.training_utils.metrics.train_token_reporter import train_token_rows
from miles.backends.training_utils.parallel import GroupInfo, ParallelState
from miles.backends.training_utils.torch_native import actor as torch_native_actor
from miles.ray.rollout.rollout_data_conversion import postprocess_rollout_data
from miles.ray.rollout.train_data_conversion import (
    convert_samples_to_train_data,
    process_rollout_data_shard,
    split_train_data_by_dp,
)
from miles.rollout import opd_sparse_teacher
from miles.rollout.base_types import GenerateFnInput
from miles.utils.profile_utils import TrainProfiler
from miles.utils.types import Sample, SampleLineage

VOCAB = 248320  # Qwen3.5's, so the real special IDs exist
SEGMENT = 4
# prompt length and response loss mask per sample: two calls around a masked tool output, with targets at the segment
# starts 8 and 12; one call; a sample removed from training; a single target. Two DP ranks hold samples 0, 2 and 1, 3:
# unequal target counts
SPECS = [(5, [1, 1, 1, 1, 0, 0, 1, 1, 1]), (3, [1, 1, 1, 1]), (4, [1, 1, 0]), (2, [1])]
REMOVED = 2


def _samples() -> tuple[list[Sample], list[torch.Tensor]]:
    """The samples with their teacher rows, and each one's full float64 teacher logits per target."""
    g = torch.Generator().manual_seed(0)
    samples, teachers = [], []
    for index, (prompt, mask) in enumerate(SPECS):
        tokens = torch.randint(1, VOCAB, (prompt + len(mask),), generator=g)
        targets = [prompt + j for j, one in enumerate(mask) if one]
        teacher = 2 * torch.randn(len(targets), VOCAB, generator=g, dtype=torch.float64)
        teacher[torch.arange(len(targets)), tokens[targets]] += 30  # each row's first Top-512 ID is its target
        top_ids, top_logprobs, specials, tail = _teacher_rows(teacher)
        sample = make_sample(
            index=index, tokens=tokens.tolist(), response_length=len(mask), loss_mask=list(mask), reward=0.0
        )
        sample.remove_sample = index == REMOVED
        sample.teacher_top_ids, sample.teacher_top_log_probs = top_ids.numpy(), top_logprobs.numpy()
        sample.teacher_extra_log_probs = torch.cat([specials, tail[:, None]], dim=1).numpy()
        samples.append(sample)
        teachers.append(teacher)
    return samples, teachers


def _trainer_args(micro_batch_size: int, global_batch_size: int = len(SPECS), **values):
    return make_trainer_args(
        train_backend="fsdp",
        loss_type="sparse_reverse_kl",
        calculate_per_token_loss=True,
        state_passing_segment_length=SEGMENT,
        micro_batch_size=micro_batch_size,
        global_batch_size=global_batch_size,
        qkv_format="thd",
        data_pad_size_multiplier=8,
        use_pytorch_profiler=False,
        record_memory_history=False,
        **values,
    )


def _on_rank(monkeypatch, rank: int, dp_size: int, group: dist.ProcessGroup | None = None) -> None:
    """This process as DP rank ``rank`` of ``dp_size`` on the CPU; ``group`` joins it to the other ranks' processes."""
    trivial = GroupInfo(rank=0, size=1, group=None)
    dp = GroupInfo(rank=rank, size=dp_size, group=group, gloo_group=group)
    state = ParallelState(
        intra_dp=dp, intra_dp_cp=dp, cp=trivial, tp=trivial, pp=trivial, ep=trivial, etp=trivial, indep_dp=trivial
    )
    monkeypatch.setattr(parallel_module, "_parallel_state", state)
    monkeypatch.setattr(platforms.current_platform, "current_device", lambda: torch.device("cpu"))
    # the installed causal-conv1d and FLA kernels need CUDA: HF's torch reference paths stand in
    for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
        monkeypatch.setattr(modeling_qwen3_5, name, inspect.unwrap(getattr(modeling_qwen3_5, name)))


def _rollout_data_per_rank(samples: list[Sample], dp_size: int, trainer_args) -> list[dict]:
    """Each DP rank's rollout data: the production conversion and DP split, a pickle round trip of each shard standing
    in for ray.put/get (the real transfer and its object sizes belong to the integration run), and the trainer's
    preparation of it."""
    args = make_args(n_samples_per_prompt=1, balance_data=False, rewards_normalization=False)
    train_data = convert_samples_to_train_data(
        args,
        samples,
        metadata={},
        custom_convert_samples_to_train_data_func=None,
        custom_reward_post_process_func=None,
    )
    shards = split_train_data_by_dp(
        args=args, data=train_data, train_parallel_config=make_train_parallel_config(dp_size=dp_size)
    )
    return [
        data_module.prepare_rollout_data(
            trainer_args,
            process_rollout_data_shard(trainer_args, pickle.loads(pickle.dumps(shard, protocol=5))),
            sample_device=torch.device("cpu"),
        )
        for shard in shards
    ]


def _model(dtype: torch.dtype) -> Qwen3_5ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        tie_word_embeddings=True,
    )
    return Qwen3_5ForCausalLM._from_config(config, attn_implementation="sdpa", dtype=dtype)


def _actor(model: Qwen3_5ForCausalLM, trainer_args) -> FSDPTrainRayActor:
    actor = object.__new__(FSDPTrainRayActor)
    actor.args = trainer_args
    actor.model = model
    actor.model_parts = [model]
    actor.output_store = None
    actor.ref_runner = None
    actor.prof = TrainProfiler(trainer_args)
    actor.precision_policy = PrecisionPolicy(param_dtype=model.dtype, reduce_dtype=torch.float32)
    actor.arch_adapter = resolve_arch_adapter(model.config)
    actor.arch_adapter.patch_model(model, trainer_args)
    actor.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    return actor


def _batch(data_iterator: data_module.DataIterator) -> dict:
    return data_module.get_batch(
        data_iterator,
        torch_native_actor.TRAIN_KEYS,
        pad_multiplier=8,
        qkv_format="thd",
        get_position_ids=True,
    )


def test_teacher_rows_reach_each_rank_with_their_targets(monkeypatch):
    samples, _ = _samples()
    _on_rank(monkeypatch, rank=0, dp_size=2)
    trainer_args = _trainer_args(micro_batch_size=2)

    for rank, rollout_data in enumerate(_rollout_data_per_rank(samples, 2, trainer_args)):
        held = samples[rank::2]  # balance_data off: the split strides
        for key in torch_native_actor.TEACHER_ROW_KEYS:
            for value, sample in zip(rollout_data[key], held, strict=True):
                rows = getattr(sample, key)[: 0 if sample.remove_sample else None]
                assert value.dtype == rows.dtype and value.tobytes() == rows.tobytes()
        assert [tokens.tolist() for tokens in rollout_data["tokens"]] == [sample.tokens for sample in held]
        masks = [[0] * sample.response_length if sample.remove_sample else sample.loss_mask for sample in held]
        assert [mask.tolist() for mask in rollout_data["loss_masks"]] == masks

        batch = _batch(data_module.DataIterator(rollout_data, micro_batch_size=2))
        targets = batch["input_loss_masks"][0].nonzero().squeeze(-1)
        top_ids = np.concatenate(batch["teacher_top_ids"]).reshape(-1, sparse_reverse_kl.TOP_K)
        assert top_ids[:, 0].tolist() == batch["tokens"][0, targets].tolist()


def test_the_forward_scores_only_target_rows_against_a_float64_reference(monkeypatch):
    """The actor's forward against every logit of the same float64 forward: each target's row p - 1, including the
    targets at segment starts, scored by the class-grouped float64 KL; the masked positions carry no loss."""
    samples, teachers = _samples()
    _on_rank(monkeypatch, rank=0, dp_size=1)
    monkeypatch.setattr(sparse_reverse_kl, "TARGET_BLOCK_ROWS", 4)  # several blocks, the last one ragged
    trainer_args = _trainer_args(micro_batch_size=len(SPECS))
    [rollout_data] = _rollout_data_per_rank(samples, 1, trainer_args)
    batch = _batch(data_module.DataIterator(rollout_data, micro_batch_size=len(SPECS)))
    targets = batch["input_loss_masks"][0].nonzero().squeeze(-1)
    assert targets.numel() == sum(sum(mask) for i, (_, mask) in enumerate(SPECS) if i != REMOVED)

    model, reference_model = _model(torch.float64), _model(torch.float64)
    actor, reference_actor = _actor(model, trainer_args), _actor(reference_model, trainer_args)
    kl = actor._forward(batch)
    kl.sum().backward()
    head = model.get_output_embeddings()
    assert "forward" not in vars(head)  # the override is gone after the forward

    logits = reference_model(**reference_actor._get_model_inputs_args(batch)).logits[0, targets - 1]
    teacher = torch.cat([teacher for i, teacher in enumerate(teachers) if i != REMOVED])
    reference = _reference_kl(logits, teacher)
    reference.sum().backward()

    # the KL runs in float32 whatever the model's dtype
    torch.testing.assert_close(kl, reference.detach(), atol=2e-5, rtol=2e-5, check_dtype=False)
    grad = torch.cat([p.grad.flatten() for p in model.parameters()])
    reference_grad = torch.cat([p.grad.flatten() for p in reference_model.parameters()])
    assert reference_grad.norm() > 0
    assert ((grad - reference_grad).norm() / reference_grad.norm()).item() <= 1e-4


def test_the_step_averages_over_every_target_of_every_rank_and_micro_batch(monkeypatch):
    """Two ranks with unequal target counts, one micro-batch without any target: the DP-averaged gradient and the
    logged KL of the step are those of the summed reverse KL of every target over the step's DP-total target count; a
    real optimizer step then changes the student."""
    samples, _ = _samples()
    # the DP-total count: the real targets only
    step_tokens = sum(sum(mask) for i, (_, mask) in enumerate(SPECS) if i != REMOVED)
    assert step_tokens == 7 + 5
    trainer_args = _trainer_args(micro_batch_size=1)
    model = _model(torch.float32)
    params = list(model.parameters())
    actor = _actor(model, trainer_args)
    rank_counts, rank_gradients, rank_logs = [], [], []

    def all_reduce(counts, group):
        rank_counts.append(counts.tolist())
        counts.fill_(step_tokens)

    monkeypatch.setattr(torch_native_actor.dist, "all_reduce", all_reduce)
    for rank in range(2):
        _on_rank(monkeypatch, rank=rank, dp_size=2)
        monkeypatch.setattr(torch_native_actor.dist, "get_rank", lambda rank=rank: rank)
        rollout_data = _rollout_data_per_rank(samples, 2, trainer_args)[rank]

        def finish_step(step_id, losses_reduced):
            rank_gradients.append([p.grad.clone() for p in params])
            rank_logs.extend(losses_reduced)

        runner = actor._step_runner()
        data_iterator, num_microbatches = actor._score_rollout(runner, rollout_data)
        assert num_microbatches == [2]
        actor._forward_backward_steps(runner, data_iterator, num_microbatches, finish_step=finish_step)
    # each rank counted its own targets: samples 0 and 2 (removed), samples 1 and 3
    assert rank_counts == [[7], [5]]
    # FSDP's gradient reduction averages over the DP ranks
    gradient = torch.cat([(sum(grads) / 2).flatten() for grads in zip(*rank_gradients, strict=True)])

    # the reference: each sample's forward on its own, summed over all targets
    _on_rank(monkeypatch, rank=0, dp_size=1)
    [rollout_data] = _rollout_data_per_rank(samples, 1, trainer_args)
    data_iterator = data_module.DataIterator(rollout_data, micro_batch_size=1)
    batches = [_batch(data_iterator) for _ in SPECS]
    kl = sum(actor._forward(batch).sum() for batch in batches)
    reference = torch.cat([grad.flatten() for grad in torch.autograd.grad(kl / step_tokens, params)])
    # a micro-batch without targets still reaches every parameter, so no rank skips FSDP's gradient reduction
    empty = actor._forward(batches[REMOVED])
    assert empty.numel() == 0
    assert all(g is not None and not g.any() for g in torch.autograd.grad(empty.sum(), params, allow_unused=True))

    assert reference.norm() > 0
    assert ((gradient - reference).norm() / reference.norm()).item() <= 1e-4
    # the logging path: every micro-batch's count, summed over both ranks as the DP all-reduce does, is the target
    # count, and the logged KL is the mean over the targets
    assert sum(log["values"][0].item() for log in rank_logs) == step_tokens
    monkeypatch.setattr(log_utils.MultiPGUtil, "all_reduce", lambda values, groups, op: None)
    logged = log_utils.aggregate_train_losses(rank_logs)
    assert abs(logged["sparse_reverse_kl"] - kl.item() / step_tokens) <= 2e-6

    before = [p.detach().clone() for p in params]
    for p, grad in zip(params, gradient.split([p.numel() for p in params]), strict=True):
        p.grad = grad.view_as(p)
    actor.optimizer.step()
    assert any(not torch.equal(p, old) for p, old in zip(params, before, strict=True))


def test_a_step_without_any_target_on_any_rank_is_skipped(monkeypatch):
    """A step whose samples were all removed has no target on any rank: it runs no forward, no backward and no
    optimizer step, and the rollout's next step trains on its own samples."""
    samples, _ = _samples()
    for sample in samples[:2]:
        sample.remove_sample = True
    trainer_args = _trainer_args(micro_batch_size=1, global_batch_size=2)
    actor = _actor(_model(torch.float32), trainer_args)
    _on_rank(monkeypatch, rank=0, dp_size=1)
    monkeypatch.setattr(torch_native_actor.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(torch_native_actor.dist, "all_reduce", lambda counts, group: None)
    [rollout_data] = _rollout_data_per_rank(samples, 1, trainer_args)
    steps = []

    runner = actor._step_runner()
    data_iterator, num_microbatches = actor._score_rollout(runner, rollout_data)
    assert num_microbatches == [2, 2]
    actor._forward_backward_steps(
        runner, data_iterator, num_microbatches, finish_step=lambda step_id, logs: steps.append((step_id, logs))
    )
    # step 0 holds the removed samples 0 and 1; step 1 the removed sample 2 and sample 3 with its single target
    [(step_id, logs)] = steps
    assert step_id == 1
    values = torch.stack([log["values"] for log in logs])
    assert values[:, 0].sum().item() == 1 and values.isfinite().all()


# ----------------------------- an attempt's chains in one update -----------------------------

DP = 4
o0, o1, o2 = OUTPUTS
# each attempt's answered calls as (call index, generated IDs); attempt 10 times out after a prompt rewrite, so its
# calls pack into two chains: five chains of four rollouts on four DP ranks
ATTEMPT_CALLS = {
    10: [(0, o0), (1, o1), (3, [STOP]), (4, o2)],
    11: [(0, o1)],
    12: [(0, o0[:20])],
    13: [(0, o2[:8])],
}


def _native_attempts(path: Path) -> dict[int, Path]:
    """The recorded attempts of ``ATTEMPT_CALLS``."""
    for index in ATTEMPT_CALLS:
        (path / str(index)).mkdir()
    paths = {10: _timed_out_attempt(path / "10")}
    for index, prompt, end_state in [(11, SYSTEM, "completed"), (12, TOOL_1, "truncated"), (13, TOOL_2, "completed")]:
        [(call_index, output)] = ATTEMPT_CALLS[index]
        _record(path / str(index), call_index, prompt, output)
        paths[index] = _finish(path / str(index), end_state)
    return paths


def _tagged_teacher_rows(tags: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One teacher row per tag whose first Top-512 ID is the tag, so a consumed row tells its target."""
    g = torch.Generator().manual_seed(tags[0])
    parts = []
    for chunk in torch.tensor(tags).split(64):
        teacher = 2 * torch.randn(len(chunk), VOCAB, generator=g)
        teacher[torch.arange(len(chunk)), chunk] += 30
        parts.append(_teacher_rows(teacher))
    top_ids, top_logprobs, specials, tail = (torch.cat(rows) for rows in zip(*parts, strict=True))
    return top_ids.numpy(), top_logprobs.numpy(), torch.cat([specials, tail[:, None]], dim=1).numpy()


def _dp_args():
    # no clipping: the step's gradient is the loss's
    return _trainer_args(micro_batch_size=1, global_batch_size=DP, clip_grad=1e9)


def _train_on_dp_rank(rank: int, root: str) -> None:
    """DP rank ``rank`` of the four processes: its shard through the TorchNative rollout step of the FSDP actor."""
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", init_method=f"file://{root}/rendezvous", rank=rank, world_size=DP, timeout=timedelta(seconds=120)
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        _on_rank(monkeypatch, rank=rank, dp_size=DP, group=dist.group.WORLD)
        trainer_args = _dp_args()
        shard = pickle.loads((Path(root) / f"shard_{rank}.pkl").read_bytes())
        rollout_data = data_module.prepare_rollout_data(
            trainer_args, process_rollout_data_shard(trainer_args, shard), sample_device=torch.device("cpu")
        )
        model = _model(torch.float32)
        actor = _actor(model, trainer_args)
        apply_fsdp2(
            model,
            init_device_mesh("cpu", (DP,)),
            args=trainer_args,
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
        )
        actor.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        actor.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(actor.optimizer, lambda step: 1.0)
        scheduler_steps = actor.lr_scheduler.last_epoch
        params = list(model.parameters())
        gradients, forwards, step_tokens, logs = [], [], [], []
        actor.optimizer.register_step_pre_hook(
            lambda optimizer, args, kwargs: gradients.append(
                torch.cat([p.grad.full_tensor().flatten() for p in params])
            )
        )

        def forward(batch):
            # each target's teacher tag with the token it predicts
            rows = batch["input_loss_masks"][0].nonzero().squeeze(-1)
            tags = np.concatenate(batch["teacher_top_ids"]).reshape(-1, sparse_reverse_kl.TOP_K)[:, 0]
            forwards.append(list(zip(tags.tolist(), batch["tokens"][0, rows].tolist(), strict=True)))
            return FSDPTrainRayActor._forward(actor, batch)

        actor._forward = forward
        count_step_loss_tokens = torch_native_actor._count_step_loss_tokens
        log_train_step = torch_native_actor.log_train_step
        monkeypatch.setattr(
            torch_native_actor,
            "_count_step_loss_tokens",
            lambda *args: step_tokens.append(count_step_loss_tokens(*args)) or step_tokens[-1],
        )
        monkeypatch.setattr(
            torch_native_actor,
            "log_train_step",
            lambda **kwargs: logs.append(kwargs["loss_dict"]) or log_train_step(**kwargs),
        )

        actor._train_core(rollout_id=0, rollout_data=rollout_data)

        rows = train_token_rows(rollout_data, rank=rank, cp_rank=0, cp_size=1, qkv_format="thd")
        result = {
            "num_microbatches": rollout_data["num_microbatches"],
            "forwards": forwards,
            "optimizer_steps": len(gradients),
            "scheduler_steps": actor.lr_scheduler.last_epoch - scheduler_steps,
            "step_tokens": [counts.tolist() for counts in step_tokens],
            "logs": logs,
            "rows": [
                (row["sample_index"], row["total_length"], row["filler"], int(row["loss_mask"].sum())) for row in rows
            ],
            "gradient": gradients[0] if rank == 0 else None,
        }
        (Path(root) / f"result_{rank}.pkl").write_bytes(pickle.dumps(result))
    dist.destroy_process_group()


def test_an_attempts_chains_train_in_one_update_with_rows_without_targets_filling_the_dp_ranks(tmp_path, monkeypatch):
    """Four attempts, one split into two chains: five chains of four rollouts on four DP ranks at one row per
    micro-batch. The rollout side fills the step with three short rows without targets or teacher rows, so every rank
    runs two micro-batches and the step stays one update: four processes each take one optimizer and one scheduler
    step, every recorded target is trained once, and the gradient and the logged KL are those of the unpadded step over
    its target count."""
    paths = _native_attempts(tmp_path)

    async def run_attempt(args, sample):
        return paths[sample.index]

    monkeypatch.setattr(native_attempt, "run_attempt", run_attempt, raising=False)
    args = make_args(
        n_samples_per_prompt=1,
        global_batch_size=DP,
        micro_batch_size=1,
        use_dynamic_batch_size=False,
        balance_data=False,
        balance_by_flops=False,
        allow_partial_train_step=False,
        multi_lora=False,
        rewards_normalization=False,
    )
    groups, tags = [], {}
    for index in ATTEMPT_CALLS:
        sample = Sample(index=index, metadata={"family": "r2e_gym", "task_id": f"task-{index}"})
        generate_input = GenerateFnInput(
            state=SimpleNamespace(args=args), sample=sample, sampling_params={}, evaluation=False
        )
        chains = asyncio.run(native_attempt.generate(generate_input)).samples
        # the teacher scorer's rows (its own tests below), each tagged with its target
        for chain in chains:
            targets = [
                (index, call, offset)
                for call, start, end in chain.metadata["opd_calls"]
                for offset in range(end - start)
            ]
            chain_tags = list(range(len(tags) + 1, len(tags) + 1 + len(targets)))
            tags.update(zip(chain_tags, targets, strict=True))
            chain.teacher_top_ids, chain.teacher_top_log_probs, chain.teacher_extra_log_probs = _tagged_teacher_rows(
                chain_tags
            )
            chain.reward = 0.0
        groups.append([chains])
    source = Counter(
        (index, call, offset, token)
        for index, calls in ATTEMPT_CALLS.items()
        for call, output in calls
        for offset, token in enumerate(output)
    )
    step_tokens = sum(source.values())

    # the rollout side splits by the trainer's parallel config
    _on_rank(monkeypatch, rank=0, dp_size=DP)
    trainer = object.__new__(FSDPTrainRayActor)
    trainer.args = _dp_args()
    config = trainer.train_parallel_config
    samples, metadata = postprocess_rollout_data(args, groups, train_parallel_config=config)
    train_data = convert_samples_to_train_data(args, samples, metadata, None, None)
    shards = split_train_data_by_dp(args, train_data, config)
    assert train_data["sample_indices"] == [10, 10, 11, 12, 13] and "opd_filler" not in train_data
    assert [shard["num_microbatches"] for shard in shards] == [[2]] * DP
    assert sum(sum(shard["opd_filler"]) for shard in shards) == 3
    assert not any("dynamic_global_batch_size" in shard for shard in shards)
    for rank, shard in enumerate(shards):
        (tmp_path / f"shard_{rank}.pkl").write_bytes(pickle.dumps(shard, protocol=5))

    ranks = torch.multiprocessing.start_processes(
        _train_on_dp_rank, args=(str(tmp_path),), nprocs=DP, join=False, start_method="spawn"
    )
    deadline = time.monotonic() + 600
    while not ranks.join(timeout=5):
        if time.monotonic() > deadline:
            for process in ranks.processes:
                process.kill()
            pytest.fail("the DP ranks did not finish their step")
    results = [pickle.loads((tmp_path / f"result_{rank}.pkl").read_bytes()) for rank in range(DP)]

    for result in results:
        assert result["num_microbatches"] == [2] and len(result["forwards"]) == 2
        assert result["optimizer_steps"] == 1 and result["scheduler_steps"] == 1
        assert result["step_tokens"] == [[step_tokens]]
    # every recorded target, each with the token it was generated as, trained once
    consumed = Counter(
        (*tags[tag], token) for result in results for forward in result["forwards"] for tag, token in forward
    )
    assert consumed == source
    # the train-token rows: each chain once, and the filler rows of two tokens without a target
    rows = [row for result in results for row in result["rows"]]
    assert sorted(row[0] for row in rows if not row[2]) == [10, 10, 11, 12, 13]
    assert [row for row in rows if row[2]] == [(-1, 2, True, 0)] * 3

    # the reference: the unpadded step, each chain's forward on its own over the step's target count
    _on_rank(monkeypatch, rank=0, dp_size=1)
    trainer_args = _dp_args()
    [rollout_data] = _rollout_data_per_rank(samples, 1, trainer_args)
    data_iterator = data_module.DataIterator(rollout_data, micro_batch_size=1)
    model = _model(torch.float32)
    actor = _actor(model, trainer_args)
    kl = sum(actor._forward(_batch(data_iterator)).sum() for _ in samples)
    params = list(model.parameters())
    reference = torch.cat([grad.flatten() for grad in torch.autograd.grad(kl / step_tokens, params)])

    gradient = results[0]["gradient"]
    assert reference.norm() > 0
    assert ((gradient - reference).norm() / reference.norm()).item() <= 1e-4
    for result in results:
        [logged] = result["logs"]
        assert abs(logged["sparse_reverse_kl"] - kl.item() / step_tokens) <= 2e-5


# ----------------------------- teacher scorer -----------------------------

ATTEMPT = 7


def _wire_response(request: dict, teacher_by_position: dict[int, torch.Tensor], request_id: str) -> dict:
    """What the patched SGLang returns for a prefill whose targets follow ``logprob_start_len``."""
    tokens, start = request["input_ids"], request["logprob_start_len"] + 1
    rows = _teacher_rows(torch.stack([teacher_by_position[p] for p in range(start, len(tokens))]))
    top_ids, top_logprobs, specials, tail = (row.numpy() for row in rows)
    tail_slot = request["token_ids_logprob"]
    extra = np.concatenate([specials, tail[:, None]], axis=1)
    return {
        "meta_info": {
            "id": request_id,
            "input_token_logprobs": [[None, tokens[start - 1], None]]
            + [[0.0, token, None] for token in tokens[start:]],
            "input_top_logprobs_shape": list(top_ids.shape),
            "input_top_logprobs_null_prefix": 1,
            "input_top_logprobs_idx_flat_b64": base64.b64encode(top_ids.astype("<i4").tobytes()).decode(),
            "input_top_logprobs_val_flat_b64": base64.b64encode(top_logprobs.astype("<f4").tobytes()).decode(),
            "input_token_ids_logprobs": [None]
            + [[[float(value), token, None] for value, token in zip(row, tail_slot, strict=True)] for row in extra],
        }
    }


def _score(
    chains: list[Sample],
    teacher_by_position: dict[int, torch.Tensor],
    statuses: dict[int, list[int]] | None = None,
    nan_end: int | None = None,
):
    """``reward_func`` on one attempt's chains against a local stand-in teacher; the requests it received. A request of
    ``end`` input tokens is answered with the next status left in ``statuses[end]``, and ``nan_end``'s answer carries a
    NaN Top-512 logprob."""
    requests, statuses = [], statuses or {}

    async def generate(http_request):
        request = orjson.loads(await http_request.read())
        requests.append(request)
        end = len(request["input_ids"])
        if statuses.get(end):
            return web.json_response({"error": {"message": "stand-in"}}, status=statuses[end].pop(0))
        answer = _wire_response(request, teacher_by_position, f"req-{len(requests)}")
        if end == nan_end:
            meta = answer["meta_info"]
            values = np.frombuffer(base64.b64decode(meta["input_top_logprobs_val_flat_b64"]), "<f4").copy()
            values[1] = np.nan
            meta["input_top_logprobs_val_flat_b64"] = base64.b64encode(values.tobytes()).decode()
        return web.json_response(answer)

    async def run():
        app = web.Application(client_max_size=2**30)
        app.router.add_post("/generate", generate)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        args = Namespace(
            rm_url=f"http://127.0.0.1:{port}/generate",
            opd_teacher_urls=None,
            opd_teacher_key="opd_teacher",
            opd_teacher_concurrency=8,
            sglang_router_request_timeout_secs=60,
        )
        try:
            return await opd_sparse_teacher.reward_func(args, chains)
        finally:
            await runner.cleanup()

    return asyncio.run(run()), requests


def _attempt() -> tuple[list[Sample], dict[int, torch.Tensor]]:
    """One attempt as two chains: calls 0 and 1 in the first, call 3 in a new chain after a prefix rewrite."""
    g = torch.Generator().manual_seed(1)
    chains = []
    for output_index, (length, mask, calls) in enumerate(
        [(14, [1, 1, 1, 0, 0, 1, 1, 1, 1], [[0, 5, 8], [1, 10, 14]]), (9, [1, 1, 1], [[3, 6, 9]])]
    ):
        sample = make_sample(
            index=10 + output_index,
            tokens=torch.randint(1, VOCAB, (length,), generator=g).tolist(),
            response_length=len(mask),
            loss_mask=mask,
            reward=None,
        )
        sample.metadata = {"opd_calls": calls, "family": "r2e_gym"}
        sample.lineage = SampleLineage(source_sample_index=ATTEMPT, output_index=output_index, output_count=2)
        chains.append(sample)
    # one teacher distribution per target; the two chains never share a target position here
    teacher_by_position = {p: 2 * torch.randn(VOCAB, generator=g, dtype=torch.float64) for p in range(14)}
    return chains, teacher_by_position


def test_the_scorer_decodes_each_calls_rows_in_mask_order_and_logs_one_line_per_request(caplog):
    chains, teacher_by_position = _attempt()
    with caplog.at_level(logging.INFO, logger=opd_sparse_teacher.__name__):
        rewards, requests = _score(chains, teacher_by_position)

    assert rewards == [0.0, 0.0]
    # each call: its full prefix up to its last generated token, scored from the position before its first
    assert [(len(r["input_ids"]), r["logprob_start_len"], r["cache_salt"]) for r in requests] == [
        (8, 4, "7"),
        (14, 9, "7"),
        (9, 5, "7"),
    ]
    for chain in chains:
        targets = [p for _, start, end in chain.metadata["opd_calls"] for p in range(start, end)]
        top_ids, top_logprobs, specials, tail = (
            row.numpy() for row in _teacher_rows(torch.stack([teacher_by_position[p] for p in targets]))
        )
        assert chain.teacher_top_ids.tobytes() == top_ids.astype("<i4").tobytes()
        assert chain.teacher_top_log_probs.tobytes() == top_logprobs.astype("<f4").tobytes()
        extra = np.concatenate([specials, tail[:, None]], axis=1).astype("<f4")
        assert chain.teacher_extra_log_probs.tobytes() == extra.tobytes()
        assert not chain.remove_sample

    lines = [
        json.loads(r.getMessage().split(" ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith("opd_teacher_call ")
    ]
    assert [
        (line["sample_index"], line["call_index"], line["prefix_tokens"], line["positions"]) for line in lines
    ] == [
        (ATTEMPT, 0, 5, 3),
        (ATTEMPT, 1, 10, 4),
        (ATTEMPT, 3, 6, 3),
    ]
    assert [line["request_id"] for line in lines] == ["req-1", "req-2", "req-3"]
    assert all(
        line["family"] == "r2e_gym" and line["decoded_bytes"] == line["positions"] * 4 * (512 + 512 + 34)
        for line in lines
    )
    assert all(line["t_send"] <= line["t_headers"] <= line["t_done"] <= line["t_parsed"] for line in lines)


def test_a_teacher_4xx_fails_the_whole_attempt_and_a_5xx_is_retried(caplog):
    chains, teacher_by_position = _attempt()
    # the first chain's second call meets a 503 and is sent again; the second chain's call is rejected
    with caplog.at_level(logging.INFO, logger=opd_sparse_teacher.__name__):
        rewards, requests = _score(chains, teacher_by_position, statuses={14: [503], 9: [400]})

    assert rewards == [0.0, 0.0] and [len(r["input_ids"]) for r in requests] == [8, 14, 14, 9]
    for chain in chains:
        assert chain.status == Sample.Status.FAILED and chain.remove_sample
        assert chain.teacher_top_ids.shape == (0, 512) and chain.teacher_extra_log_probs.shape == (0, 34)
    [line] = [
        json.loads(r.getMessage().split(" ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith("opd_teacher_rejection ")
    ]
    assert {key: line[key] for key in ("sample_index", "family", "call_index", "status", "reason", "tokens")} == {
        "sample_index": ATTEMPT,
        "family": "r2e_gym",
        "call_index": 3,
        "status": 400,
        "reason": "Bad Request",
        "tokens": 9,
    }
    assert line["response_bytes"] > 0 and line["t_send"] <= line["t_done"]


def test_a_5xx_left_after_every_try_fails_the_rollout(monkeypatch):
    monkeypatch.setattr(opd_sparse_teacher, "TEACHER_TRIES", 2)
    chains, teacher_by_position = _attempt()
    with pytest.raises(aiohttp.ClientResponseError) as error:
        _score(chains, teacher_by_position, statuses={8: [503, 503]})
    assert error.value.status == 503


def test_a_teacher_row_with_a_nan_never_reaches_the_trainer():
    chains, teacher_by_position = _attempt()
    with pytest.raises(ValueError, match="probability mass"):
        _score(chains, teacher_by_position, nan_end=8)
