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
from tests.fast.backends.training_utils.loss.test_sparse_reverse_kl import SPECIAL_IDS, _reference_kl, _teacher_rows
from tests.fast.examples.on_policy_distillation.test_native_attempt import (
    OUTPUTS,
    STOP,
    SYSTEM,
    TOOL_1,
    TOOL_2,
    _done,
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
from miles.rollout.cohort import COHORT, Cohort
from miles.utils.profile_utils import TrainProfiler
from miles.utils.retry_utils import NonRetryableError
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
        teacher[torch.arange(len(targets)), tokens[targets]] += 30  # each row's first Top-64 ID is its target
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
        state_passing_fork_shared_prefix=False,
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


def _model(dtype: torch.dtype, *, layer_types=("linear_attention", "full_attention")) -> Qwen3_5ForCausalLM:
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        layer_types=list(layer_types),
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


# ----------------------------- an attempt's chains in one update -----------------------------

DP = 4
o0, o1, o2 = OUTPUTS
# each attempt's answered calls as (call index, generated IDs); attempt 10 times out after a prompt rewrite, so its
# calls pack into two chains: five chains of four rollouts on four DP ranks. Attempts 0 to 3 ended in an infrastructure
# error before their first call, so the second step holds no target on any rank; in the third, attempt 23 ended the
# same way, and its rank, without a target of its own, takes part in the update that trains the other three
ATTEMPT_CALLS = {
    10: [(0, o0), (1, o1), (3, [STOP]), (4, o2)],
    11: [(0, o1)],
    12: [(0, o0[:20])],
    13: [(0, o2[:8])],
    20: [(0, o2)],
    21: [(0, o1[:12])],
    22: [(0, o0[:5])],
}
EMPTY_ATTEMPTS = [0, 1, 2, 3, 23]
STEPS = [[10, 11, 12, 13], [0, 1, 2, 3], [20, 21, 22, 23]]


def _native_attempts(path: Path) -> dict[int, Path]:
    """The recorded attempts of ``EMPTY_ATTEMPTS`` and ``ATTEMPT_CALLS``."""
    for index in [index for step in STEPS for index in step]:
        (path / str(index)).mkdir()
    paths = {index: _finish(path / str(index), "infrastructure_error", output_tokens=0) for index in EMPTY_ATTEMPTS}
    paths[10] = _timed_out_attempt(path / "10")
    for index, prompt, end_state in [
        (11, SYSTEM, "completed"),
        (12, TOOL_1, "truncated"),
        (13, TOOL_2, "completed"),
        (20, SYSTEM, "completed"),
        (21, TOOL_1, "completed"),
        (22, TOOL_2, "truncated"),
    ]:
        [(call_index, output)] = ATTEMPT_CALLS[index]
        _record(path / str(index), call_index, prompt, output)
        paths[index] = _finish(path / str(index), end_state)
    # attempt 13 ran one command three times in a row: the datasets' loop rule makes it a loop whatever ended it
    calls = [{"type": "native_preparation"}] + [{"function": {"arguments": '{"command": "ls"}'}}] * 3
    for index, call in enumerate(calls):
        (path / "13" / f"tool_{index:04d}.json").write_text(json.dumps({"call": call}))
    return paths


def _tagged_teacher_rows(tags: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One teacher row per tag whose first Top-64 ID is the tag, so a consumed row tells its target."""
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
        gradients, forwards, step_tokens, logs, before, after = [], [], [], [], [], []
        actor.optimizer.register_step_pre_hook(
            lambda optimizer, args, kwargs: gradients.append(
                torch.cat([p.grad.full_tensor().flatten() for p in params])
            )
        )

        def weights_and_adam():
            # this rank's shards of the weights and of AdamW's moments and step counts
            tensors = [t for p in params for t in (p, *actor.optimizer.state[p].values())]
            return torch.cat([getattr(t, "to_local", t.detach)().detach().flatten().float() for t in tensors])

        actor.optimizer.register_step_pre_hook(lambda optimizer, args, kwargs: before.append(weights_and_adam()))
        actor.optimizer.register_step_post_hook(lambda optimizer, args, kwargs: after.append(weights_and_adam()))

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
            # the weights and AdamW's state the empty step left
            "empty_step_kept_the_update": torch.equal(after[0], before[1]),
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
    its target count. The next step holds four attempts without any target: no rank runs its forward, and neither the
    weights nor AdamW nor the scheduler move on it; the third step trains again, with one rank whose row has no target
    in it."""
    paths = _native_attempts(tmp_path)

    async def run_attempt(args, sample, scores):
        return _done(paths[sample.index])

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
        opd_teacher_incremental=False,
    )
    groups, tags = [], {}
    for index in [index for step in STEPS for index in step]:
        sample = Sample(index=index, metadata={"family": "r2e_gym", "task_id": f"task-{index}"})
        generate_input = GenerateFnInput(
            state=SimpleNamespace(args=args), sample=sample, sampling_params={}, evaluation=False
        )
        chains = asyncio.run(native_attempt.generate(generate_input)).samples
        groups.append([chains])
        if index in EMPTY_ATTEMPTS:
            # one row without targets, which generate already gave its reward
            continue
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
    source = Counter(
        (index, call, offset, token)
        for index, calls in ATTEMPT_CALLS.items()
        for call, output in calls
        for offset, token in enumerate(output)
    )
    step_tokens = [sum(n for (index, *_), n in source.items() if index in step) for step in STEPS]

    # the rollout side splits by the trainer's parallel config
    _on_rank(monkeypatch, rank=0, dp_size=DP)
    trainer = object.__new__(FSDPTrainRayActor)
    trainer.args = _dp_args()
    config = trainer.train_parallel_config
    samples, metadata = postprocess_rollout_data(args, groups, train_parallel_config=config)
    train_data = convert_samples_to_train_data(args, samples, metadata, None, None)
    shards = split_train_data_by_dp(args, train_data, config)
    assert train_data["sample_indices"] == [10, 10, 11, 12, 13, 0, 1, 2, 3, 20, 21, 22, 23]
    assert [shard["num_microbatches"] for shard in shards] == [[2, 1, 1]] * DP
    # three filler rows, told by their sample index alone, with the typed empty teacher rows of a null source
    placed = [(shard, row, index) for shard in shards for row, index in enumerate(shard["sample_indices"])]
    fillers = [(shard, row) for shard, row, index in placed if index == -1]
    null_shard, null_row = next((shard, row) for shard, row, index in placed if index in EMPTY_ATTEMPTS)
    assert len(fillers) == 3
    for shard, row in fillers:
        for key in torch_native_actor.TEACHER_ROW_KEYS:
            null = null_shard[key][null_row]
            assert null.size == 0 and (shard[key][row].shape, shard[key][row].dtype) == (null.shape, null.dtype)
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
        assert result["num_microbatches"] == [2, 1, 1] and len(result["forwards"]) == 3
        assert result["optimizer_steps"] == 2 and result["scheduler_steps"] == 2
        assert result["empty_step_kept_the_update"]
        assert step_tokens[1] == 0 and result["step_tokens"] == [step_tokens]
    # in the third step the rank of attempt 23 runs its forward without a target, the others with theirs
    assert sorted(bool(result["forwards"][-1]) for result in results) == [False, True, True, True]
    # every recorded target, each with the token it was generated as, trained once
    consumed = Counter(
        (*tags[tag], token) for result in results for forward in result["forwards"] for tag, token in forward
    )
    assert consumed == source
    # the train-token rows: each chain once, and the filler rows of two tokens without a target
    rows = [row for result in results for row in result["rows"]]
    assert sorted(row[0] for row in rows if not row[2]) == [0, 1, 2, 3, 10, 10, 11, 12, 13, 20, 21, 22, 23]
    assert all(row[3] == 0 for row in rows if row[0] in EMPTY_ATTEMPTS)
    assert [row for row in rows if row[2]] == [(-1, 2, True, 0)] * 3

    # the reference: the unpadded first step, each chain's forward on its own over the step's target count
    _on_rank(monkeypatch, rank=0, dp_size=1)
    trainer_args = _dp_args()
    chains = [sample for sample in samples if sample.index in STEPS[0]]
    [rollout_data] = _rollout_data_per_rank(chains, 1, trainer_args)
    data_iterator = data_module.DataIterator(rollout_data, micro_batch_size=1)
    model = _model(torch.float32)
    actor = _actor(model, trainer_args)
    kl = sum(actor._forward(_batch(data_iterator)).sum() for _ in chains)
    params = list(model.parameters())
    reference = torch.cat([grad.flatten() for grad in torch.autograd.grad(kl / step_tokens[0], params)])

    gradient = results[0]["gradient"]
    assert reference.norm() > 0
    assert ((gradient - reference).norm() / reference.norm()).item() <= 1e-4
    for result in results:
        logged, _ = result["logs"]
        assert abs(logged["sparse_reverse_kl"] - kl.item() / step_tokens[0]) <= 2e-5
        # the classes' parts sum to the loss; the loop's targets are attempt 13's, the timed-out and truncated
        # attempts' the truncated ones
        classes = ("completed", "truncated", "loop")
        assert abs(sum(logged[f"opd_class/{name}/kl"] for name in classes) - logged["sparse_reverse_kl"]) <= 2e-5
        assert abs(sum(logged[f"opd_class/{name}/targets"] for name in classes) - 1) <= 1e-6
        assert abs(logged["opd_class/loop/targets"] - len(ATTEMPT_CALLS[13][0][1]) / step_tokens[0]) <= 1e-6
        assert logged["opd_class/completed/targets"] > 0 and logged["opd_class/truncated/targets"] > 0


# ----------------------------- teacher scorer -----------------------------

ATTEMPT = 7


def _wire_response(request: dict, teacher_by_position: dict[int, torch.Tensor], request_id: str) -> dict:
    """What the patched SGLang returns for a prefill whose targets follow ``logprob_start_len``: rows of the requested
    Top-k, the tail the mass outside them and the specials."""
    tokens, start = request["input_ids"], request["logprob_start_len"] + 1
    targets = torch.stack([teacher_by_position[p] for p in range(start, len(tokens))])
    rows = _teacher_rows(targets, top=request["top_logprobs_num"])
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
    requests: list | None = None,
    cancel_end: int | None = None,
):
    """``reward_func`` on one attempt's chains against a local stand-in teacher; the requests it received, collected in
    ``requests`` where given. A request of ``end`` input tokens is answered with the next status left in
    ``statuses[end]``, ``nan_end``'s answer carries a NaN Top-64 logprob, and ``cancel_end``'s request halts the
    scoring while it waits for its answer."""
    requests, statuses, scoring, release = [] if requests is None else requests, statuses or {}, [], asyncio.Event()

    async def generate(http_request):
        request = orjson.loads(await http_request.read())
        requests.append(request)
        end = len(request["input_ids"])
        if end == cancel_end:
            scoring[0].cancel()
            await release.wait()
            return web.Response()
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
            opd_teacher_replica_url=None,
            opd_teacher_token_budgets=None,
            opd_teacher_catchup_block_rows=0,
            opd_teacher_key="opd_teacher",
            opd_teacher_concurrency=8,
            sglang_router_request_timeout_secs=60,
        )
        # early rows without a teacher yet: the stand-in is the one that scored them
        if opd_sparse_teacher.early_rows.get(ATTEMPT, (0, 0))[0] is None:
            opd_sparse_teacher.early_rows[ATTEMPT] = args.rm_url, opd_sparse_teacher.early_rows[ATTEMPT][1]
        scoring.append(asyncio.create_task(opd_sparse_teacher.reward_func(args, chains)))
        try:
            return await scoring[0]
        finally:
            release.set()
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
    # The first scored row must count this special only once, even though it also occurs in the Top-64.
    teacher_by_position[5][SPECIAL_IDS.start] = 18.0
    # Specials on the teacher's ranks 64, 65, 512 and 513: the first stays in the Top-64, the others are outside it and
    # outside the teacher's tail, so each keeps its own slot.
    row = teacher_by_position[12]
    for rank, special in zip([64, 65, 512, 513], SPECIAL_IDS[1:5], strict=True):
        other = int(row.argsort(descending=True)[rank - 1])
        row[[other, special]] = row[[special, other]]
    assert row.argsort(descending=True)[[63, 64, 511, 512]].tolist() == list(SPECIAL_IDS[1:5])
    with caplog.at_level(logging.INFO, logger=opd_sparse_teacher.__name__):
        rewards, requests = _score(chains, teacher_by_position)

    assert rewards == [0.0, 0.0]
    # each call: its full prefix up to its last generated token, scored from the position before its first
    assert [(len(r["input_ids"]), r["logprob_start_len"], r["cache_salt"]) for r in requests] == [
        (8, 4, "7"),
        (14, 9, "7"),
        (9, 5, "7"),
    ]
    for request in requests:
        assert request["sampling_params"] == {"max_new_tokens": 0, "temperature": 1.0, "top_p": 1.0}
        assert request["token_ids_logprob"] == [*SPECIAL_IDS, SPECIAL_IDS.start]
        assert request["top_logprobs_num"] == sparse_reverse_kl.TOP_K
    for chain in chains:
        targets = [p for _, start, end in chain.metadata["opd_calls"] for p in range(start, end)]
        top_ids, top_logprobs, specials, tail = (
            row.numpy() for row in _teacher_rows(torch.stack([teacher_by_position[p] for p in targets]))
        )
        assert chain.teacher_top_ids.tobytes() == top_ids.astype("<i4").tobytes()
        assert chain.teacher_top_log_probs.tobytes() == top_logprobs.astype("<f4").tobytes()
        assert chain.teacher_extra_log_probs[:, :-1].tobytes() == specials.astype("<f4").tobytes()
        # the teacher's tail: the mass outside the Top-64 and the specials
        np.testing.assert_allclose(chain.teacher_extra_log_probs[:, -1], tail, rtol=0, atol=1e-6)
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
        line["family"] == "r2e_gym"
        and line["decoded_bytes"] == line["positions"] * 4 * (2 * sparse_reverse_kl.TOP_K + 34)
        for line in lines
    )
    assert all(line["t_send"] <= line["t_headers"] <= line["t_done"] <= line["t_parsed"] for line in lines)


def test_a_teacher_4xx_ends_the_attempt_at_the_rejected_call_and_a_5xx_is_retried(caplog):
    chains, teacher_by_position = _attempt()
    # the first chain's second call meets a 503 and is sent again; the second chain's call is rejected
    with caplog.at_level(logging.INFO, logger=opd_sparse_teacher.__name__):
        rewards, requests = _score(chains, teacher_by_position, statuses={14: [503], 9: [400]})

    assert rewards == [0.0, 0.0] and [len(r["input_ids"]) for r in requests] == [8, 14, 14, 9]
    # the calls before the rejected one train as a truncated attempt: the whole first chain, the second nothing
    kept, chain = chains
    assert kept.status == Sample.Status.COMPLETED and not kept.remove_sample
    assert kept.teacher_top_ids.shape == (sum(kept.loss_mask), 64)
    assert [(c.metadata["end_state"], c.metadata["opd_class"]) for c in chains] == [("truncated", 1)] * 2
    for chain in [chain]:
        assert chain.status == Sample.Status.FAILED and chain.remove_sample
        assert (chain.tokens, chain.loss_mask, chain.metadata["opd_calls"]) == ([0, 0], [0], [])
        assert chain.teacher_top_ids.shape == (0, 64) and chain.teacher_extra_log_probs.shape == (0, 34)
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
    # each request the teacher received has its one line
    kinds = Counter(r.getMessage().split(" ")[0] for r in caplog.records if r.getMessage().startswith("opd_teacher_"))
    assert kinds == {"opd_teacher_call": 2, "opd_teacher_failed_try": 1, "opd_teacher_rejection": 1}


def test_a_5xx_left_after_every_try_fails_the_rollout(monkeypatch):
    monkeypatch.setattr(opd_sparse_teacher, "TEACHER_TRIES", 2)
    chains, teacher_by_position = _attempt()
    # the rollout loop ends the run only on a NonRetryableError, and drops the group on any other error
    with pytest.raises(NonRetryableError) as error:
        _score(chains, teacher_by_position, statuses={8: [503, 503]})
    assert isinstance(error.value.__cause__, aiohttp.ClientResponseError) and error.value.__cause__.status == 503


def test_a_teacher_row_with_a_nan_never_reaches_the_trainer(caplog):
    chains, teacher_by_position = _attempt()
    requests = []
    # the broken answer to the second try ends the run instead of costing its attempt a replacement, unsent again
    with caplog.at_level(logging.INFO, logger=opd_sparse_teacher.__name__):
        with pytest.raises(NonRetryableError, match="probability mass"):
            _score(chains, teacher_by_position, statuses={8: [503]}, nan_end=8, requests=requests)

    lines = [r.getMessage().split(" ", 1) for r in caplog.records if r.getMessage().startswith("opd_teacher_")]
    assert len(requests) == len(lines) == 2 and {kind for kind, _ in lines} == {"opd_teacher_failed_try"}
    lines = [json.loads(line) for _, line in lines]
    assert [(line["try"], line["status"], line["request_id"]) for line in lines] == [(0, 503, None), (1, 200, "req-2")]
    assert lines[1]["error"].startswith("ValueError") and lines[1]["response_bytes"] > lines[0]["response_bytes"]
    assert lines[1]["t_send"] <= lines[1]["t_headers"] <= lines[1]["t_done"]
    assert lines[0]["client_request_id"] != lines[1]["client_request_id"]


def test_a_call_scored_while_its_attempt_ran_on_other_ids_than_its_chains_is_scored_again(caplog):
    chains, teacher_by_position = _attempt()
    # the first chain's calls as SourceScores keeps them: call 0 on its IDs, call 1 on IDs that differ after call 0
    other = list(chains[0].tokens)
    other[12] += 1
    rows = opd_sparse_teacher.EMPTY_ROWS
    early = {
        0: (opd_sparse_teacher._digest(chains[0].tokens[:8]), 5, rows),
        1: (opd_sparse_teacher._digest(other), 10, rows),
    }
    opd_sparse_teacher.early_rows[ATTEMPT] = None, early
    with caplog.at_level(logging.WARNING, logger=opd_sparse_teacher.__name__):
        rewards, requests = _score(chains, teacher_by_position)
    # call 0 keeps its early rows, call 1 and the second chain's call 3 go to the teacher
    assert rewards == [0.0, 0.0] and [len(r["input_ids"]) for r in requests] == [14, 9]
    assert [r.getMessage() for r in caplog.records if "other IDs" in r.getMessage()] == [
        f"attempt {ATTEMPT} call 1: scored on other IDs than its chain's, scoring it again"
    ]
    assert opd_sparse_teacher.early_rows == {}


def test_a_request_halted_after_it_was_sent_logs_one_failed_try(caplog):
    chains, teacher_by_position = _attempt()
    requests = []
    # the scoring halts while the teacher works on the first chain's second call
    with caplog.at_level(logging.INFO, logger=opd_sparse_teacher.__name__):
        with pytest.raises(asyncio.CancelledError):
            _score(chains, teacher_by_position, requests=requests, cancel_end=14)

    lines = [r.getMessage().split(" ", 1) for r in caplog.records if r.getMessage().startswith("opd_teacher_")]
    assert [len(r["input_ids"]) for r in requests] == [8, 14]
    assert [kind for kind, _ in lines] == ["opd_teacher_call", "opd_teacher_failed_try"]
    line = json.loads(lines[1][1])
    assert (line["call_index"], line["try"], line["error"]) == (1, 0, "CancelledError: ")
    assert [line[key] for key in ("status", "t_headers", "response_bytes", "request_id")] == [None] * 4


def test_a_request_halted_while_its_answer_is_decoded_logs_one_failed_try(monkeypatch, caplog):
    chains, teacher_by_position = _attempt()
    requests, decoder = [], opd_sparse_teacher._decoder()
    submit = decoder.submit

    def halting(fn, /, *args):
        # the scoring halts once the decoder has the first chain's second answer
        future = submit(fn, *args)
        if len(requests) == 2:
            asyncio.current_task().cancel()
        return future

    monkeypatch.setattr(decoder, "submit", halting)
    with caplog.at_level(logging.INFO, logger=opd_sparse_teacher.__name__):
        with pytest.raises(asyncio.CancelledError):
            _score(chains, teacher_by_position, requests=requests)

    lines = [r.getMessage().split(" ", 1) for r in caplog.records if r.getMessage().startswith("opd_teacher_")]
    assert [len(r["input_ids"]) for r in requests] == [8, 14]
    assert [kind for kind, _ in lines] == ["opd_teacher_call", "opd_teacher_failed_try"]
    line = json.loads(lines[1][1])
    assert (line["call_index"], line["try"], line["status"], line["error"]) == (1, 0, 200, "CancelledError: ")
    assert line["response_bytes"] > 0 and line["t_send"] <= line["t_headers"] <= line["t_done"]


def test_with_token_budgets_equally_fitting_teachers_are_granted_in_random_order():
    """Ties, such as idle teachers, do not all fall to the first configured one, with or without a full teacher that
    scored the attempt while it ran."""
    budgets = {"t0": 10, "t1": 10, "t2": 10}
    for earlier in (None, "t0"):
        picks = set()
        for _ in range(40):
            # t0 is full, t1 and t2 are idle
            request = SimpleNamespace(
                rollout=None,
                early=False,
                source=0,
                urls=list(budgets),
                earlier=earlier,
                tokens=1,
                grow=False,
                blocks=0,
                url=None,
                t_enter=0,
            )
            opd_sparse_teacher._admit([request], {"t0": 10, "t1": 0, "t2": 0}, budgets, 1000)
            picks.add(request.url)
        assert picks == {"t1", "t2"}


def test_with_token_budgets_an_attempt_waits_for_the_teacher_holding_fewest_tokens_and_keeps_it_for_all_requests(
    monkeypatch,
):
    """Three teachers of 12, 10 and 8 prefix tokens: an attempt holds its longest chain's tokens, with all its chains
    and tries, on the teacher that stays within its budget with them and holds fewest, and waits while none does; one
    longer than every budget waits for an idle teacher and holds it alone. Its end, a 4xx included, gives its tokens
    back, and a cancellation while it waits gives back none."""
    # ties go to the first configured teacher, so that the teachers expected below are fixed
    monkeypatch.setattr(opd_sparse_teacher, "random", SimpleNamespace(shuffle=lambda fits: None))
    chains, teacher_by_position = _attempt()
    g = torch.Generator().manual_seed(2)
    sources = {ATTEMPT: chains}
    for index, length in [(0, 8), (1, 8), (8, 2), (2, 6), (3, 4), (4, 2), (5, 2), (6, 2)]:
        # one chain of ``length`` IDs that trains its last one
        tokens = torch.randint(1, VOCAB, (length,), generator=g).tolist()
        sample = make_sample(index=index, tokens=tokens, response_length=1, loss_mask=[1], reward=None)
        sample.metadata = {"opd_calls": [[0, length - 1, length]], "family": "r2e_gym"}
        sample.lineage = SampleLineage(source_sample_index=index, output_index=0, output_count=1)
        sources[index] = [sample]
    # by teacher, each request's source and input tokens; a source's requests wait until it is released, its first
    # one meets a 503 for source 3 and a 400 for source 1
    requests = ([], [], [])

    async def run():
        arrived, release, runners, urls, tasks = {}, {}, [], [], {}
        for index in sources:
            arrived[str(index)], release[str(index)] = asyncio.Event(), asyncio.Event()
        for teacher in range(3):

            async def generate(http_request, teacher=teacher):
                request = orjson.loads(await http_request.read())
                salt = request["cache_salt"]
                first = all(entry[0] != salt for entry in requests[0] + requests[1] + requests[2])
                requests[teacher].append((salt, len(request["input_ids"])))
                arrived[salt].set()
                await release[salt].wait()
                if first and salt in ("1", "3"):
                    return web.json_response({"error": {"message": "stand-in"}}, status=400 if salt == "1" else 503)
                return web.json_response(_wire_response(request, teacher_by_position, f"req-{len(requests[teacher])}"))

            app = web.Application(client_max_size=2**30)
            app.router.add_post("/generate", generate)
            runners.append(web.AppRunner(app))
            await runners[-1].setup()
            site = web.TCPSite(runners[-1], "127.0.0.1", 0)
            await site.start()
            urls.append(f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/generate")
        args = Namespace(
            rm_url=urls[0],
            opd_teacher_urls=None,
            opd_teacher_replica_url=urls[1:],
            opd_teacher_token_budgets=[12, 10, 8],
            opd_teacher_early_budget_promille=1000,
            opd_teacher_catchup_block_rows=0,
            opd_teacher_key="opd_teacher",
            opd_teacher_concurrency=1,
            sglang_router_request_timeout_secs=60,
        )
        _, active, _ = opd_sparse_teacher._teacher_tokens(tuple(urls))

        async def start(index, admitted):
            tasks[index] = asyncio.create_task(opd_sparse_teacher.reward_func(args, sources[index]))
            if admitted:
                await asyncio.wait_for(arrived[str(index)].wait(), 30)
            else:
                await asyncio.sleep(0.5)
                assert not arrived[str(index)].is_set()

        try:
            # three idle teachers, then two: each takes the next one; 2 more fit on all three, and the idle one takes
            # them; 6 more then fit only on the third
            for index in (0, 1, 8, 2):
                await start(index, admitted=True)
            # 4 more tokens stay within only the first teacher's budget, 2 more then within only the second's
            await start(3, admitted=True)
            await start(4, admitted=True)
            assert list(active.values()) == [12, 10, 8]
            await start(5, admitted=False)
            tasks[5].cancel()
            await asyncio.wait([tasks[5]])
            assert list(active.values()) == [12, 10, 8]
            # 14 tokens: the third teacher once sources 8 and 2 end there, and while they run there source 6 waits
            await start(ATTEMPT, admitted=False)
            release["8"].set()
            release["2"].set()
            await asyncio.wait_for(arrived[str(ATTEMPT)].wait(), 30)
            assert list(active.values()) == [12, 10, 14]
            await start(6, admitted=False)
            release[str(ATTEMPT)].set()
            await asyncio.wait_for(arrived["6"].wait(), 30)
            for event in release.values():
                event.set()
            return await asyncio.wait_for(asyncio.gather(*(tasks[i] for i in sources if i != 5)), 60), active
        finally:
            for event in release.values():
                event.set()
            for runner in runners:
                await runner.cleanup()

    rewards, active = asyncio.run(run())

    assert rewards == [[0.0, 0.0]] + [[0.0]] * 7 and list(active.values()) == [0, 0, 0]
    assert requests == (
        [("0", 8), ("3", 4), ("3", 4)],
        [("1", 8), ("4", 2)],
        [("8", 2), ("2", 6), ("7", 8), ("7", 14), ("7", 9), ("6", 2)],
    )
    # the rejected attempt trains nothing, every other one its targets
    assert sources[1][0].loss_mask == [0]
    for index in (0, 2, 3, 4, 6, 8, ATTEMPT):
        assert all(chain.teacher_top_ids.shape[0] == sum(chain.loss_mask) > 0 for chain in sources[index])


def test_with_token_budgets_of_the_waiting_packed_attempts_the_one_with_most_requests_left_goes_first():
    """One teacher of 14 prefix tokens, held by source 0, and blocks of up to 4 rows: source 2 with two calls in two
    blocks gets it before source 1, which waits since earlier with three calls in one block."""
    _, teacher_by_position = _attempt()
    g = torch.Generator().manual_seed(5)
    sources = {}
    for index, mask, calls in [
        (0, [1], [[0, 13, 14]]),
        (1, [1, 1, 1], [[0, 11, 12], [1, 12, 13], [2, 13, 14]]),
        (2, [1] + [0] * 11 + [1], [[0, 1, 2], [1, 13, 14]]),
    ]:
        tokens = torch.randint(1, VOCAB, (14,), generator=g).tolist()
        sample = make_sample(index=index, tokens=tokens, response_length=len(mask), loss_mask=mask, reward=None)
        sample.metadata = {"opd_calls": calls, "family": "r2e_gym"}
        sample.lineage = SampleLineage(source_sample_index=index, output_index=0, output_count=1)
        sources[index] = [sample]
    # each request's source; source 0's waits until it is released
    requests = []

    async def run():
        arrived, release = asyncio.Event(), asyncio.Event()

        async def generate(http_request):
            request = orjson.loads(await http_request.read())
            requests.append(request["cache_salt"])
            arrived.set()
            if request["cache_salt"] == "0":
                await release.wait()
            return web.json_response(_wire_response(request, teacher_by_position, f"req-{len(requests)}"))

        app = web.Application(client_max_size=2**30)
        app.router.add_post("/generate", generate)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/generate"
        args = Namespace(
            rm_url=url,
            opd_teacher_urls=None,
            opd_teacher_replica_url=[],
            opd_teacher_token_budgets=[14],
            opd_teacher_early_budget_promille=1000,
            opd_teacher_catchup_block_rows=4,
            opd_teacher_key="opd_teacher",
            opd_teacher_concurrency=1,
            sglang_router_request_timeout_secs=60,
        )
        try:
            tasks = [asyncio.create_task(opd_sparse_teacher.reward_func(args, sources[0]))]
            await asyncio.wait_for(arrived.wait(), 30)
            for index in (1, 2):
                tasks.append(asyncio.create_task(opd_sparse_teacher.reward_func(args, sources[index])))
                await asyncio.sleep(0.5)
            release.set()
            return await asyncio.wait_for(asyncio.gather(*tasks), 60)
        finally:
            release.set()
            await runner.cleanup()

    rewards = asyncio.run(run())

    assert rewards == [[0.0], [0.0], [0.0]]
    assert requests == ["0", "2", "2", "1"]


def test_with_token_budgets_an_attempt_scored_while_it_runs_holds_its_context_and_grows_it_before_new_attempts(
    monkeypatch, caplog
):
    """One teacher of 20 prefix tokens, a student's context of 10 and at least 4 tokens held by an attempt scored while
    it runs: its first call holds its context and one catch-up block, so that two such attempts and room for one more
    context fit. A later call whose context outgrows that waits for the difference on the same teacher, before a new
    attempt that came earlier, and each held teacher logs one admission line."""
    monkeypatch.setattr(opd_sparse_teacher, "HORIZON", 10)
    monkeypatch.setattr(opd_sparse_teacher, "EARLY_TOKENS", 4)
    _, teacher_by_position = _attempt()
    g = torch.Generator().manual_seed(5)
    samples = {}
    for index in (0, 1, 2):
        tokens = torch.randint(1, VOCAB, (6,), generator=g).tolist()
        samples[index] = make_sample(index=index, tokens=tokens, response_length=1, loss_mask=[1], reward=None)
        samples[index].metadata = {"family": "r2e_gym"}
    # each request's source and input tokens
    requests = []

    async def run():
        async def generate(http_request):
            request = orjson.loads(await http_request.read())
            requests.append((request["cache_salt"], len(request["input_ids"])))
            return web.json_response(_wire_response(request, teacher_by_position, f"req-{len(requests)}"))

        app = web.Application(client_max_size=2**30)
        app.router.add_post("/generate", generate)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/generate"
        args = Namespace(
            rm_url=url,
            opd_teacher_urls=None,
            opd_teacher_replica_url=[],
            opd_teacher_token_budgets=[20],
            opd_teacher_early_budget_promille=1000,
            opd_teacher_catchup_block_rows=1,
            opd_teacher_key="opd_teacher",
            opd_teacher_concurrency=1,
            sglang_router_request_timeout_secs=60,
        )
        _, active, waiting = opd_sparse_teacher._teacher_tokens((url,))
        scores, queues = {}, {}

        async def answered(queue, sample):
            # the attempt's answered calls as native_attempt reads them
            while True:
                call_index, start, end = await queue.get()
                yield call_index, sample.tokens[:end], start

        def follow(index, call):
            scores[index], queues[index] = opd_sparse_teacher.SourceScores(args, samples[index]), asyncio.Queue()
            queues[index].put_nowait(call)
            scores[index].follow(answered(queues[index], samples[index]))

        async def arrival(entry):
            deadline = time.monotonic() + 30
            while entry not in requests:
                assert time.monotonic() < deadline, entry
                await asyncio.sleep(0.05)

        async def waits(entry):
            await asyncio.sleep(0.5)
            assert entry not in requests

        try:
            # contexts of 3 hold 4 each
            follow(0, [0, 2, 3])
            await arrival(("0", 3))
            follow(1, [0, 2, 3])
            await arrival(("1", 3))
            assert active[url] == 8
            # source 2 finds no room for its 4 and one more context, nor source 0's next call, of 6, for 3 more
            follow(2, [0, 2, 3])
            await waits(("2", 3))
            queues[0].put_nowait([1, 5, 6])
            # source 0's growth waits once its first call's rows are decoded, ahead of source 2
            deadline = time.monotonic() + 30
            while [waiter.source for waiter in waiting] != [0, 2]:
                assert time.monotonic() < deadline, waiting
                await asyncio.sleep(0.05)
            assert ("0", 6) not in requests
            # the 4 source 1 gives back go to source 0's growth, which came later
            await scores[1].halt()
            await arrival(("0", 6))
            await waits(("2", 3))
            assert active[url] == 7
            await scores[0].halt()
            await arrival(("2", 3))
            assert active[url] == 4
            await scores[2].halt()
            return active[url]
        finally:
            for source in scores.values():
                source.task.cancel()
            await runner.cleanup()

    with caplog.at_level(logging.INFO, logger=opd_sparse_teacher.__name__):
        assert asyncio.run(run()) == 0

    assert requests == [("0", 3), ("1", 3), ("0", 6), ("2", 3)]
    lines = [
        json.loads(r.getMessage().split(" ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith("opd_teacher_admission ")
    ]
    assert [(line["sample_index"], line["early"], line["tokens"], line["grow"]) for line in lines] == [
        (0, True, 4, False),
        (1, True, 4, False),
        (0, True, 3, True),
        (2, True, 4, False),
    ]


def test_with_token_budgets_a_packed_attempt_takes_the_budget_beyond_the_early_share_where_the_others_wait(
    monkeypatch, caplog
):
    """One teacher of 40 prefix tokens, of which attempts scored while they run take 550 thousandths, 22, with a
    student's context of 10: a packed attempt of 19 takes the room beyond that share next to one such attempt's 4,
    where that attempt's growth and a new one wait although the whole budget would fit them. Once the packed attempt
    gives its tokens back, both are granted."""
    monkeypatch.setattr(opd_sparse_teacher, "HORIZON", 10)
    monkeypatch.setattr(opd_sparse_teacher, "EARLY_TOKENS", 4)
    _, teacher_by_position = _attempt()
    g = torch.Generator().manual_seed(6)
    samples = {}
    for index, length in ((0, 6), (1, 6), (3, 19)):
        tokens = torch.randint(1, VOCAB, (length,), generator=g).tolist()
        samples[index] = make_sample(index=index, tokens=tokens, response_length=1, loss_mask=[1], reward=None)
        samples[index].metadata = {"family": "r2e_gym"}
    # source 3 is packed, its one call scored after its attempt ended
    samples[3].metadata["opd_calls"] = [[0, 18, 19]]
    teacher_by_position[18] = 2 * torch.randn(VOCAB, generator=g, dtype=torch.float64)
    samples[3].lineage = SampleLineage(source_sample_index=3, output_index=0, output_count=1)
    # each request's source and input tokens; the packed attempt's waits until it is released
    requests = []

    async def run():
        release = asyncio.Event()

        async def generate(http_request):
            request = orjson.loads(await http_request.read())
            requests.append((request["cache_salt"], len(request["input_ids"])))
            if request["cache_salt"] == "3":
                await release.wait()
            return web.json_response(_wire_response(request, teacher_by_position, f"req-{len(requests)}"))

        app = web.Application(client_max_size=2**30)
        app.router.add_post("/generate", generate)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/generate"
        args = Namespace(
            rm_url=url,
            opd_teacher_urls=None,
            opd_teacher_replica_url=[],
            opd_teacher_token_budgets=[40],
            opd_teacher_early_budget_promille=550,
            opd_teacher_catchup_block_rows=1,
            opd_teacher_key="opd_teacher",
            opd_teacher_concurrency=1,
            sglang_router_request_timeout_secs=60,
        )
        _, active, waiting = opd_sparse_teacher._teacher_tokens((url,))
        scores, queues = {}, {}

        async def answered(queue, sample):
            # the attempt's answered calls as native_attempt reads them
            while True:
                call_index, start, end = await queue.get()
                yield call_index, sample.tokens[:end], start

        def follow(index, call):
            scores[index], queues[index] = opd_sparse_teacher.SourceScores(args, samples[index]), asyncio.Queue()
            queues[index].put_nowait(call)
            scores[index].follow(answered(queues[index], samples[index]))

        async def arrival(entry):
            deadline = time.monotonic() + 30
            while entry not in requests:
                assert time.monotonic() < deadline, entry
                await asyncio.sleep(0.05)

        async def waits(entry):
            await asyncio.sleep(0.5)
            assert entry not in requests

        try:
            # a context of 3 holds 4 and room for 10 more, 14 within the share
            follow(0, [0, 2, 3])
            await arrival(("0", 3))
            # the packed attempt's 19 fit only beyond the share
            packed = asyncio.create_task(opd_sparse_teacher.reward_func(args, [samples[3]]))
            await arrival(("3", 19))
            assert active[url] == 23
            # source 0's next call, of 6, waits for 3 more, then source 1 for its 4, each with room for 10 more
            queues[0].put_nowait([1, 5, 6])
            deadline = time.monotonic() + 30
            while [waiter.source for waiter in waiting] != [0]:
                assert time.monotonic() < deadline, waiting
                await asyncio.sleep(0.05)
            follow(1, [0, 2, 3])
            await waits(("0", 6))
            await waits(("1", 3))
            assert [waiter.source for waiter in waiting] == [0, 1] and active[url] == 23
            # the packed attempt's 19 go back: 4 + 3 + 10 and then 7 + 4 + 10 stay within the share
            release.set()
            assert await asyncio.wait_for(packed, 30) == [0.0]
            await arrival(("0", 6))
            await arrival(("1", 3))
            assert waiting == [] and active[url] == 11
            await scores[0].halt()
            await scores[1].halt()
            return active[url]
        finally:
            release.set()
            for source in scores.values():
                source.task.cancel()
            await runner.cleanup()

    with caplog.at_level(logging.INFO, logger=opd_sparse_teacher.__name__):
        assert asyncio.run(run()) == 0

    assert requests == [("0", 3), ("3", 19), ("0", 6), ("1", 3)]
    lines = [
        json.loads(r.getMessage().split(" ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith("opd_teacher_admission ")
    ]
    assert [(line["sample_index"], line["early"], line["tokens"], line["grow"]) for line in lines] == [
        (0, True, 4, False),
        (3, False, 19, False),
        (0, True, 3, True),
        (1, True, 4, False),
    ]

def test_under_cohort_overlap_freed_teacher_tokens_go_to_the_older_rollouts_waiting_attempt_first(monkeypatch, caplog):
    """One teacher of 8 prefix tokens, two of rollout 1's attempts holding 4 each: freed tokens go to the waiting
    attempt of rollout 0 that fits them before one of rollout 1 that came earlier, and to that one before rollout 0's
    attempt of 8, which fits only once the teacher is idle. In rollout 0 a packed attempt goes before an earlier one
    scored while it runs, whose context of 2 fits only where room for one more stays free, and that one before
    rollout 1's. Every request asks for its rollout's priority, and each held teacher logs one admission line. One of
    rollout 1 that waits for as many tokens as an earlier one and is halted leaves that one its place."""
    monkeypatch.setattr(opd_sparse_teacher, "HORIZON", 2)
    g = torch.Generator().manual_seed(4)
    _, teacher_by_position = _attempt()
    # by source index, its rollout and its one chain's IDs, the last one trained; source 6 is scored while it runs
    attempts = {0: (1, 4), 1: (1, 4), 2: (1, 4), 3: (0, 8), 6: (0, 4), 4: (0, 4), 5: (1, 4)}
    sources = {}
    for index, (_, length) in attempts.items():
        tokens = torch.randint(1, VOCAB, (length,), generator=g).tolist()
        sample = make_sample(index=index, tokens=tokens, response_length=1, loss_mask=[1], reward=None)
        sample.metadata = {"opd_calls": [[0, length - 1, length]], "family": "r2e_gym"}
        sample.lineage = SampleLineage(source_sample_index=index, output_index=0, output_count=1)
        sources[index] = [sample]
    # each request's source and priority; a source's request waits until it is released
    requests = []

    async def run():
        arrived = {str(index): asyncio.Event() for index in sources}
        release = {str(index): asyncio.Event() for index in sources}

        async def generate(http_request):
            request = orjson.loads(await http_request.read())
            requests.append((request["cache_salt"], request["priority"]))
            arrived[request["cache_salt"]].set()
            await release[request["cache_salt"]].wait()
            return web.json_response(_wire_response(request, teacher_by_position, f"req-{len(requests)}"))

        app = web.Application(client_max_size=2**30)
        app.router.add_post("/generate", generate)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/generate"
        args = Namespace(
            rm_url=url,
            opd_teacher_urls=None,
            opd_teacher_replica_url=[],
            opd_teacher_token_budgets=[8],
            opd_teacher_early_budget_promille=1000,
            opd_teacher_catchup_block_rows=0,
            opd_teacher_key="opd_teacher",
            opd_teacher_concurrency=1,
            sglang_router_request_timeout_secs=60,
        )

        async def score(index):
            # the rollout executor's context for the rollout of the attempt
            COHORT.set(Cohort(attempts[index][0]))
            if index != 6:
                return await opd_sparse_teacher.reward_func(args, sources[index])
            # its one answered call, after which its attempt runs on
            chain, queue = sources[index][0], asyncio.Queue()
            queue.put_nowait(chain.metadata["opd_calls"][0])

            async def answered():
                while True:
                    call_index, start, end = await queue.get()
                    yield call_index, chain.tokens[:end], start

            scores = opd_sparse_teacher.SourceScores(args, chain)
            scores.follow(answered())
            return scores

        try:
            tasks = {}
            for index in sources:
                tasks[index] = asyncio.create_task(score(index))
                if index < 2:
                    await asyncio.wait_for(arrived[str(index)].wait(), 30)
                else:
                    await asyncio.sleep(0.5)
            tasks[5].cancel()
            await asyncio.wait([tasks[5]])
            for index, admitted in [(0, "4"), (1, "6"), (4, "2")]:
                release[str(index)].set()
                await asyncio.wait_for(arrived[admitted].wait(), 30)
            # source 6's attempt ends: its context goes back, and rollout 0's attempt of 8 waits for an idle teacher
            release["6"].set()
            await tasks[6].result().halt()
            release["2"].set()
            await asyncio.wait_for(arrived["3"].wait(), 30)
            release["3"].set()
            rewards = await asyncio.wait_for(asyncio.gather(*(tasks[index] for index in range(5))), 60)
            return rewards, tasks[6].result().rows, opd_sparse_teacher._teacher_tokens((url,))[1]
        finally:
            for event in release.values():
                event.set()
            await runner.cleanup()

    with caplog.at_level(logging.INFO, logger=opd_sparse_teacher.__name__):
        rewards, early, active = asyncio.run(run())

    assert rewards == [[0.0]] * 5 and list(active.values()) == [0] and early[0][2] is not None
    assert requests == [("0", -1), ("1", -1), ("4", 0), ("6", 0), ("2", -1), ("3", 0)]
    for index in range(5):
        assert all(chain.teacher_top_ids.shape[0] == sum(chain.loss_mask) == 1 for chain in sources[index])
    lines = [
        json.loads(r.getMessage().split(" ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith("opd_teacher_admission ")
    ]
    assert [tuple(line[key] for key in ("sample_index", "rollout", "early", "tokens")) for line in lines] == [
        (0, 1, False, 4),
        (1, 1, False, 4),
        (4, 0, False, 4),
        (6, 0, True, 2),
        (2, 1, False, 4),
        (3, 0, False, 8),
    ]


def test_with_token_budgets_an_attempt_scored_while_it_runs_holds_the_students_context_on_one_teacher(
    monkeypatch, caplog
):
    """--opd-teacher-incremental with --opd-teacher-token-budgets on two teachers of 20 prefix tokens, twice the
    student's context of 10 here: an attempt's first answered call waits until a teacher holds the context for it and
    keeps room for one more, which packed attempts take, and all its calls follow there until it ends, tool waits
    included. One that ends while it waits holds nothing and is scored after it ended; one that trains nothing gives
    its teacher to a waiting one. The calls missing from an attempt's early rows hold its longest chain on its own
    teacher while it has room, else once on the one with most room, their tries included; those behind a rejected one
    hold nothing. Each held teacher logs one admission line."""
    # ties go to the first configured teacher, so that the teachers expected below are fixed
    monkeypatch.setattr(opd_sparse_teacher, "random", SimpleNamespace(shuffle=lambda fits: None))
    monkeypatch.setattr(opd_sparse_teacher, "HORIZON", 10)
    chains, teacher_by_position = _attempt()
    attempt = make_sample(index=ATTEMPT, tokens=[1, 1], response_length=1, loss_mask=[1], reward=None)
    attempt.metadata = {"family": "r2e_gym"}
    g = torch.Generator().manual_seed(3)
    sources = {ATTEMPT: chains}
    for index in (0, 1, 2):
        tokens = torch.randint(1, VOCAB, (8,), generator=g).tolist()
        sample = make_sample(index=index, tokens=tokens, response_length=1, loss_mask=[1], reward=None)
        sample.metadata = {"opd_calls": [[0, 7, 8]], "family": "r2e_gym"}
        sample.lineage = SampleLineage(source_sample_index=index, output_index=0, output_count=1)
        sources[index] = [sample]
    # source 4: two calls, the teacher rejects the first
    rejected = make_sample(index=4, tokens=sources[2][0].tokens, response_length=3, loss_mask=[1, 0, 1], reward=None)
    rejected.metadata = {"opd_calls": [[0, 5, 6], [1, 7, 8]], "family": "r2e_gym"}
    rejected.lineage = SampleLineage(source_sample_index=4, output_index=0, output_count=1)
    sources[4] = [rejected]
    # by teacher, each request's source and input tokens; source 2's waits until it is released
    requests = ([], [])

    async def run():
        release, runners, urls, scores, queues = asyncio.Event(), [], [], {}, {}
        for teacher in range(2):

            async def generate(http_request, teacher=teacher):
                request = orjson.loads(await http_request.read())
                entry = (request["cache_salt"], len(request["input_ids"]))
                requests[teacher].append(entry)
                if request["cache_salt"] == "2":
                    await release.wait()
                if request["cache_salt"] == "4":
                    return web.json_response({"error": {"message": "stand-in"}}, status=400)
                # the first try of the call the attempt's early rows miss meets a 503
                if entry == (str(ATTEMPT), 9) and (requests[0] + requests[1]).count(entry) == 1:
                    return web.json_response({"error": {"message": "stand-in"}}, status=503)
                return web.json_response(_wire_response(request, teacher_by_position, f"req-{len(requests[teacher])}"))

            app = web.Application(client_max_size=2**30)
            app.router.add_post("/generate", generate)
            runners.append(web.AppRunner(app))
            await runners[-1].setup()
            site = web.TCPSite(runners[-1], "127.0.0.1", 0)
            await site.start()
            urls.append(f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/generate")
        args = Namespace(
            rm_url=urls[0],
            opd_teacher_urls=None,
            opd_teacher_replica_url=urls[1:],
            opd_teacher_token_budgets=[20, 20],
            opd_teacher_early_budget_promille=1000,
            opd_teacher_catchup_block_rows=0,
            opd_teacher_key="opd_teacher",
            opd_teacher_concurrency=1,
            sglang_router_request_timeout_secs=60,
        )
        _, active, _ = opd_sparse_teacher._teacher_tokens(tuple(urls))

        async def answered(queue, chain):
            # the attempt's answered calls as native_attempt reads them
            while True:
                call_index, start, end = await queue.get()
                yield call_index, chain.tokens[:end], start

        def follow(index, sample, chain, call):
            scores[index], queues[index] = opd_sparse_teacher.SourceScores(args, sample), asyncio.Queue()
            queues[index].put_nowait(call)
            scores[index].follow(answered(queues[index], chain))

        async def arrival(entry):
            deadline = time.monotonic() + 30
            while entry not in requests[0] + requests[1]:
                assert time.monotonic() < deadline, entry
                await asyncio.sleep(0.05)

        async def waits(entry):
            await asyncio.sleep(0.5)
            assert entry not in requests[0] + requests[1]

        try:
            (first, second), (third,) = (chain.metadata["opd_calls"] for chain in chains)
            # source 4's first call is rejected while its attempt runs, which gives its teacher back
            follow(4, rejected, rejected, [0, 5, 6])
            await arrival(("4", 6))
            await scores[4].halt()
            assert scores[4].rows[0][2] is None and list(active.values()) == [0, 0]
            follow(ATTEMPT, attempt, chains[0], first)
            await arrival((str(ATTEMPT), 8))
            follow(1, sources[1][0], sources[1][0], [0, 7, 8])
            await arrival(("1", 8))
            assert list(active.values()) == [10, 10]
            # source 4's second call, behind the rejection, holds nothing on its full teacher and is never sent
            opd_sparse_teacher.early_rows[4] = scores[4].url, scores[4].rows
            assert await asyncio.wait_for(opd_sparse_teacher.reward_func(args, sources[4]), 5) == [0.0]
            # both teachers hold a context: source 0 waits until source 1's attempt ends, training nothing
            follow(0, sources[0][0], sources[0][0], [0, 7, 8])
            await waits(("0", 8))
            await scores[1].halt()
            await arrival(("0", 8))
            assert list(active.values()) == [10, 10] and scores[0].url == urls[1]
            # source 2's attempt ends while it waits: it holds nothing and, packed, takes the room kept free
            follow(2, sources[2][0], sources[2][0], [0, 7, 8])
            await waits(("2", 8))
            await scores[2].halt()
            assert scores[2].url is None and not scores[2].rows and list(active.values()) == [10, 10]
            late = asyncio.create_task(opd_sparse_teacher.reward_func(args, sources[2]))
            await arrival(("2", 8))
            assert list(active.values()) == [18, 10]
            # the attempt's next call after a tool wait on the same teacher
            queues[ATTEMPT].put_nowait(second)
            await arrival((str(ATTEMPT), 14))
            await scores[ATTEMPT].halt()
            await scores[0].halt()
            assert list(active.values()) == [8, 0]
            # as native_attempt hands them over: source 0 has all its rows and sends nothing more
            for index in (0, ATTEMPT):
                opd_sparse_teacher.early_rows[index] = scores[index].url, scores[index].rows
            assert await opd_sparse_teacher.reward_func(args, sources[0]) == [0.0]
            # call 3 starts a new chain after a prefix rewrite and was never scored: the attempt's longest chain, 14
            # tokens, has no room on its own teacher and holds the idle one for the call and its retry
            rest = asyncio.create_task(opd_sparse_teacher.reward_func(args, chains))
            await arrival((str(ATTEMPT), 9))
            assert list(active.values()) == [8, 14]
            release.set()
            return await asyncio.wait_for(asyncio.gather(late, rest), 60), active
        finally:
            release.set()
            for source in scores.values():
                source.task.cancel()
            for runner in runners:
                await runner.cleanup()

    with caplog.at_level(logging.INFO, logger=opd_sparse_teacher.__name__):
        rewards, active = asyncio.run(run())

    assert rewards == [[0.0], [0.0, 0.0]] and list(active.values()) == [0, 0] and opd_sparse_teacher.early_rows == {}
    assert requests == ([("4", 6), ("7", 8), ("2", 8), ("7", 14)], [("1", 8), ("0", 8), ("7", 9), ("7", 9)])
    lines = [
        json.loads(r.getMessage().split(" ", 1)[1])
        for r in caplog.records
        if r.getMessage().startswith("opd_teacher_admission ")
    ]
    fields = ("sample_index", "early", "tokens", "earlier_teacher", "teacher", "switched")
    assert [tuple(line[key] for key in fields) for line in lines] == [
        (4, True, 10, None, 0, False),
        (ATTEMPT, True, 10, None, 0, False),
        (1, True, 10, None, 1, False),
        (0, True, 10, None, 1, False),
        (2, False, 8, None, 0, False),
        (ATTEMPT, False, 14, 0, 1, True),
    ]
    # source 0 waited for a teacher
    assert [line["wait_seconds"] >= 0.5 for line in lines] == [False, False, False, True, False, False]
    assert all(line["t_admit"] - line["t_enter"] == line["wait_seconds"] for line in lines)
    assert rejected.loss_mask == [0] and rejected.remove_sample
    for chain in chains:
        targets = [p for _, start, end in chain.metadata["opd_calls"] for p in range(start, end)]
        top_ids, top_logprobs, specials, _ = (
            row.numpy() for row in _teacher_rows(torch.stack([teacher_by_position[p] for p in targets]))
        )
        assert chain.teacher_top_ids.tobytes() == top_ids.astype("<i4").tobytes()
        assert chain.teacher_top_log_probs.tobytes() == top_logprobs.astype("<f4").tobytes()
        assert chain.teacher_extra_log_probs[:, :-1].tobytes() == specials.astype("<f4").tobytes()
    for index in (0, 2):
        assert sources[index][0].teacher_top_ids.shape == (1, 64) and sources[index][0].loss_mask == [1]
