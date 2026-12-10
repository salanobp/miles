"""One real Torch Native FSDP policy step on CPU with a rollout-side fork and TIS."""

from copy import copy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from tests.fast.backends.fsdp_utils.test_sparse_reverse_kl_step import _actor, _model, _on_rank
from tests.fast.fixtures.args_fixtures import make_trainer_args
from tests.fast.ray.rollout.conftest import make_args, make_sample
from torch.distributed.device_mesh import init_device_mesh

from miles.backends.fsdp_utils.actor import apply_fsdp2
from miles.backends.training_utils.data.rollout import prepare_rollout_data
from miles.backends.training_utils.loss.objective import count_loss_tokens
from miles.backends.training_utils.parallel import GroupInfo, get_parallel_state
from miles.backends.training_utils.torch_native import actor as torch_native_actor
from miles.ray.rollout.train_data_conversion import (
    convert_samples_to_train_data,
    process_rollout_data_shard,
    split_train_data_by_dp,
)


def test_policy_step_counts_each_attempt_once_across_forked_microbatches(monkeypatch, tmp_path):
    stem = list(range(1, 9))
    specs = [
        (0, [0, 0], [0], 0.0),  # lost attempt, first in the incoming batch
        (1, stem + [9, 10, 11, 12], [1, 0, 1], 1.0),
        (1, stem + [13, 14, 15, 16, 17, 18], [1, 1, 1, 1, 1], 1.0),
        (1, list(range(20, 33)), [1, 1, 1], 1.0),  # same attempt in a different microbatch
        (2, [33, 34, 35, 36, 37], [1], 0.0),  # verifier_error still participates with reward 0
        (3, [0, 0], [0], 1.0),  # completed attempt whose tokens could not be trained
    ]
    samples = []
    for index, (attempt, tokens, mask, reward) in enumerate(specs):
        sample = make_sample(index=index, tokens=tokens, response_length=len(mask), loss_mask=mask, reward=reward)
        sample.group_index = 0
        sample.rollout_id = attempt
        sample.rollout_log_probs = [-20.0 if value else 0.0 for value in mask]
        samples.append(sample)
    samples[0].remove_sample = True
    samples[0].metadata["opd_no_attempt"] = True
    samples[-2].metadata["end_state"] = "verifier_error"
    samples[-1].remove_sample = True
    samples[-1].metadata["opd_no_attempt"] = False

    data_args = make_args(
        global_batch_size=4,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=20,
        balance_by_flops=False,
        micro_batch_size=1,
        raw_fsdp=SimpleNamespace(state_passing_segment_length=4, state_passing_fork_shared_prefix=True),
    )
    trainer_args = make_trainer_args(
        train_backend="fsdp",
        loss_type="policy_loss",
        global_batch_size=4,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=20,
        micro_batch_size=1,
        state_passing_segment_length=4,
        state_passing_fork_shared_prefix=True,
        calculate_per_token_loss=False,
        skip_actor_forward_only=True,
        use_tis=True,
        eps_clip_high=0.2,
        qkv_format="thd",
        data_pad_size_multiplier=8,
        use_pytorch_profiler=False,
        record_memory_history=False,
    )
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rdzv'}", rank=0, world_size=1)
    try:
        _on_rank(monkeypatch, rank=0, dp_size=1, group=dist.group.WORLD)
        get_parallel_state().tp = GroupInfo(rank=0, size=1, group=dist.group.WORLD)
        # HF's CPU GDN kernel cannot read a different initial state per packed chain.
        # The GPU parity test exercises that scan; here the real FSDP step verifies the fork data and loss.
        model = _model(torch.float32, layer_types=("full_attention", "full_attention"))
        actor = _actor(model, trainer_args)

        def pack(samples):
            data = convert_samples_to_train_data(
                data_args,
                samples,
                metadata={},
                custom_convert_samples_to_train_data_func=None,
                custom_reward_post_process_func=None,
            )
            (shard,) = split_train_data_by_dp(data_args, data, actor.train_parallel_config)
            rollout_data = prepare_rollout_data(
                trainer_args, process_rollout_data_shard(trainer_args, shard), sample_device=torch.device("cpu")
            )
            return data, rollout_data

        data, rollout_data = pack(samples)
        assert data["rewards"] == pytest.approx([0.0, 1 / 3, 1 / 3, 1 / 3, -2 / 3, 1 / 3])
        assert data["rollout_mask_sums"] == [0, 10, 10, 10, 1, 0]
        assert rollout_data["num_rollouts"] == [4]
        assert len(rollout_data["micro_batch_indices"]) > 1

        apply_fsdp2(
            model, init_device_mesh("cpu", (1,)), args=trainer_args,
            param_dtype=torch.float32, reduce_dtype=torch.float32,
        )
        actor.optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        actor.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(actor.optimizer, lambda step: 1.0)
        starting_step = actor.lr_scheduler.last_epoch
        seen_forks = []
        forward = actor._forward

        def record_forward(batch):
            assert torch.is_grad_enabled()
            seen_forks.extend(batch["gdn_forks"])
            return forward(batch)

        actor._forward = record_forward
        reports = []
        log_train_step = torch_native_actor.log_train_step

        def record_report(**kwargs):
            reports.append(log_train_step(**kwargs))
            return reports[-1]

        monkeypatch.setattr(torch_native_actor, "log_train_step", record_report)
        actor._train_core(0, rollout_data)

        assert seen_forks.count(8) == 1
        assert actor.lr_scheduler.last_epoch == starting_step + 1
        assert rollout_data.get("log_probs") is None
        assert len(reports) == 1
        (report,) = reports
        assert report["train/pg_loss"] == pytest.approx(1 / 6)
        assert report["train/grad_norm"] > 0
        assert report["train/tis_clipfrac"] == pytest.approx(2 / 4)
        assert report["train/train_rollout_logprob_abs_diff"] > 0
        assert report["train/train_rollout_kl"] > 0

        # With initialized AdamW moments, an all-lost rollout must keep the optimizer and scheduler still.
        lost = [copy(samples[0]) for _ in range(4)]
        for index, sample in enumerate(lost):
            sample.index = sample.rollout_id = index + len(samples)
        data, empty_rollout_data = pack(lost)
        assert data["rewards"] == [0.0] * 4
        actor._train_core(1, empty_rollout_data)
        assert actor.lr_scheduler.last_epoch == starting_step + 1
        assert len(reports) == 1
    finally:
        dist.destroy_process_group()


def test_fsdp_policy_token_mean_keeps_the_legacy_empty_sample_count():
    args = make_trainer_args(train_backend="fsdp", loss_type="policy_loss", calculate_per_token_loss=True)
    assert count_loss_tokens(args, [torch.ones(1), torch.zeros(1)]).item() == 2
