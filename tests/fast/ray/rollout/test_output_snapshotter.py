import copy
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from tests.fast.ray.rollout.conftest import make_rollout_config

from miles.ray.rollout.output_snapshotter import _MAX_RETAINED_OUTPUTS, _RolloutExecutorOutputSnapshotter
from miles.utils.types import Sample, SampleLineage, WeightVersionsPerCall, WeightVersionSpan


def _args(**overrides) -> Namespace:
    return Namespace(
        **{
            "ci_test": False,
            "ci_inject_missing_prefetched_batch_bug": False,
            "enable_sample_ownership_checker": False,
            "use_output_store": False,
            # a run that saves: only save reads a captured batch
            "save": "checkpoints",
            **overrides,
        }
    )


class TestRolloutExecutorOutputSnapshotter:
    def test_without_a_save_target_a_generated_batch_is_not_held(self) -> None:
        """Without --save nothing reads a captured batch, so it is neither copied nor kept."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args(save=None))
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        assert snapshotter._snapshots == {}

    def test_the_ci_switch_leaves_a_restored_batch_unreplayed(self, tmp_path: Path) -> None:
        """The injected bug has to make the resumed run skip the batch it restored, without failing the load."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(
            args=_args(ci_test=True, ci_inject_missing_prefetched_batch_bug=True)
        )
        restored.load(tmp_path)

        assert restored.get(trainer_model_id=None, rollout_id=3) is None

    def test_the_ci_switch_lets_the_regenerated_batch_be_captured(self, tmp_path: Path) -> None:
        """The refused restored entry must go, or capturing the regenerated batch hits the duplicate key assert."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(
            args=_args(ci_test=True, ci_inject_missing_prefetched_batch_bug=True)
        )
        restored.load(tmp_path)

        assert restored.get(trainer_model_id=None, rollout_id=3) is None
        restored.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=8)], metadata={})

    @pytest.mark.parametrize("use_output_store", [False, True])
    def test_a_batch_restored_with_inline_replay_is_regenerated_under_the_store_switch(
        self, tmp_path: Path, use_output_store: bool
    ) -> None:
        """A run saved without --use-output-store holds inline replay arrays, which convert rejects under it."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        inline = Sample(index=7, rollout_routed_experts=np.zeros((1, 1, 1), dtype=np.int32))
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[inline], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args(use_output_store=use_output_store))
        restored.load(tmp_path)

        assert (restored.get(trainer_model_id=None, rollout_id=3) is None) == use_output_store

    def test_a_replayed_batch_cannot_be_captured_twice(self, tmp_path: Path) -> None:
        """Re-capturing a key would overwrite the snapshot a replayed rollout still owns."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=2, data=[], metadata={})

        with pytest.raises(AssertionError, match="captured before"):
            snapshotter.capture(trainer_model_id=None, rollout_id=2, data=[], metadata={})

    def test_a_batch_this_process_generated_is_never_replayed(self, tmp_path: Path) -> None:
        """Replaying what the running process just produced would train the same batch twice."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=2, data=[], metadata={})

        with pytest.raises(AssertionError, match="must not be replayed"):
            snapshotter.get(trainer_model_id=None, rollout_id=2)

    def test_only_the_newest_captures_are_retained(self, tmp_path: Path) -> None:
        """An unbounded store would hold every rollout a long run ever generated."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        for rollout_id in range(_MAX_RETAINED_OUTPUTS + 1):
            snapshotter.capture(trainer_model_id=None, rollout_id=rollout_id, data=[], metadata={})

        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)

        assert restored.get(trainer_model_id=None, rollout_id=0) is None
        for rollout_id in range(1, _MAX_RETAINED_OUTPUTS + 1):
            assert restored.get(trainer_model_id=None, rollout_id=rollout_id) is not None

    def test_restored_batches_do_not_push_out_the_newest_captures(self, tmp_path: Path) -> None:
        """Retention bounds what this process generated, so a batch awaiting replay cannot be evicted by it."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        for rollout_id in range(4, 4 + _MAX_RETAINED_OUTPUTS):
            restored.capture(trainer_model_id=None, rollout_id=rollout_id, data=[], metadata={})

        assert restored.get(trainer_model_id=None, rollout_id=3) is not None

    def test_a_restored_batch_is_replayed_exactly_once(self, tmp_path: Path) -> None:
        """A replayed batch reaches training once; asking for it twice is a bug, not a regeneration."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)

        assert restored.get(trainer_model_id=None, rollout_id=3).data == [Sample(index=7)]
        with pytest.raises(AssertionError, match="was already replayed"):
            restored.get(trainer_model_id=None, rollout_id=3)

    def test_an_unreplayed_restored_batch_survives_the_next_save(self, tmp_path: Path) -> None:
        """A checkpoint taken before the restored batch is consumed must keep it."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)

        restored.save(tmp_path)
        resumed = _RolloutExecutorOutputSnapshotter(args=_args())
        resumed.load(tmp_path)

        assert resumed.get(trainer_model_id=None, rollout_id=3) is not None

    def test_a_replayed_batch_still_reaches_the_next_checkpoint(self, tmp_path: Path) -> None:
        """A save writes everything the executor holds, so a restore finds captured and replayed batches alike."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        restored.capture(trainer_model_id=None, rollout_id=4, data=[Sample(index=8)], metadata={})
        assert restored.get(trainer_model_id=None, rollout_id=3) is not None

        restored.save(tmp_path)
        resumed = _RolloutExecutorOutputSnapshotter(args=_args())
        resumed.load(tmp_path)

        assert resumed.get(trainer_model_id=None, rollout_id=3).data == [Sample(index=7)]
        assert resumed.get(trainer_model_id=None, rollout_id=4).data == [Sample(index=8)]

    def test_captured_outputs_are_isolated_from_later_mutations(self, tmp_path: Path) -> None:
        """Conversion mutates the samples it was handed, and the checkpoint must not follow."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        samples = [Sample(index=7, tokens=[1, 2])]
        metadata = {"prompt_group_sizes": [1]}
        snapshotter.capture(trainer_model_id="actor", rollout_id=3, data=samples, metadata=metadata)
        samples[0].tokens.append(3)
        metadata["prompt_group_sizes"].append(2)

        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)

        output = restored.get(trainer_model_id="actor", rollout_id=3)
        assert output.data == [Sample(index=7, tokens=[1, 2])]
        assert output.metadata == {"prompt_group_sizes": [1]}

    def test_native_rl_checkpoint_preserves_values_and_shared_references(self, tmp_path: Path) -> None:
        args = make_rollout_config(
            save=str(tmp_path),
            loss_type="policy_loss",
            advantage_estimator="grpo",
            use_tis=True,
            rollout_batch_size=32,
            n_samples_per_prompt=16,
            global_batch_size=512,
        )
        snapshotter = _RolloutExecutorOutputSnapshotter(args=args)
        tokens = [1, 2, 3, 4]
        samples = [
            Sample(
                index=7,
                rollout_id=7,
                lineage=SampleLineage(source_sample_index=7, output_index=0, output_count=2),
                tokens=tokens,
                response_length=2,
                loss_mask=[1, 0],
                rollout_log_probs=[-0.1, -0.2],
                weight_versions=[WeightVersionsPerCall(spans=[WeightVersionSpan("3", 2, 4)], output_start=2)],
                status=Sample.Status.COMPLETED,
                reward=1.0,
                metadata={"opd_calls": [{"output_tokens": 2}]},
                train_metadata={"loss_mask": [1, 0]},
            ),
            Sample(
                index=8,
                rollout_id=7,
                tokens=tokens,
                response_length=2,
                loss_mask=[0, 1],
                rollout_log_probs=[-0.3, -0.4],
                status=Sample.Status.TRUNCATED,
                reward=0.0,
            ),
            Sample(
                index=9,
                rollout_id=9,
                tokens=tokens.copy(),
                response_length=2,
                loss_mask=[1, 1],
                rollout_log_probs=[-0.2, -0.5],
                status=Sample.Status.COMPLETED,
                reward=1.0,
            ),
            Sample(index=10, rollout_id=10, status=Sample.Status.FAILED),
        ]
        metadata = {"prompt_group_sizes": [3, 1], "tokens": tokens}
        expected = copy.deepcopy((samples, metadata))
        snapshotter.capture(trainer_model_id="actor", rollout_id=3, data=samples, metadata=metadata)
        tokens.append(5)
        samples[0].loss_mask[0] = 0
        samples[0].rollout_log_probs[0] = -9.0
        samples[0].metadata["opd_calls"][0]["output_tokens"] = 0
        samples[0].train_metadata["loss_mask"].append(1)
        metadata["prompt_group_sizes"].append(1)

        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=args)
        restored.load(tmp_path)
        output = restored.get(trainer_model_id="actor", rollout_id=3)
        assert (output.data, output.metadata) == expected
        assert output.data[0].tokens is output.data[1].tokens is output.metadata["tokens"]
        assert output.data[0].tokens is not output.data[2].tokens
        assert output.data[0].tokens is not tokens
        output.data[0].tokens.append(6)
        output.data[0].loss_mask[1] = 1
        output.data[0].rollout_log_probs[1] = -8.0
        output.data[0].metadata["opd_calls"].clear()
        output.data[0].train_metadata["loss_mask"].clear()
        output.metadata["prompt_group_sizes"].clear()

        restored.save(tmp_path)
        resumed = _RolloutExecutorOutputSnapshotter(args=args)
        resumed.load(tmp_path)
        replayed = resumed.get(trainer_model_id="actor", rollout_id=3)
        assert (replayed.data, replayed.metadata) == expected
        assert replayed.data[0].tokens is replayed.data[1].tokens is replayed.metadata["tokens"]
        assert replayed.data[0].tokens is not replayed.data[2].tokens

    def test_replayed_outputs_are_isolated_from_later_mutations(self, tmp_path: Path) -> None:
        """A replayed batch is mutated by conversion, and a save before training must not follow."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7, tokens=[1])], metadata={})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)

        restored.get(trainer_model_id=None, rollout_id=3).data[0].tokens.append(2)
        restored.save(tmp_path)
        resumed = _RolloutExecutorOutputSnapshotter(args=_args())
        resumed.load(tmp_path)

        assert resumed.get(trainer_model_id=None, rollout_id=3).data == [Sample(index=7, tokens=[1])]


class TestCheckpointProgressPruning:
    def test_repeated_restarts_keep_only_unfinished_batches(self, tmp_path: Path) -> None:
        """Restored snapshots are retired by completed training rather than accumulating each restart."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        for cycle in range(5):
            first = cycle * 3
            for rollout_id in range(first, first + 3):
                snapshotter.capture(trainer_model_id=None, rollout_id=rollout_id, data=[], metadata={})
            snapshotter.discard_completed(completed_rollout_ids={None: first + 1})
            snapshotter.save(tmp_path)
            snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
            snapshotter.load(tmp_path)
            assert len(snapshotter._snapshots) == 1
            assert snapshotter.get(trainer_model_id=None, rollout_id=first + 2) is not None

    def test_replayed_but_untrained_batch_survives_pruning(self, tmp_path: Path) -> None:
        """Returning a batch does not make it part of the model checkpoint."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.capture(trainer_model_id=None, rollout_id=3, data=[Sample(index=7)], metadata={})
        snapshotter.save(tmp_path)
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        snapshotter.load(tmp_path)
        snapshotter.get(trainer_model_id=None, rollout_id=3)
        snapshotter.discard_completed(completed_rollout_ids={None: 2})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        assert restored.get(trainer_model_id=None, rollout_id=3).data == [Sample(index=7)]

    def test_each_policy_uses_its_own_completed_position(self, tmp_path: Path) -> None:
        """A fast leader must not retire the slower policy's untrained snapshot."""
        snapshotter = _RolloutExecutorOutputSnapshotter(args=_args())
        for model_id in ["solver", "verifier"]:
            snapshotter.capture(trainer_model_id=model_id, rollout_id=4, data=[Sample(index=4)], metadata={})
        snapshotter.discard_completed(completed_rollout_ids={"solver": 4, "verifier": 2})
        snapshotter.save(tmp_path)
        restored = _RolloutExecutorOutputSnapshotter(args=_args())
        restored.load(tmp_path)
        assert restored.get(trainer_model_id="solver", rollout_id=4) is None
        assert restored.get(trainer_model_id="verifier", rollout_id=4).data == [Sample(index=4)]
