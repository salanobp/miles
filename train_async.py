import asyncio
import logging
import os

from miles.ray.placement_group import create_components, create_trainer_handles, maybe_start_api_server, update_weights
from miles.ray.rollout.eval_dispatch import EvalDispatcher
from miles.ray.specs.train import compute_trainer_configs
from miles.utils import checkpoint_decay
from miles.utils.arguments import validate_async_off_policy_correction
from miles.utils.async_utils import Disposer, eager_create_task, with_disposer
from miles.utils.data import remove_rollout_data_refs, remove_train_output_refs
from miles.utils.ft_utils.mini_ft_controller import maybe_start_mini_ft_controller
from miles.utils.misc import should_run_periodic_action
from miles.utils.orchestration_utils import (
    OrchestratorStartupInfo,
    init_orchestration_script,
    parse_orchestrator_startup_info,
)

logger = logging.getLogger(__name__)


async def _finish_checkpoint(args, rollout_executor, rollout_id, *, external_save, stop_after_save, prefetched=None):
    # A prefetched batch must be captured before the executor saves the cursor that already includes it.
    if prefetched is not None:
        await prefetched
    await rollout_executor.save(rollout_id)
    if args.keep_recent_checkpoints is not None:
        await asyncio.to_thread(
            checkpoint_decay.prune_checkpoints,
            args.save,
            saved_step=rollout_id,
            keep_recent=args.keep_recent_checkpoints,
            keep_every=args.keep_checkpoint_every,
            pin_saved=external_save or stop_after_save,
        )
    if external_save:
        os.remove(args.save_trigger_sentinel)
    if stop_after_save:
        os.remove(args.save_and_stop_trigger_sentinel)
        logger.info("Saved and stopped after rollout %d", rollout_id)


# The framework supports other asynchronous approaches such as fully async (see miles/rollout/fully_async_rollout.py).
async def train(startup_info: OrchestratorStartupInfo, *, disposer: Disposer):
    args = startup_info.args
    switch_sentinel = args.save_and_stop_trigger_sentinel
    if switch_sentinel is not None and (
        args.train_backend != "fsdp"
        or not args.opd_cohort_overlap
        or args.use_critic
        or args.save is None
        or not args.rollout_external_engine_addrs
    ):
        raise ValueError("Save-and-stop requires FSDP cohort overlap, external engines and a checkpoint directory")
    assert not args.colocate or args.fully_async, "Colocation is only supported for async training with --fully-async."
    # the rollout ahead stays one update old only if each rollout ends in an update published before the next starts
    assert not args.opd_cohort_overlap or (
        args.update_weights_interval == 1 and not args.colocate and not args.fully_async
    ), "--opd-cohort-overlap needs --update-weights-interval 1, without --colocate and --fully-async"
    validate_async_off_policy_correction(args)
    capability = init_orchestration_script(startup_info, disposer=disposer)
    trainer_handles = create_trainer_handles(
        args, trainer_configs=compute_trainer_configs(args), capability=capability
    )

    # the rollout manager, with sglang engines inside, and the actor and critic models
    components, actor_model, critic_model = await create_components(
        args, capability=capability, trainer_handles=trainer_handles, disposer=disposer
    )
    inference_controller, rollout_executor, num_rollout_per_epoch = components

    disposer.add(
        maybe_start_api_server(
            args,
            trainer_models={"actor": actor_model},
            inference_controller=inference_controller,
            capability=capability,
        )
    )
    disposer.add(rollout_executor)
    maybe_start_mini_ft_controller(args)

    # always update weight first so that sglang has the loaded weights from training.
    await update_weights(args, actor_model, rollout_executor, inference_controller)
    if switch_sentinel is not None:
        logger.info("External weight publication complete at rollout %d", args.start_rollout_id)

    if args.check_weight_update_equal:
        await inference_controller.check_weights(
            action="compare",
            allow_quant_error=args.check_weight_update_allow_quant_error,
            selector=args.check_weight_update_selector,
            skip_list=args.check_weight_update_skip_list,
        )

    if args.offload_rollout:
        await inference_controller.onload_kv()

    eval_dispatcher = EvalDispatcher(args, actor_model, rollout_executor)
    disposer.add(eval_dispatcher.drain)

    if args.eval_interval is not None and args.start_rollout_id == 0 and not args.skip_eval_before_train:
        await inference_controller.prepare_eval()
        await eval_dispatcher.dispatch(0, hf_dir=args.hf_checkpoint)

    async def save_training_model(model, rollout_id, force_sync):
        if args.use_critic and args.offload_train:
            await model.onload()
        await model.save_model(rollout_id, force_sync=force_sync)
        if args.use_critic and args.offload_train:
            await model.offload()

    async def offload_train():
        if args.use_critic:
            return
        if args.offload_train:
            await actor_model.offload()
        else:
            await actor_model.clear_memory()

    async def prepare_and_generate(rollout_id):
        await inference_controller.prepare_rollout(rollout_id)
        return await rollout_executor.get(rollout_id)

    async def wait_student_done(rollout_id, generation):
        # its students are done, or its generation failed first, maybe before the executor's get began
        students = asyncio.ensure_future(rollout_executor.wait_student_done(rollout_id))
        await asyncio.wait([students, generation], return_when=asyncio.FIRST_COMPLETED)
        if generation.done() and (error := generation.exception()) is not None:
            students.cancel()
            raise error
        await students

    # async train loop.
    rollout_data_next_future = await eager_create_task(prepare_and_generate(args.start_rollout_id))
    # with --opd-cohort-overlap, the rollout after the next one, started once the next one's students are done
    rollout_data_ahead_future = None
    if args.opd_cohort_overlap and args.start_rollout_id + 1 < args.num_rollout:
        # the first boundary: the second rollout's students start on the first one's weights
        await wait_student_done(args.start_rollout_id, rollout_data_next_future)
        rollout_data_ahead_future = await eager_create_task(prepare_and_generate(args.start_rollout_id + 1))
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        # Sync the last generation
        if rollout_data_next_future is not None:
            rollout_data_curr_ref = await rollout_data_next_future
        if args.opd_cohort_overlap:
            rollout_data_next_future, rollout_data_ahead_future = rollout_data_ahead_future, None

        has_next_rollout = rollout_id + 1 < args.num_rollout
        weight_update_due = (rollout_id + 1) % args.update_weights_interval == 0

        # A fully-async producer keeps generating without a pending get(). When
        # weights will change, defer the next drain so it uses the new version.
        defer_next_drain = args.fully_async and has_next_rollout and weight_update_due
        if args.colocate:
            await inference_controller.pause_generation(mode=args.pause_generation_mode)
            await inference_controller.flush_cache()
            if args.offload_rollout:
                await inference_controller.offload_kv()
                await inference_controller.offload_weights()
        else:
            # Start the next rollout early.
            if has_next_rollout and not defer_next_drain and not args.opd_cohort_overlap:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        if args.use_critic:
            values = await critic_model.train(rollout_id, rollout_data_curr_ref)
            if args.offload_train:
                await critic_model.offload()
            if rollout_id >= args.num_critic_only_steps:
                await actor_model.train(rollout_id, rollout_data_curr_ref, external_data=values)
                if args.offload_train:
                    await actor_model.offload()
            remove_train_output_refs(values)
        else:
            await actor_model.train(rollout_id, rollout_data_curr_ref)
        remove_rollout_data_refs(args, rollout_data_curr_ref)
        await rollout_executor.release(rollout_id)

        external_save = args.save_trigger_sentinel is not None and os.path.exists(args.save_trigger_sentinel)
        stop_after_save = switch_sentinel is not None and os.path.exists(switch_sentinel)
        save_due = external_save or stop_after_save or should_run_periodic_action(
            rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
        )
        if save_due:
            force_sync = external_save or switch_sentinel is not None or not has_next_rollout
            await save_training_model(actor_model, rollout_id, force_sync)
            if args.use_critic:
                await save_training_model(critic_model, rollout_id, force_sync)
            if switch_sentinel is None:
                await _finish_checkpoint(
                    args, rollout_executor, rollout_id, external_save=external_save, stop_after_save=stop_after_save
                )

        if args.colocate:
            await offload_train()
            if args.offload_rollout:
                await inference_controller.onload_weights()
        if weight_update_due:
            if args.opd_cohort_overlap:
                # the next rollout's students are done; its teacher work goes on while the weights ship
                if rollout_data_next_future is not None:
                    await wait_student_done(rollout_id + 1, rollout_data_next_future)
            elif not args.fully_async:
                # sync generate before update weights to prevent update weight in the middle of generation
                rollout_data_curr_ref = (await x) if (x := rollout_data_next_future) is not None else None
                rollout_data_next_future = None
            await update_weights(args, actor_model, rollout_executor, inference_controller, rollout_id=rollout_id)
            if defer_next_drain and not args.colocate:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))
        if save_due and switch_sentinel is not None:
            await _finish_checkpoint(
                args,
                rollout_executor,
                rollout_id,
                external_save=external_save,
                stop_after_save=stop_after_save,
                prefetched=rollout_data_next_future,
            )
            if stop_after_save:
                return
        if args.colocate:
            if args.offload_rollout:
                await inference_controller.onload_kv()
            await inference_controller.continue_generation()
            if rollout_id + 1 < args.num_rollout:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch, args.num_rollout):
            await inference_controller.prepare_eval()
            await eval_dispatcher.dispatch(rollout_id, force=rollout_id == args.num_rollout - 1)

        if (
            args.debug_exit_after_rollout is not None
            and (rollout_id - args.start_rollout_id + 1) >= args.debug_exit_after_rollout
        ):
            logger.info(
                "debug_exit_after_rollout=%d reached at rollout_id=%d, exiting",
                args.debug_exit_after_rollout,
                rollout_id,
            )
            break

        # on the weights just published, after any save and eval, as before
        if args.opd_cohort_overlap and rollout_id + 2 < args.num_rollout:
            rollout_data_ahead_future = await eager_create_task(prepare_and_generate(rollout_id + 2))


if __name__ == "__main__":
    asyncio.run(with_disposer(train, parse_orchestrator_startup_info()))
