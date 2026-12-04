"""Packed documents must stay independent through Qwen3.5's GatedDeltaNet and vision tower on the real kernels.

The CPU tests cannot check this: without FLA, causal_conv1d and flash-attn, HF's torch fallbacks ignore
``cu_seqlens`` and ``seq_idx``, so a leak between packed documents is invisible there.
"""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=300, suite="stage-b-2-gpu-h200", labels=["fsdp"], hardware=["hopper"])

import inspect
import itertools
import math
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration

from miles.backends.fsdp_utils.actor import FSDPTrainRayActor
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter

# Measured on H200 (transformers 5.12.1, fla 0.5.2, causal_conv1d 1.6.1, flash-attn 2.7.4), both head sizes:
# packed log-probs equal the solo runs bitwise, so the floor sets their tolerance; packed gradients sit
# within 4.1e-3 of the solo sum, about the bf16 rounding of that sum (2.7e-3 to 3.3e-3). Without the packing
# kwargs the later documents move by 0.035 to 0.23 in log-prob and 0.30 to 0.99 in relative gradient, at
# least 28x the tolerance.
_NOISE_FLOOR = 1e-3
_NOISE_MULTIPLE = 4
_LEAK_MARGIN = 10

_VOCAB = 512
# 128 is the linear-attention head size of the released Qwen3.5 checkpoints, which FLA 0.5 runs on its
# FlashQLA kernel on Hopper; every other size runs on FLA's Triton kernels.
_LINEAR_HEAD_DIMS = pytest.mark.parametrize("linear_head_dim", [64, 128], ids=lambda dim: f"linear_head_dim_{dim}")


def _text_config(linear_head_dim):
    return dict(
        vocab_size=_VOCAB,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=linear_head_dim,
        linear_value_head_dim=linear_head_dim,
    )


_IMAGE_TOKEN, _VIDEO_TOKEN, _VISION_START, _VISION_END = 508, 509, 510, 511
# a 1x4x4 patch grid; spatial_merge_size=2 merges it into 4 image tokens
_IMAGE_GRID_THW = (1, 4, 4)
_IMAGE_TOKENS = 4
_PATCH_DIM = 3 * 2 * 2 * 2  # in_channels * temporal_patch_size * patch_size**2


def _tiny_text_model(linear_head_dim):
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM._from_config(
        Qwen3_5TextConfig(**_text_config(linear_head_dim)),
        attn_implementation="flash_attention_2",
        dtype=torch.bfloat16,
    )
    return model.cuda().eval()


def _tiny_vision_language_model(linear_head_dim):
    torch.manual_seed(0)
    text_config = _text_config(linear_head_dim)
    config = Qwen3_5Config(
        text_config=text_config,
        vision_config=dict(
            depth=2,
            hidden_size=128,
            intermediate_size=256,
            num_heads=2,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            in_channels=3,
            out_hidden_size=text_config["hidden_size"],
            num_position_embeddings=16,
        ),
        image_token_id=_IMAGE_TOKEN,
        video_token_id=_VIDEO_TOKEN,
        vision_start_token_id=_VISION_START,
        vision_end_token_id=_VISION_END,
    )
    model = Qwen3_5ForConditionalGeneration._from_config(
        config, attn_implementation="flash_attention_2", dtype=torch.bfloat16
    )
    assert model.config.text_config._attn_implementation == "flash_attention_2"
    assert model.config.vision_config._attn_implementation == "flash_attention_2"
    return model.cuda().eval()


def _random_tokens(length, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randint(1, _IMAGE_TOKEN, (length,), device="cuda", generator=generator)


def _packed_batch(docs, padded_length):
    """What `get_batch` hands the FSDP actor in thd format: documents back to back, then pad tokens (id 0,
    position 0) recorded as one trailing segment."""
    lengths = [doc.numel() for doc in docs]
    pad = padded_length - sum(lengths)
    cu_seqlens_host = tuple(itertools.accumulate([*lengths, pad], initial=0))
    zeros = torch.zeros(pad, dtype=torch.long, device="cuda")
    return dict(
        tokens=torch.cat([*docs, zeros]).view(1, -1),
        position_ids=torch.cat([*(torch.arange(n, device="cuda") for n in lengths), zeros]).view(1, -1),
        cu_seqlens=torch.tensor(cu_seqlens_host, dtype=torch.int32, device="cuda"),
        cu_seqlens_host=cu_seqlens_host,
        max_seqlen=max(end - start for start, end in itertools.pairwise(cu_seqlens_host)),
        unconcat_tokens=docs,
    )


def _backend_args(segment_length=None, fork=False):
    return SimpleNamespace(
        backend=SimpleNamespace(state_passing_segment_length=segment_length, state_passing_fork_shared_prefix=fork)
    )


def _actor_for(model, segment_length=None, fork=False):
    actor = object.__new__(FSDPTrainRayActor)
    actor.args = _backend_args(segment_length, fork)
    actor.arch_adapter = resolve_arch_adapter(model.config)
    return actor


def _stock_inputs(batch):
    """The packed row as stock HF sees it: boundaries only through position_ids."""
    inputs = dict(input_ids=batch["tokens"], position_ids=batch["position_ids"], attention_mask=None)
    inputs.update(batch.get("multimodal_train_inputs") or {})
    return inputs


def _token_logprobs(model, inputs):
    """log p(token t+1 | tokens <= t) for every position of the single row."""
    logits = model(**inputs).logits
    targets = inputs["input_ids"][:, 1:, None]
    return torch.log_softmax(logits.float(), dim=-1)[:, :-1].gather(-1, targets)[0, :, 0]


def _per_document(row_logprobs, batch, num_docs):
    """Split a packed row's log-probs into each document's within-document predictions."""
    bounds = itertools.pairwise(batch["cu_seqlens_host"][: num_docs + 1])
    return [row_logprobs[start : end - 1] for start, end in bounds]


def _max_gaps(packed_docs, solo_docs):
    return [(packed - solo).abs().max().item() for packed, solo in zip(packed_docs, solo_docs, strict=True)]


def _tolerance(noise):
    """A tolerance from a gap measured where no leak is possible."""
    return max(_NOISE_MULTIPLE * noise, _NOISE_FLOOR)


@_LINEAR_HEAD_DIMS
@torch.no_grad()
def test_packed_text_documents_match_each_document_run_alone(linear_head_dim):
    """GatedDeltaNet carrying recurrence or conv state from one packed document into the next."""
    model = _tiny_text_model(linear_head_dim)
    docs = [_random_tokens(length, seed) for seed, length in enumerate((37, 64, 129))]
    batch = _packed_batch(docs, padded_length=256)
    assert batch["cu_seqlens_host"] == (0, 37, 101, 230, 256) and batch["max_seqlen"] == 129

    solo = [_token_logprobs(model, dict(input_ids=doc.view(1, -1))) for doc in docs]
    packed = _per_document(_token_logprobs(model, _actor_for(model)._get_model_inputs_args(batch)), batch, len(docs))
    stock = _per_document(_token_logprobs(model, _stock_inputs(batch)), batch, len(docs))

    gaps, stock_gaps = _max_gaps(packed, solo), _max_gaps(stock, solo)
    tolerance = _tolerance(gaps[0])  # the first document has no predecessor to leak from
    print(f"packed-vs-solo max |dlogp| per doc {gaps}; without packing kwargs {stock_gaps}; tolerance {tolerance}")
    assert max(gaps[1:]) <= tolerance
    assert min(stock_gaps[1:]) >= _LEAK_MARGIN * tolerance  # the comparison detects a leak


def _grads(model, loss_fn):
    model.zero_grad(set_to_none=True)
    loss_fn().backward()
    return {name: param.grad.float().clone() for name, param in model.named_parameters() if param.grad is not None}


def _sum_grads(grads_list):
    return {name: sum(grads[name] for grads in grads_list) for name in grads_list[0]}


def _max_relative_error(grads, reference):
    assert grads.keys() == reference.keys()
    return max(((grads[name] - ref).norm() / ref.norm()).item() for name, ref in reference.items() if ref.norm() > 0)


@_LINEAR_HEAD_DIMS
def test_packed_gradients_match_the_sum_of_each_document_run_alone(linear_head_dim):
    """Backward under gradient checkpointing mixing gradient between packed documents."""
    model = _tiny_text_model(linear_head_dim)
    model.gradient_checkpointing_enable()
    model.train()
    docs = [_random_tokens(length, seed) for seed, length in enumerate((37, 64, 129))]
    batch = _packed_batch(docs, padded_length=256)
    packing_inputs = _actor_for(model)._get_model_inputs_args(batch)

    def packed_loss(inputs, docs_in_loss):
        return lambda: sum(
            _per_document(_token_logprobs(model, inputs), batch, len(docs))[i].sum() for i in docs_in_loss
        )

    def solo_loss(doc):
        return lambda: _token_logprobs(model, dict(input_ids=doc.view(1, -1))).sum()

    all_docs = range(len(docs))
    solo_sum = _sum_grads([_grads(model, solo_loss(doc)) for doc in docs])
    packed = _grads(model, packed_loss(packing_inputs, all_docs))
    # Gradients are linear in the loss, so this gap is only bf16 rounding from adding three bf16 gradients
    # where one backward rounds once; the solo sum carries the same rounding.
    rounding = _max_relative_error(
        packed, _sum_grads([_grads(model, packed_loss(packing_inputs, [i])) for i in all_docs])
    )
    error = _max_relative_error(packed, solo_sum)
    stock_error = _max_relative_error(_grads(model, packed_loss(_stock_inputs(batch), all_docs)), solo_sum)

    tolerance = _tolerance(rounding)
    print(
        f"max per-param relative grad error vs the solo sum: packed {error}, without packing kwargs "
        f"{stock_error}; rounding of the sum {rounding}; tolerance {tolerance}"
    )
    assert error <= tolerance
    assert stock_error >= _LEAK_MARGIN * tolerance


def _image_document(text_length, seed):
    image = torch.tensor([_VISION_START, *[_IMAGE_TOKEN] * _IMAGE_TOKENS, _VISION_END], device="cuda")
    return torch.cat([image, _random_tokens(text_length, seed)])


def _image_inputs(seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    num_patches = _IMAGE_GRID_THW[0] * _IMAGE_GRID_THW[1] * _IMAGE_GRID_THW[2]
    return dict(
        pixel_values=torch.randn(num_patches, _PATCH_DIM, device="cuda", generator=generator, dtype=torch.bfloat16),
        image_grid_thw=torch.tensor([_IMAGE_GRID_THW], device="cuda"),
    )


@_LINEAR_HEAD_DIMS
@torch.no_grad()
def test_packed_image_document_matches_the_image_document_run_alone(linear_head_dim):
    """An image document reading its predecessor's state. Which LM kwargs HF hands the vision tower is pinned by
    test_qwen3_5_vision_tower_never_sees_language_model_packing_kwargs in tests/fast."""
    model = _tiny_vision_language_model(linear_head_dim)
    adapter = resolve_arch_adapter(model.config)
    docs = [_random_tokens(37, seed=0), _image_document(text_length=58, seed=1)]
    batch = _packed_batch(docs, padded_length=128)
    batch["multimodal_train_inputs"] = _image_inputs(seed=2)
    packing_inputs = _actor_for(model)._get_model_inputs_args(batch)

    adapter.patch_model(model, None)
    # the actor hands HF 1-D text positions, so without them HF would build multimodal RoPE positions instead
    solo = [
        _token_logprobs(model, dict(input_ids=docs[0].view(1, -1))),
        _token_logprobs(
            model,
            dict(
                input_ids=docs[1].view(1, -1),
                position_ids=torch.arange(docs[1].numel(), device="cuda").view(1, -1),
                **batch["multimodal_train_inputs"],
            ),
        ),
    ]
    packed = _per_document(_token_logprobs(model, packing_inputs), batch, len(docs))
    stock = _per_document(_token_logprobs(model, _stock_inputs(batch)), batch, len(docs))

    gaps, stock_gaps = _max_gaps(packed, solo), _max_gaps(stock, solo)
    tolerance = _tolerance(gaps[0])  # the text document comes first, so nothing can leak into it
    print(
        f"packed-vs-solo max |dlogp| [text, image] {gaps}; without packing kwargs {stock_gaps}; tolerance {tolerance}"
    )
    assert gaps[1] <= tolerance
    assert stock_gaps[1] >= _LEAK_MARGIN * tolerance


_SEGMENT = 64  # one FLA chunk, so segment boundaries fall on chunk boundaries as they do at 16,384


def _last_token_nll(logits, tokens):
    """The loss only at a chain's end, so any gradient on its first segment came through the carried state."""
    return -torch.log_softmax(logits[-2].float(), dim=-1)[tokens[-1]]


def _state_passing_embedding_grads(model, batch):
    """Input-embedding gradients of the last chain's end loss through the actor's state-passing inputs."""
    actor = _actor_for(model, segment_length=_SEGMENT)
    actor.arch_adapter.patch_model(model, actor.args)
    inputs = actor._get_model_inputs_args(batch)
    embeds = model.get_input_embeddings()(inputs.pop("input_ids")).detach().requires_grad_()
    end = batch["cu_seqlens_host"][len(batch["unconcat_tokens"])]
    _last_token_nll(model(inputs_embeds=embeds, **inputs).logits[0, :end], batch["tokens"][0, :end]).backward()
    return embeds.grad[0].float()


def _segmentwise_embedding_grads(model, chain, monkeypatch):
    """The unroll the packed forward must equal: one forward per segment, each handing every GatedDeltaNet's final
    state to the same layer of the next, kept in the graph, and the loss at the chain's end."""
    chunk = modeling_qwen3_5.torch_chunk_gated_delta_rule
    carried, handed = [], []

    def carrying_chunk(*args, initial_state=None, output_final_state=False, **kwargs):
        state = carried[len(handed)] if carried else None
        out, final_state = chunk(*args, initial_state=state, output_final_state=True, **kwargs)
        handed.append(final_state)
        return out, None

    embeds = model.get_input_embeddings()(chain.view(1, -1)).detach().requires_grad_()
    with monkeypatch.context() as patch:
        patch.setattr(modeling_qwen3_5, "torch_chunk_gated_delta_rule", carrying_chunk)
        for start in range(0, chain.numel(), _SEGMENT):
            segment = embeds[:, start : start + _SEGMENT]
            positions = torch.arange(segment.size(1), device="cuda").view(1, -1)
            logits = model(inputs_embeds=segment, position_ids=positions, use_cache=False).logits
            carried, handed = handed, []
    _last_token_nll(logits[0], chain).backward()
    return embeds.grad[0].float()


@_LINEAR_HEAD_DIMS
def test_state_passing_gradient_reaches_the_first_segment_as_in_the_unroll(linear_head_dim, monkeypatch):
    """Full BPTT: a chain of three segments packed after another chain, its loss only at the end. The gradient on its
    first segment's input embeddings, which only the carried GatedDeltaNet state connects to the loss, matches the
    fp32 segment-wise unroll; the bf16 production kernels (FLA, causal_conv1d, flash attention) stay close to it."""
    torch.manual_seed(0)
    fp32_model = Qwen3_5ForCausalLM._from_config(
        Qwen3_5TextConfig(**_text_config(linear_head_dim)), attn_implementation="sdpa", dtype=torch.float32
    ).cuda()
    for module in fp32_model.modules():
        if type(module).__name__.endswith("GatedDeltaNet"):
            # the slowest decay the init draws: at random ones the state forgets segment 1 before the loss
            module.A_log.data.fill_(math.log(0.01))
    chains = [_random_tokens(70, seed=0), _random_tokens(2 * _SEGMENT + 37, seed=1)]
    batch = _packed_batch(chains, padded_length=256)
    start = batch["cu_seqlens_host"][1]
    reference = _segmentwise_embedding_grads(fp32_model, chains[1], monkeypatch)[:_SEGMENT]

    # the OPD env ships FlashAttention 4 only: FlashAttention 2 has no torch 2.13 build, as wheel or on the Hub
    bf16_model = Qwen3_5ForCausalLM._from_config(
        Qwen3_5TextConfig(**_text_config(linear_head_dim)),
        attn_implementation="flash_attention_4",
        dtype=torch.bfloat16,
    ).cuda()
    bf16_model.load_state_dict(fp32_model.state_dict())
    # transformers falls back to torch paths that ignore seq_idx and cu_seqlens when a package is missing
    kernels = {}
    for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
        function = getattr(modeling_qwen3_5, name)
        resolved = inspect.getclosurevars(function).nonlocals.get("implementation", function)
        kernels[name] = inspect.unwrap(resolved).__module__
    print(f"kernels {kernels}, bf16 attention {bf16_model.config._attn_implementation}")
    assert modeling_qwen3_5.__name__ not in kernels.values(), f"a torch fallback ignores the boundaries: {kernels}"
    grads = {}
    for name, model in (("fp32", fp32_model), ("bf16", bf16_model)):
        model.zero_grad(set_to_none=True)
        model.gradient_checkpointing_enable()
        model.train()
        grads[name] = _state_passing_embedding_grads(model, batch)

    first_segment = {name: grad[start : start + _SEGMENT] for name, grad in grads.items()}
    relative_l2 = {name: ((grad - reference).norm() / reference.norm()).item() for name, grad in first_segment.items()}
    fp32_max_abs = (first_segment["fp32"] - reference).abs().max().item()
    cosine = torch.nn.functional.cosine_similarity(first_segment["bf16"].flatten(), reference.flatten(), dim=0).item()
    chain_a_max_abs = {name: grad[:start].abs().max().item() for name, grad in grads.items()}
    worst = divmod((first_segment["fp32"] - reference).abs().argmax().item(), reference.size(1))
    print(
        f"first-segment embedding gradient vs fp32 unroll: |ref| {reference.norm().item():.3e}, "
        f"rel L2 {relative_l2}, fp32 max abs {fp32_max_abs:.3e} at (position, channel) {worst}: "
        f"{first_segment['fp32'][worst].item():.6e} vs {reference[worst].item():.6e}, bf16 cosine {cosine:.6f}, "
        f"chain A max abs {chain_a_max_abs}"
    )
    # every check is evaluated before any fails; FLA's Triton kernels run fp32 matmuls in TF32 on the GPU, so the
    # fp32 arm has no max-abs bound here
    checks = {
        "reference nonzero": reference.norm().item() > 0,
        "fp32 rel L2 <= 1e-3": relative_l2["fp32"] <= 1e-3,
        "bf16 finite and nonzero": bool(torch.isfinite(first_segment["bf16"]).all())
        and first_segment["bf16"].norm().item() > 0,
        "bf16 rel L2 <= 0.05 and cosine >= 0.995": relative_l2["bf16"] <= 0.05 and cosine >= 0.995,
        # the chain packed before is nobody's context
        "chain A gradient exactly zero": all(value == 0 for value in chain_a_max_abs.values()),
    }
    print(f"checks {checks}")
    assert all(checks.values()), checks


_STEM = 2 * _SEGMENT


def _relative_l2(grad, reference):
    return ((grad - reference).norm() / reference.norm()).item()


@_LINEAR_HEAD_DIMS
def test_forked_chain_matches_the_chain_packed_whole(linear_head_dim, monkeypatch):
    """--state-passing-fork-shared-prefix: chain 2 shares chain 1's first two segments, packs cut after them and
    starts from chain 1's GatedDeltaNet state there. Against [chain 1, chain 2] packed whole, under the loss both
    share (every chain's NLL on the rows the cut chain keeps): chain 2's log-probs and input-embedding gradients
    match, and the shared stem's gradient is the sum of both chains' stem gradients, which only the state's gradient
    flowing back into the stem gives. Packed cut without the fork, chain 2 starts from zeros and misses both."""
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM._from_config(
        Qwen3_5TextConfig(**_text_config(linear_head_dim)), attn_implementation="sdpa", dtype=torch.float32
    ).cuda()
    for module in model.modules():
        if type(module).__name__.endswith("GatedDeltaNet"):
            # the slowest decay the init draws, so that the state chain 2 starts from matters
            module.A_log.data.fill_(math.log(0.01))
    model.gradient_checkpointing_enable()
    model.train()
    chain_1 = _random_tokens(_STEM + 40, seed=0)
    chain_2 = torch.cat([chain_1[:_STEM], _random_tokens(90, seed=1)])
    actor = _actor_for(model, segment_length=_SEGMENT, fork=True)
    # patch_model swaps the module's delta rule for the forking one; monkeypatch puts the original back afterwards
    rule = modeling_qwen3_5.torch_chunk_gated_delta_rule
    monkeypatch.setattr(modeling_qwen3_5, "torch_chunk_gated_delta_rule", rule)
    actor.arch_adapter.patch_model(model, actor.args)

    arms = {}
    for name, chains, forks in (
        ("whole", [chain_1, chain_2], [0, 0]),
        ("forked", [chain_1, chain_2[_STEM:]], [0, _STEM]),
        ("unforked", [chain_1, chain_2[_STEM:]], [0, 0]),
    ):
        batch = _packed_batch(chains, padded_length=512)
        batch["gdn_forks"] = forks
        inputs = actor._get_model_inputs_args(batch)
        embeds = model.get_input_embeddings()(inputs.pop("input_ids")).detach().requires_grad_()
        model.zero_grad(set_to_none=True)
        logits = model(inputs_embeds=embeds, **inputs).logits[0, :-1].float()
        logprobs = torch.log_softmax(logits, dim=-1).gather(-1, batch["tokens"][0, 1:, None])[:, 0]
        lp_1, lp_2 = _per_document(logprobs, batch, len(chains))
        lp_2 = lp_2[_STEM:] if name == "whole" else lp_2
        (-(lp_1.sum() + lp_2.sum())).backward()
        arms[name] = (lp_1.detach(), lp_2.detach(), embeds.grad[0].float())

    whole_lp_1, whole_lp_2, whole = arms["whole"]
    start_2 = chain_1.numel()  # where chain 2 starts in every arm's row
    stem_reference = whole[:_STEM] + whole[start_2 : start_2 + _STEM]
    tail_reference = whole[start_2 + _STEM : start_2 + chain_2.numel()]
    # chain 1 comes first in every arm and nothing forks from its tail, so its gaps there are only rounding
    lp_tolerance = _tolerance((arms["forked"][0] - whole_lp_1).abs().max().item())
    grad_tolerance = _tolerance(_relative_l2(arms["forked"][2][_STEM:start_2], whole[_STEM:start_2]))
    gaps = {}
    for name in ("forked", "unforked"):
        _, lp_2, grad = arms[name]
        gaps[name] = {
            "chain 2 log-prob": (lp_2 - whole_lp_2).abs().max().item(),
            "chain 2 grad": _relative_l2(grad[start_2 : start_2 + chain_2.numel() - _STEM], tail_reference),
            "stem grad": _relative_l2(grad[:_STEM], stem_reference),
        }
    print(f"gaps to the chain packed whole {gaps}; log-prob tolerance {lp_tolerance}, grad tolerance {grad_tolerance}")
    tolerances = {"chain 2 log-prob": lp_tolerance, "chain 2 grad": grad_tolerance, "stem grad": grad_tolerance}
    checks = {
        **{f"forked {key} within tolerance": gaps["forked"][key] <= limit for key, limit in tolerances.items()},
        # the comparison detects a chain that starts from zeros
        **{
            f"unforked {key} off by the leak margin": gaps["unforked"][key] >= _LEAK_MARGIN * limit
            for key, limit in tolerances.items()
        },
    }
    print(f"checks {checks}")
    assert all(checks.values()), checks


def test_building_packing_kwargs_never_syncs_the_device():
    """A host-device sync on every micro-batch from sizing `seq_idx` with a device-side length."""
    actor = object.__new__(FSDPTrainRayActor)
    actor.args = _backend_args()
    actor.arch_adapter = resolve_arch_adapter(SimpleNamespace(model_type="qwen3_5"))
    docs = [_random_tokens(length, seed) for seed, length in enumerate((37, 64, 129))]
    batch = _packed_batch(docs, padded_length=256)

    previous_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        inputs = actor._get_model_inputs_args(batch)
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)

    expected_seq_idx = [doc for doc, length in enumerate((37, 64, 129, 26)) for _ in range(length)]
    assert inputs["seq_idx"].tolist() == [expected_seq_idx]
    assert inputs["cu_seq_lens_q"] is batch["cu_seqlens"] and inputs["max_length_q"] == 129


def test_building_attention_boundaries_never_syncs_the_device():
    """Stock HF attention gets the pad tail as 1-token segments, built on the device from host lengths."""
    actor = object.__new__(FSDPTrainRayActor)
    actor.args = _backend_args()
    actor.arch_adapter = resolve_arch_adapter(SimpleNamespace(model_type="qwen3"))
    docs = [_random_tokens(length, seed) for seed, length in enumerate((37, 64, 129))]
    batch = _packed_batch(docs, padded_length=256)

    previous_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        inputs = actor._get_model_inputs_args(batch)
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)

    assert inputs["cu_seq_lens_q"].tolist() == [0, 37, 101, 230, *range(231, 257)]
    assert inputs["max_length_q"] == 129


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
