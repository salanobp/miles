"""The trained student as the complete G1 checkpoint it started from: the FSDP checkpoint's language tensors fill the
origin's ``model-language.safetensors`` under its names, shapes and dtypes, and every other file, the vision tower and
the NEXTN draft included, is the origin's, as the origin's own export was assembled. ``tools/convert_fsdp_to_hf.py``
builds ``AutoModelForCausalLM`` instead, whose names the trainer's ``AutoModelForImageTextToText`` checkpoint misses.

    python -m examples.on_policy_distillation.export_hf --checkpoint <save>/iter_0000004 --origin <@708> --output <dir>
"""

import argparse
import json
import os
import shutil
from collections import Counter

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tools.convert_fsdp_to_hf import _detect_model_dir, _load_fsdp_state_dict, copy_assets

LANGUAGE = "model-language.safetensors"
INDEX = "model.safetensors.index.json"
EMBEDDING = "model.language_model.embed_tokens.weight"


def export(checkpoint: str, origin: str, output: str) -> dict:
    state = _load_fsdp_state_dict(_detect_model_dir(checkpoint))
    trained = {
        name.removeprefix("model_state.model."): tensor
        for name, tensor in state.items()
        if isinstance(tensor, torch.Tensor)
    }
    dtypes = Counter(str(tensor.dtype) for tensor in trained.values())
    # the origin ties the output head to the embedding and stores no lm_head
    head = trained.pop("lm_head.weight", None)
    if head is not None and not torch.equal(head, trained[EMBEDDING]):
        raise ValueError("The checkpoint's lm_head.weight differs from its embedding, which the origin ties")
    language, changed, largest = {}, 0, 0.0
    with safe_open(os.path.join(origin, LANGUAGE), "pt") as base:
        for name in base.keys():
            start, tensor = base.get_tensor(name), trained.pop(name, None)
            if tensor is None or tensor.shape != start.shape:
                shape = None if tensor is None else list(tensor.shape)
                raise ValueError(f"The checkpoint lacks {name} of shape {list(start.shape)}: {shape}")
            language[name] = tensor.to(start.dtype).contiguous()
            # how far training moved the student, as its stored dtypes show it
            if not torch.equal(language[name], start):
                changed += 1
                largest = max(largest, (language[name].float() - start.float()).abs().max().item())
        metadata = base.metadata()
    copied = sorted(
        name for name in os.listdir(origin) if name == INDEX or name.endswith(".safetensors") and name != LANGUAGE
    )
    # what else the trainer holds, the vision tower, is the origin's in the export; how far it moved is reported
    moved = 0.0
    for name in copied:
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(origin, name), "pt") as other:
            for key in trained.keys() & other.keys():
                difference = (trained.pop(key).float() - other.get_tensor(key).float()).abs().max().item()
                moved = max(moved, difference)
    if trained:
        raise ValueError(f"The origin has no place for {len(trained)} trained tensors: {sorted(trained)[:5]}")

    os.makedirs(output)
    save_file(language, os.path.join(output, LANGUAGE), metadata=metadata)
    copy_assets(origin, output)
    for name in copied:
        shutil.copy(os.path.join(origin, name), os.path.join(output, name))
    provenance = {
        "checkpoint": os.path.abspath(checkpoint),
        "origin": os.path.abspath(origin),
        "language_tensors": len(language),
        "language_tensors_changed_vs_origin": changed,
        "max_abs_diff_vs_origin": largest,
        "copied_from_origin": copied,
        "checkpoint_dtypes": dict(dtypes),
        "max_abs_update_of_copied_trained_tensors": moved,
    }
    with open(os.path.join(output, "export_provenance.json"), "w") as file:
        json.dump(provenance, file, indent=2)
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="<save>/iter_<n> or its model directory")
    parser.add_argument("--origin", required=True, help="The HF checkpoint the student started from")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.origin, args.output), indent=2))
