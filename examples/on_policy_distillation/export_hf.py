"""The trained student as the complete G1 checkpoint it started from: the FSDP checkpoint's language tensors fill the
origin's ``model-language.safetensors`` under its names, shapes and dtypes, and every other file, the vision tower and
the NEXTN draft included, is the origin's, as the origin's own export was assembled. ``tools/convert_fsdp_to_hf.py``
builds ``AutoModelForCausalLM`` instead, whose names the trainer's ``AutoModelForImageTextToText`` checkpoint misses.

    python -m examples.on_policy_distillation.export_hf --checkpoint <save>/iter_0000004 --origin <@708> --output <dir>
"""

import argparse
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from miles.backends.fsdp_utils.checkpoint import _read_checkpoint_metadata
from tools.convert_fsdp_to_hf import _detect_model_dir, _load_fsdp_state_dict, copy_assets

LANGUAGE, OTHER, INDEX = "model-language.safetensors", "model-other.safetensors", "model.safetensors.index.json"
EMBEDDING = "model.language_model.embed_tokens.weight"


def export(checkpoint: str, origin: str, output: str) -> dict:
    model_dir = _detect_model_dir(checkpoint)
    state = _load_fsdp_state_dict(model_dir)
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
    language, changed, largest = {}, 0, None
    with safe_open(os.path.join(origin, LANGUAGE), "pt") as base:
        for name in base.keys():
            start, tensor = base.get_tensor(name), trained.pop(name, None)
            if tensor is None or tensor.shape != start.shape:
                shape = None if tensor is None else list(tensor.shape)
                raise ValueError(f"The checkpoint lacks {name} of shape {list(start.shape)}: {shape}")
            language[name] = tensor.to(start.dtype).contiguous()
            # how far training moved the student, as its stored dtypes show it
            if not torch.equal(language[name], start):
                delta = (language[name].float() - start.float()).abs()
                difference = delta.max().item()
                if not math.isfinite(difference):
                    raise ValueError(f"The checkpoint's {name} is not finite as {start.dtype}")
                changed += 1
                if largest is None or difference > largest["max_abs_diff"]:
                    at = delta.argmax()
                    largest = {
                        "tensor": name,
                        "coordinate": [int(i) for i in torch.unravel_index(at, delta.shape)],
                        "checkpoint_value": tensor.flatten()[at].item(),
                        "export_value": language[name].flatten()[at].item(),
                        "origin_value": start.flatten()[at].item(),
                        "max_abs_diff": difference,
                    }
        metadata = base.metadata()
    # what else the trainer holds, the vision tower, is the origin's in the export; how far the trainer moved it is
    # reported, None where a tensor's shape or values leave that undetermined
    moved = 0.0
    with safe_open(os.path.join(origin, OTHER), "pt") as other:
        for key in trained.keys() & other.keys():
            tensor, start = trained.pop(key), other.get_tensor(key)
            difference = math.nan
            if tensor.shape == start.shape:
                difference = (tensor.float() - start.float()).abs().max().item()
            moved = max(moved, difference) if moved is not None and math.isfinite(difference) else None
    if trained:
        raise ValueError(f"The origin has no place for {len(trained)} trained tensors: {sorted(trained)[:5]}")

    # a complete export only appears under its name
    temporary = os.path.join(os.path.dirname(os.path.abspath(output)), f".{os.path.basename(output)}.{os.getpid()}")
    os.makedirs(temporary)
    save_file(language, os.path.join(temporary, LANGUAGE), metadata=metadata)
    copy_assets(origin, temporary)
    for name in (OTHER, INDEX):
        shutil.copy(os.path.join(origin, name), os.path.join(temporary, name))
    provenance = {
        "checkpoint": os.path.abspath(checkpoint),
        "origin": os.path.abspath(origin),
        "language_tensors": len(language),
        "checkpoint_meta": _read_checkpoint_metadata(Path(model_dir).parent / "meta.json"),
        "language_tensors_changed_vs_origin": changed,
        "largest_language_change": largest,
        "copied_from_origin": [OTHER, INDEX],
        "checkpoint_dtypes": dict(dtypes),
        "max_abs_update_of_copied_trained_tensors": moved,
    }
    with open(os.path.join(temporary, "export_provenance.json"), "w") as file:
        json.dump(provenance, file, indent=2)
    os.rename(temporary, output)
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="<save>/iter_<n> or its model directory")
    parser.add_argument("--origin", required=True, help="The HF checkpoint the student started from")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.origin, args.output), indent=2))
