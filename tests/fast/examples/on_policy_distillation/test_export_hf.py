"""``export_hf`` on a small DCP checkpoint written as ``checkpoint.py::save`` writes it, against an origin laid out
like @708: a BF16 embedding and an F32 ``A_log`` in ``model-language.safetensors``, the vision tower and the NEXTN
draft in ``model-other.safetensors``."""

import json
import math

import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file

from examples.on_policy_distillation.export_hf import EMBEDDING, export
from miles.backends.fsdp_utils.checkpoint import _write_checkpoint_metadata

A_LOG = "model.language_model.layers.0.linear_attn.A_log"
VISION = "model.visual.patch_embed.proj.weight"
DRAFT = "mtp.fc.weight"


def _origin(path):
    path.mkdir()
    language = {EMBEDDING: torch.arange(6.0).reshape(3, 2).to(torch.bfloat16), A_LOG: torch.tensor([0.5, -1.0])}
    save_file(language, path / "model-language.safetensors", metadata={"format": "pt"})
    other = {VISION: torch.ones(2, 2, dtype=torch.bfloat16), DRAFT: torch.zeros(2, 2, dtype=torch.bfloat16)}
    save_file(other, path / "model-other.safetensors", metadata={"format": "pt"})
    files = {
        **dict.fromkeys(language, "model-language.safetensors"),
        **dict.fromkeys(other, "model-other.safetensors"),
    }
    (path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": files}))
    (path / "config.json").write_text("{}")
    return path


def _checkpoint(path, a_log):
    """The trained FP32 state: one embedding coordinate moved by 0.3, a vision coordinate NaN."""
    embedding = torch.arange(6.0).reshape(3, 2)
    embedding[1, 0] += 0.3
    vision = torch.ones(2, 2)
    vision[0, 1] = math.nan
    model = {EMBEDDING: embedding, "lm_head.weight": embedding.clone(), A_LOG: a_log, VISION: vision}
    dcp.save({"model_state": {"model": model}}, checkpoint_id=str(path / "iter_0000004" / "model"))
    _write_checkpoint_metadata(path / "iter_0000004" / "meta.json", {"rollout_id": 3, "global_step": 4})
    return path / "iter_0000004"


def test_the_export_shows_a_moved_coordinate_and_no_update_for_a_copied_nan(tmp_path):
    origin = _origin(tmp_path / "origin")
    # This small A_log update is representable in FP32 and disappears in BF16.
    a_log = torch.tensor([0.5001, -1.0])
    provenance = export(_checkpoint(tmp_path, a_log), origin, tmp_path / "export")
    saved = load_file(tmp_path / "export" / "model-language.safetensors")
    expected = torch.arange(6.0).reshape(3, 2)
    expected[1, 0] += 0.3
    torch.testing.assert_close(saved[EMBEDDING], expected.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(saved[A_LOG], a_log, rtol=0, atol=0)

    assert provenance["checkpoint_meta"] == {"rollout_id": 3, "global_step": 4}
    assert provenance["language_tensors_changed_vs_origin"] == 2
    # 2.3 in the checkpoint, 2.296875 as BF16
    assert provenance["largest_language_change"] == {
        "tensor": EMBEDDING,
        "coordinate": [1, 0],
        "checkpoint_value": pytest.approx(2.3),
        "export_value": 2.296875,
        "origin_value": 2.0,
        "max_abs_diff": 0.296875,
    }
    # the NaN leaves the copied vision tower's update undetermined
    assert provenance["max_abs_update_of_copied_trained_tensors"] is None
    assert sorted(path.name for path in tmp_path.iterdir()) == ["export", "iter_0000004", "origin"]
    assert (tmp_path / "export" / "model-other.safetensors").read_bytes() == (
        origin / "model-other.safetensors"
    ).read_bytes()


def test_a_language_tensor_that_is_not_finite_fails_the_export(tmp_path):
    origin = _origin(tmp_path / "origin")
    with pytest.raises(ValueError, match="A_log is not finite"):
        export(_checkpoint(tmp_path, torch.tensor([0.5, math.nan])), origin, tmp_path / "export")
    assert not (tmp_path / "export").exists()
