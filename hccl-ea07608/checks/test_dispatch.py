# SPDX-License-Identifier: Apache-2.0
"""Additional CPU checks of NPU text reuse and NZ configuration routing."""

import json
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.models.minimax_h3.test_minimax_h3_image import _RELEASE_PDD
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3
from vllm_omni.platforms.npu.models import minimax_h3_image_kernels as kernels
from vllm_omni.quantization.component_config import ComponentQuantizationConfig


@pytest.mark.parametrize(
    "case,reuse,nz",
    [
        ("dp2", False, True),
        ("fp8_kv", False, True),
        ("bf16_kv_float", True, True),
        ("diffusers", False, True),
        ("fp16", False, False),
        ("empty", True, True),
        ("vae_quant", True, True),
        ("dit_quant", False, False),
        ("skip", False, True),
    ],
)
def test_dispatch(tmp_path, mocker, case, reuse, nz):
    release = {"partition": "image", "tasks": ["t2i"], "pdd_fused_heads": "heads"}
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "MiniMaxH3ImagePipeline", "_minimax_h3": release})
    )
    (tmp_path / "pdd_config.json").write_text(json.dumps(_RELEASE_PDD))
    cfg = OmniDiffusionConfig(
        model=str(tmp_path),
        dtype=torch.float16 if case == "fp16" else torch.bfloat16,
        diffusion_kv_cache_skip_steps="0" if case == "skip" else None,
        diffusion_kv_cache_dtype={"fp8_kv": "fp8", "bf16_kv_float": "float"}.get(case),
    )
    if case == "dp2":
        cfg.parallel_config.data_parallel_size = 2
    if case == "empty":
        cfg.quantization_config = {}
    if case in ("vae_quant", "dit_quant"):
        cfg.quantization_config = ComponentQuantizationConfig(
            {"vae" if case == "vae_quant" else "transformer": mocker.Mock()}
        )
    mocker.patch.object(
        h3, "get_local_device", return_value=SimpleNamespace(type="npu")
    )
    mocker.patch.object(h3, "_dit_rank_world", return_value=(None, 0, 1))
    mocker.patch.object(h3, "set_torch_threads_for_runtime")
    for name in (
        "_resolve_model_root",
        "_resolve_text_encoder_root",
        "_build_text_encoder_group",
    ):
        mocker.patch.object(h3.MiniMaxH3ImagePipeline, name, return_value=tmp_path)
    mocker.patch.object(h3.MiniMaxH3ImagePipeline, "setup_diffusion_pipeline_profiler")
    for name in (
        "Qwen2TokenizerFast",
        "Qwen3VLProcessor",
        "MiniMaxH3Qwen3VLEncoder",
        "MiniMaxH3ImageVAE",
    ):
        mocker.patch.object(h3, name)
    dit = mocker.patch.object(h3, "MiniMaxH3DiTModel")
    dit.return_value.arch.audio_enabled = False
    dit.return_value._diffusers_weights = case == "diffusers"
    dit.return_value.independently_managed_offload_paths.return_value = ()
    dit.return_value.adaln_cache.online_checkpoint = False
    prepare = mocker.patch.object(kernels, "prepare_image_dit_weights")
    pipeline = h3.MiniMaxH3ImagePipeline(od_config=cfg)
    pipeline.post_load_weights()
    assert pipeline._reuse_refined_text is reuse
    assert prepare.called is nz
    assert (dit.call_args.kwargs["quant_config"] is None) == (case != "dit_quant")
    cfg.additional_config = {"minimax_h3_reuse_refined_text": True}
    if not reuse and case != "skip":
        with pytest.raises(ValueError, match="Text reuse requires"):
            h3.MiniMaxH3ImagePipeline(od_config=cfg)
    else:
        assert h3.MiniMaxH3ImagePipeline(od_config=cfg)._reuse_refined_text is reuse
