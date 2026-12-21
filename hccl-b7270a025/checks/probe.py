# SPDX-License-Identifier: Apache-2.0
"""Extra boundary checks for MiniMax H3 Image. Run with a single assigned Ascend device."""

from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from vllm_omni.diffusion.models.minimax_h3 import image_vae
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as pipe
from vllm_omni.platforms.npu.models import minimax_h3_image_kernels as kernels
from vllm_omni.platforms.npu.models.minimax_h3_image_vae import assemble_image_vae_tiles


def check_tiles():
    generator = torch.Generator().manual_seed(118)
    for dtype in (torch.bfloat16, torch.float32):
        for width, oy, ox in [
            (256, 0, 0),
            (256, 16, 32),
            (257, 16, 32),
            (384, 16, 32),
            (512, 16, 32),
            (256, -1, 32),
            (256, 256, 32),
            (256, 16, 257),
        ]:
            tiles = torch.randn(2, 2, 1, 3, 256, width, generator=generator).to("npu", dtype)
            rows = [list(row) for row in tiles]
            expected = image_vae._assemble_tiles(rows, [oy], [ox])
            with patch.object(image_vae, "_assemble_tiles", wraps=image_vae._assemble_tiles) as fallback:
                actual = assemble_image_vae_tiles(rows, [oy], [ox])
                assert fallback.called == (width > 256 or not 0 <= oy < 256 or not 0 <= ox < width)
            torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
            print("OK tile", dtype, width, oy, ox, "fallback" if fallback.called else "triton")


def check_formats():
    import torch_npu

    previous = kernels._internal_format_enabled()
    assert isinstance(previous, bool)
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.mlp = torch.nn.Module()
    block.attn.qkv_proj = torch.nn.Linear(128, 384, bias=False, device="npu", dtype=torch.bfloat16)
    block.attn.qkv_proj.base_layer = torch.nn.Identity()
    block.mlp.fc1 = torch.nn.Linear(128, 512, bias=False, device="cpu", dtype=torch.bfloat16)
    block.mlp.fc2 = torch.nn.Identity()
    blocks = torch.nn.ModuleList([block])
    with patch.object(torch_npu, "npu_format_cast", side_effect=AssertionError("unexpected cast")):
        kernels.prepare_image_dit_weights(blocks)
        del block.attn.qkv_proj.base_layer
        with patch.object(kernels, "_internal_format_enabled", return_value=None):
            kernels.prepare_image_dit_weights(blocks)
    assert kernels._internal_format_enabled() == previous
    print("OK NZ wrapper, CPU, missing weight and unknown setting")
    try:
        torch.npu.config.allow_internal_format = False
        assert kernels._internal_format_enabled() is False
        with patch.object(torch_npu, "npu_format_cast", side_effect=ValueError("probe")):
            try:
                kernels.prepare_image_dit_weights(blocks)
            except ValueError as exc:
                assert str(exc) == "probe"
            else:
                raise AssertionError("cast was skipped")
        assert kernels._internal_format_enabled() is False
        print("OK NZ restores disabled setting after failed cast")
    finally:
        torch.npu.config.allow_internal_format = previous


def check_edit():
    p = pipe.MiniMaxH3ImagePipeline.__new__(pipe.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(p)
    p.device = SimpleNamespace(type="npu")
    p._parse_request = lambda req: dict(
        canvas=(64, 64), references=[Image.new("RGB", (1024, 1024))], generator_device="cpu", seed=42, prompt="edit"
    )
    started, release, logged = Event(), Event(), Event()

    def text(*args):
        started.set()
        assert release.wait(15)
        raise ValueError("text failure")

    def vae(*args):
        assert started.wait(10)
        raise RuntimeError("VAE failure")

    def log(*args, **kwargs):
        if str(kwargs["exc_info"]) == "text failure":
            logged.set()

    p._prepare_text_inputs = text
    p._encode_references = vae
    with patch.object(pipe.logger, "error", side_effect=log):
        try:
            p.forward(None)
        except RuntimeError as exc:
            assert str(exc) == "VAE failure" and not logged.is_set()
        else:
            raise AssertionError("missing VAE error")
        finally:
            release.set()
        assert logged.wait(10)
    assert p._text_executor.submit(lambda: 42).result(timeout=5) == 42
    p._encode_references = lambda *args: []
    try:
        p.forward(None)
    except ValueError as exc:
        assert str(exc) == "text failure"
    else:
        raise AssertionError("missing text error")
    print("OK edit reports both failures, reuses worker and propagates text-only failure")


def check_multi_reference_lifetime():
    import weakref
    from contextlib import nullcontext

    p = pipe.MiniMaxH3ImagePipeline.__new__(pipe.MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(p)
    p.device = torch.device("npu:0")
    p._vae_group = None
    p._vae_cuda_graph = False
    p._resident_dit_layers_on_device = nullcontext
    p._parse_request = lambda req: dict(
        canvas=(64, 64),
        width=64,
        height=64,
        steps=6,
        output_type="pil",
        references=[Image.new("RGB", (1024, 1024)) for _ in range(2)],
        generator_device="cpu",
        seed=42,
        prompt="edit",
    )
    tracked = {}

    def prep(prompt, refs):
        assert len(refs) == 2
        pixels = torch.rand((2, 3, 1024, 1024))
        tracked["vision"] = weakref.ref(pixels)
        return (torch.ones(4), torch.ones(4), 4, {"pixels": pixels})

    def encode(prompt, refs, prepared=None):
        assert prepared[3]["pixels"] is tracked["vision"]()
        hidden = torch.empty((1024, 4096), device=p.device, dtype=torch.bfloat16)
        tracked["hidden"] = weakref.ref(hidden)
        return hidden, prepared[1]

    def denoise(**kwargs):
        assert tracked["vision"]() is None
        assert tracked["hidden"]() is kwargs["hidden"]
        return kwargs["target_noise"]

    def decode(latent, **kwargs):
        assert all(obj() is None for obj in tracked.values())
        return torch.zeros(1, 3, 64, 64)

    p._prepare_text_inputs = prep
    p._encode_references = lambda refs, grids, gen: [
        torch.zeros((h * w // 4, pipe._LATENT_CHANNELS * 4)) for h, w in grids
    ]
    p._encode_text = encode
    p._denoise = denoise
    p.vae = SimpleNamespace(decode_latent=decode)
    for _ in range(3):
        p.forward(None)
    print("OK two-reference edit releases CPU vision before denoising and BF16 NPU hidden before VAE decode")


if __name__ == "__main__":
    assert torch.npu.device_count() == 1
    check_tiles()
    check_formats()
    check_edit()
    check_multi_reference_lifetime()
    print("OK complete")
