# SPDX-License-Identifier: Apache-2.0
"""Run from the PR checkout on one scheduler-allocated Ascend 910B1."""

import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
from vllm_omni.diffusion.models.minimax_h3.image_vae import _assemble_tiles, _split_tiles
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import minimax_h3_resize_image_output
from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import _MiniMaxH3ImageNPUSDPA
from vllm_omni.platforms.npu.models.minimax_h3_image_vae import assemble_image_vae_tiles

results = {}
generator = torch.Generator().manual_seed(42)


def compare(key, reference, optimized, repeat=5):
    times = {"reference": [], "candidate": []}
    for _ in range(3):
        a = reference()
        b = optimized()
    a, b = a.cpu(), b.cpu()
    assert a.shape == b.shape and a.dtype == b.dtype
    diff = (a.float() - b.float()).abs()
    for i in range(12):
        calls = [("reference", reference), ("candidate", optimized)]
        for label, func in calls[:: -1 if i % 2 else 1]:
            torch.npu.synchronize()
            t0 = time.perf_counter_ns()
            for _ in range(repeat):
                func()
            torch.npu.synchronize()
            times[label].append((time.perf_counter_ns() - t0) / (1e6 * repeat))
    results[key] = {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "equal": torch.equal(a, b),
        "max_abs_error": diff.max().item(),
        "repeats_per_sample": repeat,
        "samples_ms": times,
        "p50_ms": {name: statistics.median(data) for name, data in times.items()},
    }
    print(key, results[key]["p50_ms"], results[key]["max_abs_error"], flush=True)
    Path("micro.json").write_text(json.dumps(results, indent=2) + "\n")


@torch.inference_mode()
def main():
    assert torch.npu.device_count() == 1 and torch.npu.get_device_name(0).startswith("Ascend910B")
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = False
    keys = 4121
    q, k, v = torch.randn(3, 1, 4144, 14, 128, generator=generator).to("npu", torch.bfloat16)
    cu = torch.tensor([0, keys], dtype=torch.int32, device="npu")
    md = AttentionMetadata(packed_padding=PackedPaddingMetadata(keys, keys, cu, cu))
    a = SDPAImpl(14, 128, 128**-0.5)
    b = _MiniMaxH3ImageNPUSDPA(14, 128, 128**-0.5)
    compare("padded_sdpa", lambda: a.forward_npu(q, k, v, md), lambda: b.forward_npu(q, k, v, md))
    for h, w in ((2048, 2048), (3552, 4736)):
        ys, _, yo = _split_tiles(h, 256, 64)
        xs, _, xo = _split_tiles(w, 256, 64)
        tiles = torch.randn(len(ys), len(xs), 1, 3, 256, 256, generator=generator).to("npu", torch.bfloat16)
        rows = [list(row) for row in tiles]
        compare(
            f"bf16_tile_assembly_{w}x{h}",
            lambda: _assemble_tiles(rows, yo, xo),
            lambda: assemble_image_vae_tiles(rows, yo, xo),
            2,
        )
    pixels = torch.randint(0, 256, (1, 3, 2048, 2048), dtype=torch.uint8, generator=generator).to("npu")

    def resize(on_device):
        return minimax_h3_resize_image_output(pixels, 1024, 1024, resize_on_npu=on_device).cpu()

    compare("resize_rgb_2048_to_1024_including_host_copy", lambda: resize(False), lambda: resize(True), 2)


if __name__ == "__main__":
    main()
