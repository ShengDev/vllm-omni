# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for LoopSync attention mass transfer and WorldKV integration."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm_omni.experimental.ar_diffusion.loopsync import (
    LoopSyncConfig,
    LoopSyncStats,
    loopsync_partitioned_attention,
)
from vllm_omni.experimental.ar_diffusion.worldkv import WorldKV, WorldKVConfig


def test_loopsync_exact_equivalence_when_no_transfer():
    torch.manual_seed(0)
    B, H, D = 1, 4, 32
    sink_tok, ret_tok, tail_tok, cur_tok = 8, 12, 16, 12
    q = torch.randn(B, cur_tok, H, D)
    k = torch.randn(B, sink_tok + ret_tok + tail_tok + cur_tok, H, D)
    v = torch.randn(B, sink_tok + ret_tok + tail_tok + cur_tok, H, D)
    scale = D**-0.5

    ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
    ).transpose(1, 2)

    cfg = LoopSyncConfig(enabled=True, tau=1.0, tau_a=0.03, pa_ceil=None, protect_first_frame=False)
    stats = LoopSyncStats()
    out = loopsync_partitioned_attention(
        q,
        k,
        v,
        sink_tokens=sink_tok,
        retrieved_tokens=ret_tok,
        tail_tokens=tail_tok,
        tokens_per_frame=4,
        softmax_scale=scale,
        config=cfg,
        stats=stats,
    )
    max_err = (out - ref).abs().max().item()
    assert max_err < 1e-5, f"Expected exact SDPA equivalence, got max_err={max_err}"
    assert stats.max_pR_drift < 1e-6


def test_loopsync_pr_invariance_and_pa_gating():
    torch.manual_seed(1)
    B, H, D = 1, 4, 32
    sink_tok, ret_tok, tail_tok, cur_tok = 4, 8, 12, 8
    q = torch.randn(B, cur_tok, H, D)
    # Construct kA aligned with q (so pA > tau_a) and kT also strongly aligned (recency bias)
    k_sink = torch.randn(B, sink_tok, H, D) * 0.5
    k_a = q[:, :ret_tok].clone() * 1.2
    k_t = torch.cat([q, q[:, :4]], dim=1) * 1.8
    k_cur = torch.randn(B, cur_tok, H, D) * 0.5
    k = torch.cat([k_sink, k_a, k_t, k_cur], dim=1)
    v = torch.randn_like(k)

    cfg = LoopSyncConfig(enabled=True, tau=0.02, tau_a=0.03, pa_ceil=0.6, protect_first_frame=True)
    stats = LoopSyncStats()
    out = loopsync_partitioned_attention(
        q,
        k,
        v,
        sink_tokens=sink_tok,
        retrieved_tokens=ret_tok,
        tail_tokens=tail_tok,
        tokens_per_frame=4,
        softmax_scale=D**-0.5,
        config=cfg,
        stats=stats,
    )
    assert out.shape == q.shape
    summary = stats.summary()
    assert summary["mean_pA_after"] > summary["mean_pA_before"] + 0.05
    assert summary["mean_pT_after"] < summary["mean_pT_before"] - 0.05
    assert abs(summary["mean_pR_after"] - summary["mean_pR_before"]) < 1e-6
    assert summary["max_pR_drift"] < 1e-6


def test_worldkv_loopsync_end_to_end_cpu():
    torch.manual_seed(42)
    cfg = WorldKVConfig.parse(
        {
            "window_frames": 12,
            "sink_frames": 3,
            "retrieval_frames": 3,
            "bank_bytes": 32 * 1024 * 1024,
            "loopsync": {
                "enabled": True,
                "tau": 0.02,
                "tau_a": 0.03,
                "pa_ceil": 0.5,
                "protect_first_frame": True,
                "earliest_first": True,
            },
        },
        window_frames=18,
        sink_frames=9,
        chunk_frames=3,
    )
    assert cfg is not None and cfg.loopsync is not None and cfg.loopsync.enabled
    mem = WorldKV(cfg, num_layers=2, tokens_per_frame=4)
    H, D = 2, 16
    s45 = 2.0**-0.5
    poses = [
        torch.eye(4),  # chunk 0 (frames 0..2, sink)
        torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),  # chunk 1 (+90 deg)
        torch.tensor([[0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),  # chunk 2 (-90 deg)
        torch.tensor([[s45, 0.0, -s45, 0.0], [0.0, 1.0, 0.0, 0.0], [s45, 0.0, s45, 0.0], [0.0, 0.0, 0.0, 1.0]]),  # chunk 3 (-45 deg)
        torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),  # chunk 4 (revisit +90 deg!)
    ]
    for ci, pose in enumerate(poses):
        mem.set_pose(pose)
        q = torch.randn(1, 12, H, D)
        k = torch.randn(1, 12, H, D)
        v = torch.randn(1, 12, H, D)
        with mem.forward(ci * 3, 3, commit=True):
            for layer in range(2):
                vk, vv = mem.assemble(layer, q, k, v)
                if mem.loopsync_active(layer):
                    out = mem.loopsync_attention(layer, q, vk, vv, softmax_scale=D**-0.5)
                    assert out.shape == q.shape
    assert mem.loopsync_stats.calls > 0, "Expected LoopSync to trigger on revisit chunk 3!"
    mem.close()




def test_hf_temporal_rope_shift_exact_and_band_isolated() -> None:
    from vllm_omni.experimental.ar_diffusion.loopsync import apply_hf_temporal_rope_shift

    torch.manual_seed(7)
    B, T, H, D = 1, 12, 4, 128
    t_dim = 44  # 22 temporal pairs
    hf_pairs = 11  # pairs 0..10
    k_base = torch.randn(B, T, H, D, dtype=torch.float32)

    def apply_full_temporal_rope(x: torch.Tensor, t_pos: int) -> torch.Tensor:
        freqs = 1.0 / torch.pow(10000.0, torch.arange(0, t_dim, 2, dtype=torch.float64) / t_dim)
        phase = float(t_pos) * freqs
        cos, sin = torch.cos(phase).view(1, 1, 1, -1), torch.sin(phase).view(1, 1, 1, -1)
        t_part = x[..., :t_dim].double().unflatten(-1, (-1, 2))
        rot = torch.stack(
            (t_part[..., 0] * cos - t_part[..., 1] * sin, t_part[..., 0] * sin + t_part[..., 1] * cos),
            dim=-1,
        ).flatten(-2).float()
        return torch.cat((rot, x[..., t_dim:]), dim=-1)

    k_t12 = apply_full_temporal_rope(k_base, 12)
    k_t36 = apply_full_temporal_rope(k_base, 36)
    k_shifted = apply_hf_temporal_rope_shift(k_t12, delta_t=24, hf_pairs=hf_pairs, temporal_dim=t_dim)

    hf_err = (k_shifted[..., : 2 * hf_pairs] - k_t36[..., : 2 * hf_pairs]).abs().max().item()
    assert hf_err < 1e-5, f"HF RoPE shift mismatch: {hf_err}"

    untouched_err = (k_shifted[..., 2 * hf_pairs :] - k_t12[..., 2 * hf_pairs :]).abs().max().item()
    assert untouched_err == 0.0, f"Untouched channels modified: {untouched_err}"
    print(f"HF-RoPE shift test passed: hf_err={hf_err:.2e}, untouched_err={untouched_err:.2e}")


if __name__ == "__main__":
    test_loopsync_exact_equivalence_when_no_transfer()
    test_loopsync_pr_invariance_and_pa_gating()
    test_worldkv_loopsync_end_to_end_cpu()
    test_hf_temporal_rope_shift_exact_and_band_isolated()
    print("ALL LOOPSYNC UNIT TESTS PASSED!")
