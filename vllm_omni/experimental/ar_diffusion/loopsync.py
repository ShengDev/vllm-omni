# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Training-free LoopSync attention mass transfer for WorldKV interactive world models.

Implements exact O(L) p_R-invariant, p_A-gated attention mass transfer from
recent rolling-window tokens (T_recent) to pose-retrieved historical revisit
tokens (A_fov) using FlashAttention-2 logsumexp decomposition, while keeping
sink + current-chunk probability mass (p_R) strictly invariant.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LoopSyncConfig:
    """Configuration for training-free LoopSync attention mass transfer."""

    enabled: bool = False
    tau: float = 0.02
    tau_a: float = 0.03
    pa_ceil: float | None = 0.35
    protect_first_frame: bool = True
    earliest_first: bool = True
    max_camera_distance: float | None = None
    rope_realign: bool = False
    rope_hf_pairs: int = 11
    rope_temporal_dim: int | None = None
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError(f"loopsync.enabled must be a bool, got {self.enabled!r}")
        if not isinstance(self.tau, (int, float)) or isinstance(self.tau, bool) or not 0.0 <= self.tau <= 1.0:
            raise ValueError(f"loopsync.tau must be in [0, 1], got {self.tau!r}")
        if not isinstance(self.tau_a, (int, float)) or isinstance(self.tau_a, bool) or self.tau_a <= 0.0:
            raise ValueError(f"loopsync.tau_a must be > 0, got {self.tau_a!r}")
        if self.pa_ceil is not None and (
            not isinstance(self.pa_ceil, (int, float)) or isinstance(self.pa_ceil, bool) or not 0.0 < self.pa_ceil <= 1.0
        ):
            raise ValueError(f"loopsync.pa_ceil must be in (0, 1] or None, got {self.pa_ceil!r}")
        if type(self.protect_first_frame) is not bool:
            raise ValueError(f"loopsync.protect_first_frame must be a bool, got {self.protect_first_frame!r}")
        if type(self.earliest_first) is not bool:
            raise ValueError(f"loopsync.earliest_first must be a bool, got {self.earliest_first!r}")
        if self.max_camera_distance is not None and (
            not isinstance(self.max_camera_distance, (int, float))
            or isinstance(self.max_camera_distance, bool)
            or self.max_camera_distance <= 0.0
        ):
            raise ValueError(f"loopsync.max_camera_distance must be > 0 or None, got {self.max_camera_distance!r}")
        if type(self.rope_realign) is not bool:
            raise ValueError(f"loopsync.rope_realign must be a bool, got {self.rope_realign!r}")
        if type(self.rope_hf_pairs) is not int or self.rope_hf_pairs < 0:
            raise ValueError(f"loopsync.rope_hf_pairs must be a non-negative int, got {self.rope_hf_pairs!r}")
        if self.rope_temporal_dim is not None and (
            type(self.rope_temporal_dim) is not int
            or self.rope_temporal_dim <= 0
            or self.rope_temporal_dim % 2 != 0
        ):
            raise ValueError(
                f"loopsync.rope_temporal_dim must be a positive even int or None, got {self.rope_temporal_dim!r}"
            )
        if not isinstance(self.rope_theta, (int, float)) or isinstance(self.rope_theta, bool) or self.rope_theta <= 1.0:
            raise ValueError(f"loopsync.rope_theta must be > 1.0, got {self.rope_theta!r}")

    @classmethod
    def parse(cls, value: Mapping[str, object] | None) -> LoopSyncConfig | None:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ValueError(f"worldkv.loopsync must be a mapping, got {type(value).__name__}")
        allowed = {
            "enabled",
            "tau",
            "tau_a",
            "pa_ceil",
            "protect_first_frame",
            "earliest_first",
            "max_camera_distance",
            "rope_realign",
            "rope_hf_pairs",
            "rope_temporal_dim",
            "rope_theta",
        }
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"Unknown worldkv.loopsync keys: {', '.join(unknown)}")
        return cls(**value)  # type: ignore[arg-type]


@dataclass
class LoopSyncStats:
    """Running attention telemetry for LoopSync verification and profiling."""

    calls: int = 0
    sum_pA_before: float = 0.0
    sum_pA_after: float = 0.0
    sum_pT_before: float = 0.0
    sum_pT_after: float = 0.0
    sum_pR_before: float = 0.0
    sum_pR_after: float = 0.0
    sum_active_frac: float = 0.0
    max_pR_drift: float = 0.0

    def record(
        self,
        pA_before: torch.Tensor,
        pA_after: torch.Tensor,
        pT_before: torch.Tensor,
        pT_after: torch.Tensor,
        pR_before: torch.Tensor,
        pR_after: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> None:
        self.calls += 1
        self.sum_pA_before += float(pA_before.mean().item())
        self.sum_pA_after += float(pA_after.mean().item())
        self.sum_pT_before += float(pT_before.mean().item())
        self.sum_pT_after += float(pT_after.mean().item())
        self.sum_pR_before += float(pR_before.mean().item())
        self.sum_pR_after += float(pR_after.mean().item())
        self.sum_active_frac += float(active_mask.float().mean().item())
        drift = float((pR_after - pR_before).abs().max().item())
        if drift > self.max_pR_drift:
            self.max_pR_drift = drift

    def summary(self) -> dict[str, float | int]:
        n = max(1, self.calls)
        return {
            "calls": self.calls,
            "mean_pA_before": self.sum_pA_before / n,
            "mean_pA_after": self.sum_pA_after / n,
            "mean_pT_before": self.sum_pT_before / n,
            "mean_pT_after": self.sum_pT_after / n,
            "mean_pR_before": self.sum_pR_before / n,
            "mean_pR_after": self.sum_pR_after / n,
            "active_token_frac": self.sum_active_frac / n,
            "max_pR_drift": self.max_pR_drift,
        }


def _attn_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute attention output and exact per-query logsumexp.

    Inputs have shape ``[B, H, Sq, D]`` and ``[B, H, Sk, D]``.
    Returns ``(out [B, H, Sq, D], lse [B, H, Sq])`` in float32 for exact
    partition recombination.
    """
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        with torch.amp.autocast("cuda", enabled=False):
            out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                0.0,
                False,
                False,
                scale=softmax_scale,
            )
        return out.float(), lse.float()

    # Exact float32 fallback for CPU tests or fp32 tensors.
    qf = q.float()
    kf = k.float()
    vf = v.float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * softmax_scale
    lse = torch.logsumexp(scores, dim=-1)
    weights = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(weights, vf)
    return out, lse


def loopsync_partitioned_attention(
    query: torch.Tensor,
    visible_key: torch.Tensor,
    visible_value: torch.Tensor,
    *,
    sink_tokens: int,
    retrieved_tokens: int,
    tail_tokens: int,
    tokens_per_frame: int,
    softmax_scale: float,
    config: LoopSyncConfig,
    stats: LoopSyncStats | None = None,
) -> torch.Tensor:
    """Exact O(L) p_R-invariant, p_A-gated LoopSync attention over WorldKV.

    ``visible_key`` / ``visible_value`` follow WorldKV's canonical layout:
        ``[sink | A_retrieved | T_recent | current_chunk]``
    where shapes are ``[B, S, H, D]`` (BSND layout).
    """
    orig_dtype = query.dtype
    qh = query.transpose(1, 2).contiguous()  # [B, H, Sq, D]
    kh = visible_key.transpose(1, 2).contiguous()  # [B, H, Sk, D]
    vh = visible_value.transpose(1, 2).contiguous()

    sq = qh.shape[2]
    protect_tokens = tokens_per_frame if (config.protect_first_frame and sq > tokens_per_frame) else 0

    parts_out: list[torch.Tensor] = []
    if protect_tokens > 0:
        out_head = F.scaled_dot_product_attention(
            qh[:, :, :protect_tokens, :],
            kh,
            vh,
            scale=softmax_scale,
        )
        parts_out.append(out_head)

    qh_tail = qh[:, :, protect_tokens:, :].contiguous()

    a_start = sink_tokens
    a_end = sink_tokens + retrieved_tokens
    t_start = a_end
    t_end = a_end + tail_tokens

    kA = kh[:, :, a_start:a_end, :].contiguous()
    vA = vh[:, :, a_start:a_end, :].contiguous()
    kT = kh[:, :, t_start:t_end, :].contiguous()
    vT = vh[:, :, t_start:t_end, :].contiguous()

    if sink_tokens > 0:
        kR = torch.cat((kh[:, :, :sink_tokens, :], kh[:, :, t_end:, :]), dim=2).contiguous()
        vR = torch.cat((vh[:, :, :sink_tokens, :], vh[:, :, t_end:, :]), dim=2).contiguous()
    else:
        kR = kh[:, :, t_end:, :].contiguous()
        vR = vh[:, :, t_end:, :].contiguous()

    oA, lA = _attn_with_lse(qh_tail, kA, vA, softmax_scale=softmax_scale)
    oT, lT = _attn_with_lse(qh_tail, kT, vT, softmax_scale=softmax_scale)
    oR, lR = _attn_with_lse(qh_tail, kR, vR, softmax_scale=softmax_scale)

    l_all = torch.logaddexp(lA, torch.logaddexp(lT, lR))
    pA = torch.exp(lA - l_all)
    pT = torch.exp(lT - l_all)
    pR = torch.exp(lR - l_all)

    # p_A-gated mass transfer strictly from T_recent -> A_retrieved (p_R invariant).
    tau = float(config.tau)
    tau_a = float(config.tau_a)
    w = (pA * pA) / (pA * pA + tau_a * tau_a)
    active_mask = pT > tau
    pT_tgt = torch.where(active_mask, (1.0 - w) * pT + w * tau, pT)
    delta = pT - pT_tgt
    pA_tgt = pA + delta

    if config.pa_ceil is not None:
        ceil_val = float(config.pa_ceil)
        # Never reduce pA below its natural probability; cap only the transferred boost.
        pA_cap = torch.maximum(pA, torch.full_like(pA, ceil_val))
        pA_tgt = torch.minimum(pA_tgt, pA_cap)
        actual_delta = pA_tgt - pA
        pT_tgt = pT - actual_delta

    # pR is strictly untouched -> pA_tgt + pT_tgt + pR == 1.0 identically.
    out_tail = (
        pA_tgt.unsqueeze(-1) * oA
        + pT_tgt.unsqueeze(-1) * oT
        + pR.unsqueeze(-1) * oR
    ).to(dtype=orig_dtype)

    if stats is not None:
        stats.record(pA, pA_tgt, pT, pT_tgt, pR, pR, active_mask)

    parts_out.append(out_tail)
    out_full = torch.cat(parts_out, dim=2) if len(parts_out) > 1 else parts_out[0]
    return out_full.transpose(1, 2).contiguous()


def apply_hf_temporal_rope_shift(
    key: torch.Tensor,
    delta_t: int,
    *,
    hf_pairs: int = 11,
    temporal_dim: int | None = None,
    theta: float = 10000.0,
) -> torch.Tensor:
    """Rotate only high-frequency temporal RoPE pairs of retrieved keys by delta_t.

    Matches Wan / LingBot-World 3D RoPE layout where temporal rotary pairs occupy
    the leading ``temporal_dim`` channels (interleaved even/odd complex pairs,
    default ``head_dim - 2 * (head_dim // 3) = 44`` i.e. 22 pairs for D=128).
    Low-frequency temporal pairs (``hf_pairs..temporal_dim//2 - 1``) and all
    spatial (H, W) channels remain bit-for-bit untouched to preserve global
    temporal identity while eliminating high-frequency phase decay on revisits.
    """
    if delta_t == 0 or hf_pairs <= 0:
        return key
    head_dim = key.shape[-1]
    t_dim = temporal_dim if temporal_dim is not None else (head_dim - 2 * (head_dim // 3))
    t_dim = (t_dim // 2) * 2
    n_pairs = min(hf_pairs, t_dim // 2)
    if n_pairs <= 0:
        return key

    split_ch = 2 * n_pairs
    with torch.autocast(key.device.type, enabled=False):
        pair_idx = torch.arange(0, split_ch, 2, device=key.device, dtype=torch.float64)
        freqs = 1.0 / torch.pow(float(theta), pair_idx / float(t_dim))
        phase = float(delta_t) * freqs
        cos = torch.cos(phase).view(1, 1, 1, n_pairs)
        sin = torch.sin(phase).view(1, 1, 1, n_pairs)

        hf_slice = key[..., :split_ch].to(torch.float64).unflatten(-1, (n_pairs, 2))
        even = hf_slice[..., 0]
        odd = hf_slice[..., 1]
        rot_even = even * cos - odd * sin
        rot_odd = even * sin + odd * cos
        rot_hf = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2).to(dtype=key.dtype)

    if split_ch == head_dim:
        return rot_hf
    return torch.cat((rot_hf, key[..., split_ch:]), dim=-1)
