"""Torch oracle for the profiling MXFP8 MLA Prolog path.

Mathematical definition used by both DCP and LTP. Weights are logical
(K, N) when weight_layout is 0, and FRACTAL_NZ (N/32, K/16, 16, 32) when
weight_layout is 1. query_layout 0 keeps nope and rope separate; 1
concatenates them on the last axis.
"""

from __future__ import annotations

import torch

FP8_MAX = 448.0
GROUP = 32
TILE = 128
HCKV = 512
DR = 64
BLOCK = 128


def run(
    token_x,
    weight_dq,
    weight_uq_qr,
    weight_uk,
    weight_dkv_kr,
    gamma_cq,
    gamma_ckv,
    rope_sin,
    rope_cos,
    kv_cache,
    kr_cache,
    cache_index,
    scale_x,
    scale_w_dq,
    scale_w_uq_qr,
    scale_w_dkv_kr,
    eps_cq,
    eps_ckv,
    qc_qr_scale,
    kc_scale,
    query_layout,
    weight_layout,
):
    """Return query, query_rope, kv_cache, kr_cache, dequant_scale_q_nope, query_norm, dequant_scale_q_norm."""
    device = token_x.device
    tokens, hidden = token_x.shape
    heads = int(weight_uk.shape[0])
    head_dim = int(weight_uk.shape[1])
    low_rank = int(gamma_cq.shape[0])
    layout = int(query_layout)
    weight_dq = _as_kn(weight_dq, hidden, low_rank, weight_layout)
    weight_dkv_kr = _as_kn(weight_dkv_kr, hidden, HCKV + DR, weight_layout)
    up_width = heads * (head_dim + DR)
    weight_uq_qr = _as_kn(weight_uq_qr, low_rank, up_width, weight_layout)

    query_norm, norm_scale, _compressed = _query_norm(
        token_x, weight_dq, scale_x, scale_w_dq, gamma_cq, float(eps_cq), float(qc_qr_scale)
    )
    query, query_rope = _query_up(
        query_norm,
        norm_scale,
        weight_uq_qr,
        scale_w_uq_qr,
        weight_uk,
        rope_sin,
        rope_cos,
        layout,
    )
    updated = _update_cache(
        token_x,
        weight_dkv_kr,
        scale_x,
        scale_w_dkv_kr,
        gamma_ckv,
        float(eps_ckv),
        float(kc_scale),
        rope_sin,
        rope_cos,
        kv_cache,
        cache_index,
    )
    empty_scale = torch.empty(0, dtype=torch.float32, device=device)
    return query, query_rope, updated, kr_cache, empty_scale, query_norm, norm_scale


def _query_norm(token_x, weight_dq, scale_x, scale_w_dq, gamma, eps, alpha):
    projected = _mx_gemm(token_x, weight_dq, scale_x, scale_w_dq)
    normalized = _rmsnorm(projected, gamma, eps) * alpha
    return _mx_quant(normalized) + (normalized,)


def _query_up(compressed, norm_scale, weight, scale_w, weight_uk, rope_sin, rope_cos, layout):
    tokens = compressed.shape[0]
    heads, head_dim, kv_dim = weight_uk.shape
    device = compressed.device
    if tokens == 0:
        nope_shape = (0, heads, kv_dim + DR) if layout == 1 else (0, heads, kv_dim)
        rope_shape = (0,) if layout == 1 else (0, heads, DR)
        return (
            torch.empty(nope_shape, dtype=torch.bfloat16, device=device),
            torch.empty(rope_shape, dtype=torch.bfloat16, device=device),
        )
    # MM3 consumes the MX-quantized c^Q that is also published as query_norm.
    up = _mx_gemm(compressed, weight, norm_scale, scale_w)
    up = up.reshape(tokens, heads, head_dim + DR)
    qc = up[..., :head_dim].to(torch.bfloat16)
    qr = _rope_interleave_half(up[..., head_dim:], rope_sin, rope_cos).to(torch.bfloat16)
    qn = torch.einsum("tnd,ndk->tnk", qc.float(), weight_uk.float()).to(torch.bfloat16)
    if layout == 1:
        return torch.cat((qn, qr), dim=-1), torch.empty(0, dtype=torch.bfloat16, device=device)
    return qn, qr


def _update_cache(
    token_x, weight, scale_x, scale_w, gamma, eps, alpha, rope_sin, rope_cos, kv_cache, cache_index
):
    updated = kv_cache.clone()
    tokens = token_x.shape[0]
    if tokens == 0:
        return updated
    projected = _mx_gemm(token_x, weight, scale_x, scale_w)
    kv = _rmsnorm(projected[:, :HCKV], gamma, eps) * alpha
    quantized, scales = _per_tile_quant(kv)
    rotated = _rope_interleave_half(projected[:, HCKV:], rope_sin, rope_cos).to(torch.bfloat16)
    packed = _pack_cache_rows(quantized, rotated, scales)
    flat = updated.view(torch.uint8).view(-1, updated.shape[-1])
    valid = cache_index >= 0
    flat[cache_index[valid]] = packed.view(torch.uint8)[valid]
    return flat.view(torch.float8_e4m3fn).view_as(updated)


def _mx_gemm(left, right, scale_left, scale_right):
    """MXFP8 matmul. left is (M, K), right is (K, N), scales are (M, K/32) and (N, K/32)."""
    rows, width = left.shape
    if rows == 0:
        return torch.empty(0, right.shape[1], dtype=torch.float32, device=left.device)
    left_fp = _repeat_scale(left.float(), _e8m0_float(scale_left), dim=1)
    right_fp = _repeat_scale(right.float(), _e8m0_float(scale_right).transpose(0, 1), dim=0)
    return left_fp @ right_fp


def _repeat_scale(values, scale, dim):
    return values * scale.repeat_interleave(GROUP, dim=dim)


def _e8m0_float(scale):
    # NPU has no aclnn cast for float8_e8m0fnu. The byte is an exponent with bias 127.
    bits = scale.view(torch.uint8).to(torch.float32)
    return torch.pow(torch.tensor(2.0, dtype=torch.float32, device=scale.device), bits - 127.0)


def _rmsnorm(values, gamma, eps):
    variance = values.float().square().mean(dim=-1, keepdim=True)
    return values.float() * torch.rsqrt(variance + eps) * gamma.float()


def _mx_quant(values):
    rows, width = values.shape
    if rows == 0:
        return (
            torch.empty(0, width, dtype=torch.float8_e4m3fn, device=values.device),
            torch.empty(0, width // GROUP, dtype=torch.float8_e8m0fnu, device=values.device),
        )
    grouped = values.reshape(rows, width // GROUP, GROUP)
    amax = grouped.abs().amax(dim=-1)
    positive = amax > 0
    exponent = torch.floor(torch.log2(torch.where(positive, amax, torch.ones_like(amax))))
    scale = torch.where(positive, torch.pow(2.0, exponent - 8), torch.zeros_like(amax))
    inverse = torch.where(positive, 1.0 / scale, torch.zeros_like(scale))
    quantized = torch.clamp(grouped * inverse.unsqueeze(-1), -FP8_MAX, FP8_MAX)
    positive_bits = torch.round(torch.log2(torch.where(positive, scale, torch.ones_like(scale)))) + 127.0
    encoded = torch.where(positive, positive_bits, torch.zeros_like(positive_bits)).to(torch.uint8)
    return (
        quantized.reshape(rows, width).to(torch.float8_e4m3fn),
        encoded.view(torch.float8_e8m0fnu),
    )


def _per_tile_quant(values):
    rows = values.shape[0]
    grouped = values.reshape(rows, HCKV // TILE, TILE)
    amax = torch.clamp(grouped.abs().amax(dim=-1), min=1.0e-4)
    scale = amax / FP8_MAX
    quantized = torch.clamp(grouped / scale.unsqueeze(-1), -FP8_MAX, FP8_MAX)
    return quantized.reshape(rows, HCKV).to(torch.float8_e4m3fn), scale


def _rope_interleave_half(values, rope_sin, rope_cos):
    """Pair even/odd channels, then store the two rotated halves contiguously."""
    even = values.float()[..., 0::2]
    odd = values.float()[..., 1::2]
    half = values.shape[-1] // 2
    cos = rope_cos.float()
    sin = rope_sin.float()
    while cos.ndim < even.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    lower = even * cos[..., :half] - odd * sin[..., :half]
    upper = even * sin[..., half:] + odd * cos[..., half:]
    return torch.cat((lower, upper), dim=-1)


def _pack_cache_rows(kv_fp8, kr_bf16, scales):
    rows = kv_fp8.shape[0]
    raw = torch.zeros(rows, HCKV + DR * 2 + (HCKV // TILE) * 4, dtype=torch.uint8, device=kv_fp8.device)
    raw[:, :HCKV] = kv_fp8.view(torch.uint8)
    raw[:, HCKV : HCKV + DR * 2] = kr_bf16.contiguous().view(torch.uint8).reshape(rows, DR * 2)
    raw[:, HCKV + DR * 2 :] = scales.contiguous().view(torch.uint8).reshape(rows, (HCKV // TILE) * 4)
    return raw.view(torch.float8_e4m3fn)


def _as_kn(weight, rows, cols, layout):
    if int(layout) == 0:
        return weight
    return weight.permute(1, 2, 0, 3).contiguous().reshape(rows, cols)
