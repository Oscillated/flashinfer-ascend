"""MLA Prolog, natural three-launch form.

The three MXFP8 GEMMs run as one CATLASS kernel, launched three times.
RMSNorm, MX quant, RoPE, the BF16 head projection and the 656-byte cache
pack still follow ``reference.py`` on device. Those steps move into AIV
kernels after this GEMM path matches the oracle.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import torch

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack

_GROUP = 32
_TM = 128
_TN = 128
_TK = 128
_COMPILED = {}


@dataclass(frozen=True)
class _Tile:
    tm: tla.Constexpr[int] = _TM
    tn: tla.Constexpr[int] = _TN
    tk: tla.Constexpr[int] = _TK


@tla.kernel
def mx_gemm_kernel(
    gm_a: tla.Tensor,
    gm_b: tla.Tensor,
    gm_sa: tla.Tensor,
    gm_sb: tla.Tensor,
    gm_c: tla.Tensor,
    _tiling: tla.Constexpr[_Tile],
) -> None:
    """C = MXFP8(A @ B). Scale A is (M, K/32), scale B is (K/32, N)."""
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    zero = 0
    one = 1
    tm = _tiling.tm
    tn = _tiling.tn
    tk = _tiling.tk
    sk = (tk // _GROUP + 1) // 2 * 2
    rows = gm_a.origin_shape[0]
    cols = gm_b.origin_shape[1]
    grid_m = (rows + tm - 1) // tm
    grid_n = (cols + tn - 1) // tn
    blocks = grid_m * grid_n
    k_tiles = (gm_a.origin_shape[1] + tk - 1) // tk

    l1a = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(tm * sk, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb = tla.allocate(sk * tn, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(tm * tk, dtype_a, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(tk * tn, dtype_b, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(tm * tn, tla.Float32, tla.AddressSpace.l0c, 1024)

    ab_ready = tla.flag("ab_ready", tla.pipes.MTE2, tla.pipes.MTE1)
    l0_ready = tla.flag("l0_ready", tla.pipes.MTE1, tla.pipes.CUBE)
    l1_avail = tla.flag("l1_avail", tla.pipes.MTE1, tla.pipes.MTE2)
    l0_avail = tla.flag("l0_avail", tla.pipes.CUBE, tla.pipes.MTE1)

    with tla.cube():
        for block in tla.range(tla.arch.block_idx(), blocks, tla.arch.block_num()):
            block_row = block // grid_n
            block_col = block % grid_n
            gm_c_t = tla.tile_view(gm_c, tla.make_shape(tm, tn), tla.make_coord(block_row, block_col))
            acc = tla.make_tensor_like(l0c, gm_c_t)
            tla.set_flag(l1_avail)
            tla.set_flag(l0_avail)
            for kk in tla.range(zero, k_tiles, one):
                gm_a_t = tla.tile_view(gm_a, tla.make_shape(tm, tk), tla.make_coord(block_row, kk))
                gm_b_t = tla.tile_view(gm_b, tla.make_shape(tk, tn), tla.make_coord(kk, block_col))
                gm_sa_t = tla.tile_view(gm_sa, tla.make_shape(tm, sk), tla.make_coord(block_row, kk))
                gm_sb_t = tla.tile_view(gm_sb, tla.make_shape(sk, tn), tla.make_coord(kk, block_col))
                m_valid = gm_a_t.origin_shape[0]
                n_valid = gm_b_t.origin_shape[1]
                k_valid = gm_a_t.origin_shape[1]
                k_l0 = (k_valid + 63) // 64 * 64
                a_tag = tla.arch.zN if gm_a_t.layout_tag in ("RowMajor", "zN") else tla.arch.nZ
                b_tag = tla.arch.nZ if gm_b_t.layout_tag in ("ColumnMajor", "nZ") else tla.arch.zN
                t_l1a = tla.make_tensor(l1a, tla.make_layout_with_tag((m_valid, k_l0), dtype_a, a_tag))
                t_l1b = tla.make_tensor(l1b, tla.make_layout_with_tag((k_l0, n_valid), dtype_b, b_tag))
                t_l1sa = tla.make_tensor_like(l1sa, gm_sa_t, tla.arch.zZMxScale)
                t_l1sb = tla.make_tensor_like(l1sb, gm_sb_t, tla.arch.nNMxScale)
                tla.wait_flag(l1_avail)
                tla.copy(tla.tile_view(t_l1a, tla.make_shape(m_valid, k_valid), tla.make_coord(0, 0)), gm_a_t)
                tla.copy(tla.tile_view(t_l1b, tla.make_shape(k_valid, n_valid), tla.make_coord(0, 0)), gm_b_t)
                tla.copy(t_l1sa, gm_sa_t)
                tla.copy(t_l1sb, gm_sb_t)
                pad_a = tla.get_tile(t_l1a, tla.make_coord(0, k_valid), tla.make_shape(m_valid, k_l0 - k_valid))
                pad_b = tla.get_tile(t_l1b, tla.make_coord(k_valid, 0), tla.make_shape(k_l0 - k_valid, n_valid))
                pad_a.fill(0)
                pad_b.fill(0)
                tla.set_flag(ab_ready)
                tla.wait_flag(ab_ready)
                t_l0a = tla.make_tensor_like(l0a, t_l1a, tla.arch.zN)
                t_l0b = tla.make_tensor_like(l0b, t_l1b, tla.arch.nZ)
                tla.wait_flag(l0_avail)
                tla.copy(t_l0a, t_l1a, scale=t_l1sa)
                tla.copy(t_l0b, t_l1b, scale=t_l1sb)
                tla.set_flag(l1_avail)
                tla.set_flag(l0_ready)
                tla.wait_flag(l0_ready)
                tla.mmad_mx(
                    acc,
                    t_l0a,
                    t_l0b,
                    init_c=(kk == 0),
                    unit_flag=0b11 if kk == k_tiles - 1 else 0b10,
                )
                tla.set_flag(l0_avail)
            tla.wait_flag(l1_avail)
            tla.wait_flag(l0_avail)
            tla.copy(gm_c_t, acc, tla.params.CopyL0C2DstParams(unit_flag=0b11))


def _rmsnorm_kernel(values, gamma, eps):
    """Row RMSNorm from the downloaded CATLASS sample. Input and gamma are cast to fp32."""
    path = (
        Path(__file__).resolve().parents[1]
        / ".catlass-python/references/catlass/examples/python/tla_dsl/experimental/kernel/vec/rmsnorm"
    )
    import sys

    folder = str(path)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from rmsnorm import run as rmsnorm_run

    # The sample launches on a cached ACL stream. A sliced GEMM result is not
    # contiguous, and its copy is still queued when the cached launch runs.
    # Materialise both tensors and wait, or the KV rows come back non-finite.
    values = values.float().contiguous()
    gamma = gamma.float().contiguous()
    torch.npu.synchronize()
    out = rmsnorm_run(values, weight=gamma, eps=float(eps))
    torch.npu.synchronize()
    return out


def _oracle():
    path = Path(__file__).resolve().parents[1] / "reference.py"
    spec = importlib.util.spec_from_file_location("mla_prolog_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bind_fp8(buf):
    return from_dlpack(
        buf.contiguous().view(torch.uint8),
        layout_tag=tla.arch.RowMajor,
        element_type=tla.Float8E4M3FN,
    ).mark_layout_dynamic()


def _pad_even_groups(bits, axis):
    groups = bits.shape[axis]
    padded = (groups + 1) // 2 * 2
    if padded == groups:
        return bits
    extra = padded - groups
    # F.pad order is (left, right, top, bottom). Byte 127 is the E8M0 code for 1.0.
    pad = (0, extra, 0, 0) if axis == 1 else (0, 0, 0, extra)
    return torch.nn.functional.pad(bits, pad, value=127)


def _bind_scale_a(scale):
    # Row-major A uses RowMajorMxScaleA. That route does not interleave groups.
    bits = _pad_even_groups(scale.detach().view(torch.uint8).cpu().contiguous(), 1)
    bits = bits.to(scale.device)
    return from_dlpack(
        bits,
        layout_tag=tla.arch.RowMajorMxScaleA,
        origin_shape=(int(bits.shape[0]), int(bits.shape[1])),
        element_type=tla.Float8E8M0,
    ).mark_layout_dynamic()


def _bind_scale_b(scale_nk):
    # Public weight scales are (N, K/32). Row-major B reads (K/32, N), and
    # RowMajorMxScaleB moves e8m0 in 16-bit units, so two groups of one column
    # must sit in one unit.
    bits = scale_nk.detach().view(torch.uint8).cpu().transpose(0, 1).contiguous()
    bits = _pad_even_groups(bits, 0)
    groups, cols = bits.shape
    bits = (
        bits.view(groups // 2, 2, cols)
        .permute(0, 2, 1)
        .contiguous()
        .reshape(groups, cols)
    )
    bits = bits.to(scale_nk.device)
    return from_dlpack(
        bits,
        layout_tag=tla.arch.RowMajorMxScaleB,
        origin_shape=(int(groups), int(cols)),
        element_type=tla.Float8E8M0,
    ).mark_layout_dynamic()


def _bind_f32(buf):
    return from_dlpack(buf.contiguous(), layout_tag=tla.arch.RowMajor).mark_layout_dynamic()


def _cube_count(device):
    index = device.index if device.index is not None else torch.npu.current_device()
    return max(1, int(torch.npu.get_device_properties(index).cube_core_num))


def _mx(left, right, scale_left, scale_right):
    rows, width = left.shape
    cols = right.shape[1]
    out = torch.empty((rows, cols), dtype=torch.float32, device=left.device)
    if rows == 0:
        return out
    a_t = _bind_fp8(left)
    b_t = _bind_fp8(right)
    sa_t = _bind_scale_a(scale_left)
    sb_t = _bind_scale_b(scale_right)
    c_t = _bind_f32(out)
    key = (rows, cols, width)
    artifact = _COMPILED.get(key)
    if artifact is None:
        artifact = tla.compile(
            mx_gemm_kernel,
            a_t,
            b_t,
            sa_t,
            sb_t,
            c_t,
            _Tile(),
            options="--npu-arch 3510",
        )
        _COMPILED[key] = artifact
    artifact(
        a_t,
        b_t,
        sa_t,
        sb_t,
        c_t,
        block_num=min(
            _cube_count(left.device),
            ((rows + _TM - 1) // _TM) * ((cols + _TN - 1) // _TN),
        ),
    )
    # The launch is not ordered against the next PyTorch op until the epilogue
    # is in the same kernel. Synchronize so RMSNorm reads a finished GEMM.
    torch.npu.synchronize()
    return out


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
    oracle = _oracle()
    hidden = token_x.shape[1]
    low_rank = int(gamma_cq.shape[0])
    heads, head_dim, _ = weight_uk.shape
    weight_dq = oracle._as_kn(weight_dq, hidden, low_rank, weight_layout)
    weight_dkv_kr = oracle._as_kn(weight_dkv_kr, hidden, 512 + 64, weight_layout)
    weight_uq_qr = oracle._as_kn(weight_uq_qr, low_rank, int(heads) * (int(head_dim) + 64), weight_layout)

    projected = _mx(token_x, weight_dq, scale_x, scale_w_dq)
    normalized = _rmsnorm_kernel(projected, gamma_cq, eps_cq) * float(qc_qr_scale)
    query_norm, norm_scale = oracle._mx_quant(normalized)
    device = token_x.device
    if token_x.shape[0] == 0:
        if int(query_layout) == 1:
            query = torch.empty(0, int(heads), 576, dtype=torch.bfloat16, device=device)
            query_rope = torch.empty(0, dtype=torch.bfloat16, device=device)
        else:
            query = torch.empty(0, int(heads), 512, dtype=torch.bfloat16, device=device)
            query_rope = torch.empty(0, int(heads), 64, dtype=torch.bfloat16, device=device)
    else:
        lifted = _mx(query_norm, weight_uq_qr, norm_scale, scale_w_uq_qr)
        lifted = lifted.reshape(token_x.shape[0], int(heads), int(head_dim) + 64)
        qc = lifted[..., : int(head_dim)].to(torch.bfloat16)
        qr = oracle._rope_interleave_half(lifted[..., int(head_dim) :], rope_sin, rope_cos).to(torch.bfloat16)
        qn = torch.einsum("tnd,ndk->tnk", qc.float(), weight_uk.float()).to(torch.bfloat16)
        if int(query_layout) == 1:
            query = torch.cat((qn, qr), dim=-1)
            query_rope = torch.empty(0, dtype=torch.bfloat16, device=device)
        else:
            query, query_rope = qn, qr
    kv_projected = _mx(token_x, weight_dkv_kr, scale_x, scale_w_dkv_kr)
    updated = kv_cache.clone()
    if token_x.shape[0] != 0:
        kv = _rmsnorm_kernel(kv_projected[:, :512], gamma_ckv, eps_ckv) * float(kc_scale)
        quantized, scales = oracle._per_tile_quant(kv)
        rotated = oracle._rope_interleave_half(kv_projected[:, 512:], rope_sin, rope_cos).to(torch.bfloat16)
        packed = oracle._pack_cache_rows(quantized, rotated, scales)
        flat = updated.view(torch.uint8).view(-1, updated.shape[-1])
        valid = cache_index >= 0
        flat[cache_index[valid]] = packed.view(torch.uint8)[valid]
        updated = flat.view(torch.float8_e4m3fn).view_as(updated)
    empty = torch.empty(0, dtype=torch.float32, device=token_x.device)
    return query, query_rope, updated, kr_cache, empty, query_norm, norm_scale
