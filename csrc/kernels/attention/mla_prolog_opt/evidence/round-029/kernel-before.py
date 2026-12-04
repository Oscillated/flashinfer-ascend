"""MLA Prolog as one MIX launch.

MM1 and MM2 have no data dependence, so one cube program runs them back to
back with no barrier. Every cube/vector edge uses ``tla.sync_all`` because the
next stage retile the work. Vector rows do RMSNorm, MX quant, RoPE, the cache
pack and the query layout. MM4 reads the BF16 Qc that the vector just stored.
"""

from __future__ import annotations

import weakref

import torch

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack

from mla_prolog_multi import _cube_count, _oracle, _pad_even_groups

_TM = 128
_TN = 128
_TK = 128
_THREADS = 128
_KV = 512
_KR = 64
_HALF = 32
_CACHE = 656
_COMPILED = {}
_WORK = {}
_BOUND = {}
_ORACLE_MOD = None
_PLAN = None


def _stamp(buf):
    """Identity of one tensor. A new object at a recycled address still misses."""
    return (id(buf), int(buf.data_ptr()), int(buf._version), tuple(int(v) for v in buf.shape), str(buf.dtype))


def _oracle_mod():
    """reference.py is pure functions. Loading it on every call costs ~0.2 ms."""
    global _ORACLE_MOD
    if _ORACLE_MOD is None:
        _ORACLE_MOD = _oracle()
    return _ORACLE_MOD


def _ws(name, shape, dtype, device):
    """Reuse one buffer per workspace. A shape change drops the previous buffer."""
    shape = tuple(int(v) for v in shape)
    buf = _WORK.get(name)
    if buf is None or tuple(buf.shape) != shape or buf.dtype != dtype or buf.device != device:
        if buf is not None:
            ptr = int(buf.data_ptr())
            for key in [key for key in _BOUND if key[1] == ptr]:
                del _BOUND[key]
        buf = torch.empty(shape, dtype=dtype, device=device)
        _WORK[name] = buf
    return buf


def _cached(buf, kind, builder):
    key = (kind, int(buf.data_ptr()), tuple(int(v) for v in buf.shape), str(buf.dtype))
    found = _BOUND.get(key)
    if found is None:
        found = builder()
        _BOUND[key] = found
    return found


def _static(buf, element_type=None, layout_tag=tla.arch.RowMajor, origin_shape=None):
    """Bind a concrete shape. SIMT refuses dynamically shaped memrefs."""
    kwargs = {"layout_tag": layout_tag}
    if element_type is not None:
        kwargs["element_type"] = element_type
    if origin_shape is not None:
        kwargs["origin_shape"] = origin_shape
    return from_dlpack(buf if buf.is_contiguous() else buf.contiguous(), **kwargs)


def _static_fp8(buf):
    buf = buf.contiguous()
    return _static(buf.view(torch.uint8), tla.Float8E4M3FN, origin_shape=tuple(buf.shape))


_SCALE = {}


def _prepare_scale_a(scale):
    # Even-group padding stays on the device. A CPU round trip dominated run().
    bits = scale.detach().view(torch.uint8)
    if bits.shape[1] % 2:
        bits = torch.nn.functional.pad(bits, (0, 1), value=127)
    return bits.contiguous()


def _prepare_scale_b(scale_nk):
    bits = scale_nk.detach().view(torch.uint8).transpose(0, 1).contiguous()
    if bits.shape[0] % 2:
        bits = torch.nn.functional.pad(bits, (0, 0, 0, 1), value=127)
    groups, cols = int(bits.shape[0]), int(bits.shape[1])
    return bits.view(groups // 2, 2, cols).permute(0, 2, 1).contiguous().reshape(groups, cols)


def _scale_binding(buf, kind, prepare):
    """Reuse one interleaved scale for this tensor object.

    A later call can reuse the same device address with a new tensor, so the
    key is the object plus _version, not the address.
    """
    key = (kind, id(buf))
    version = int(buf._version)
    found = _SCALE.get(key)
    if found is not None and found[0]() is buf and found[1] == version:
        return found[3]
    dead = [old for old, item in _SCALE.items() if item[0]() is None]
    for old in dead:
        del _SCALE[old]
    bits = prepare(buf)
    binding = _static(bits, tla.Float8E8M0, origin_shape=tuple(int(v) for v in bits.shape))
    _SCALE[key] = (weakref.ref(buf), version, bits, binding)
    return binding


def _bind_scale_inplace(scale):
    """Bind an E8M0 tensor in place. Scale A is not pair-interleaved."""
    bits = scale.view(torch.uint8)
    return _static(bits, tla.Float8E8M0, origin_shape=tuple(int(v) for v in scale.shape))


@tla.jit
def _mx_stage_load(gm_a, gm_b, gm_sa, gm_sb, l1a, l1b, l1sa, l1sb, block_row, block_col, kk, sk, ab_ready, l1_free):
    """GM to one L1 buffer. The matching math stage waits ``ab_ready``."""
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    gm_a_t = tla.tile_view(gm_a, tla.make_shape(_TM, 256), tla.make_coord(block_row, kk))
    gm_b_t = tla.tile_view(gm_b, tla.make_shape(256, _TN), tla.make_coord(kk, block_col))
    gm_sa_t = tla.tile_view(gm_sa, tla.make_shape(_TM, sk), tla.make_coord(block_row, kk))
    gm_sb_t = tla.tile_view(gm_sb, tla.make_shape(sk, _TN), tla.make_coord(kk, block_col))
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
    tla.wait_flag(l1_free)
    tla.copy(tla.tile_view(t_l1a, tla.make_shape(m_valid, k_valid), tla.make_coord(0, 0)), gm_a_t)
    tla.copy(tla.tile_view(t_l1b, tla.make_shape(k_valid, n_valid), tla.make_coord(0, 0)), gm_b_t)
    tla.copy(t_l1sa, gm_sa_t)
    tla.copy(t_l1sb, gm_sb_t)
    if k_l0 > k_valid:
        tla.get_tile(t_l1a, tla.make_coord(0, k_valid), tla.make_shape(m_valid, k_l0 - k_valid)).fill(0)
        tla.get_tile(t_l1b, tla.make_coord(k_valid, 0), tla.make_shape(k_l0 - k_valid, n_valid)).fill(0)
    tla.set_flag(ab_ready)


@tla.jit
def _mx_stage_math(gm_a, gm_b, gm_sa, gm_sb, l1a, l1b, l1sa, l1sb, l0a, l0b, acc, block_row, block_col, kk, k_tiles, sk, ab_ready, l1_free, l0_ready, l0_free):
    """L1 to L0 and one MX mmad. Releasing ``l1_free`` lets the other buffer load."""
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    gm_a_t = tla.tile_view(gm_a, tla.make_shape(_TM, 256), tla.make_coord(block_row, kk))
    gm_b_t = tla.tile_view(gm_b, tla.make_shape(256, _TN), tla.make_coord(kk, block_col))
    gm_sa_t = tla.tile_view(gm_sa, tla.make_shape(_TM, sk), tla.make_coord(block_row, kk))
    gm_sb_t = tla.tile_view(gm_sb, tla.make_shape(sk, _TN), tla.make_coord(kk, block_col))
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
    tla.wait_flag(ab_ready)
    t_l0a = tla.make_tensor_like(l0a, t_l1a, tla.arch.zN)
    t_l0b = tla.make_tensor_like(l0b, t_l1b, tla.arch.nZ)
    tla.wait_flag(l0_free)
    tla.copy(t_l0a, t_l1a, scale=t_l1sa)
    tla.copy(t_l0b, t_l1b, scale=t_l1sb)
    tla.set_flag(l1_free)
    tla.set_flag(l0_ready)
    tla.wait_flag(l0_ready)
    tla.mmad_mx(
        acc,
        t_l0a,
        t_l0b,
        init_c=(kk == 0),
        unit_flag=0b11 if kk == k_tiles - 1 else 0b10,
    )
    tla.set_flag(l0_free)


@tla.jit
def _mx_tiles(gm_a, gm_b, gm_sa, gm_sb, gm_c, l1a, l1b, l1sa, l1sb, l1a2, l1b2, l1sa2, l1sb2, l0a, l0b, l0c, flags):
    """One MXFP8 GEMM. Two L1 buffers let the next K tile load during L1 to L0."""
    ab0, ab1, l0_ready, l1_0, l1_1, l0_avail = flags
    sa_rows = gm_sa.origin_shape[0]
    sa_groups = gm_sa.origin_shape[1]
    sb_groups = gm_sb.origin_shape[0]
    sb_cols = gm_sb.origin_shape[1]
    zero = tla.arch.block_idx() - tla.arch.block_idx()
    gm_sa = tla.make_tensor(
        gm_sa.ptr,
        tla.make_layout(
            tla.make_shape((1, sa_rows), (2, sa_groups // 2)),
            tla.make_stride((zero, sa_groups), (1, 2)),
            origin_shape=tla.make_shape(sa_rows, sa_groups),
            layoutTag=tla.arch.RowMajorMxScaleA,
        ),
    )
    gm_sb = tla.make_tensor(
        gm_sb.ptr,
        tla.make_layout(
            tla.make_shape((2, sb_groups // 2), (1, sb_cols)),
            tla.make_stride((1, 2 * sb_cols), (zero, 2)),
            origin_shape=tla.make_shape(sb_groups, sb_cols),
            layoutTag=tla.arch.RowMajorMxScaleB,
        ),
    )
    dtype_a = gm_a.ptr.dtype
    dtype_b = gm_b.ptr.dtype
    rows = gm_a.origin_shape[0]
    cols = gm_b.origin_shape[1]
    grid_m = (rows + _TM - 1) // _TM
    grid_n = (cols + _TN - 1) // _TN
    blocks = grid_m * grid_n
    k_tiles = (gm_a.origin_shape[1] + 256 - 1) // 256
    sk = (256 // 32 + 1) // 2 * 2
    for block in tla.range(tla.arch.block_idx(), blocks, tla.arch.block_num()):
        block_row = block // grid_n
        block_col = block % grid_n
        gm_c_t = tla.tile_view(gm_c, tla.make_shape(_TM, _TN), tla.make_coord(block_row, block_col))
        acc = tla.make_tensor_like(l0c, gm_c_t)
        tla.set_flag(l1_0)
        tla.set_flag(l1_1)
        tla.set_flag(l0_avail)
        _mx_stage_load(
            gm_a, gm_b, gm_sa, gm_sb, l1a, l1b, l1sa, l1sb, block_row, block_col, zero, sk, ab0, l1_0
        )
        for kk in tla.range(0, k_tiles, 1):
            nxt = kk + 1
            if kk % 2 == 0:
                if nxt < k_tiles:
                    _mx_stage_load(
                        gm_a, gm_b, gm_sa, gm_sb, l1a2, l1b2, l1sa2, l1sb2, block_row, block_col, nxt, sk, ab1, l1_1
                    )
                _mx_stage_math(
                    gm_a, gm_b, gm_sa, gm_sb, l1a, l1b, l1sa, l1sb, l0a, l0b, acc,
                    block_row, block_col, kk, k_tiles, sk, ab0, l1_0, l0_ready, l0_avail,
                )
            else:
                if nxt < k_tiles:
                    _mx_stage_load(
                        gm_a, gm_b, gm_sa, gm_sb, l1a, l1b, l1sa, l1sb, block_row, block_col, nxt, sk, ab0, l1_0
                    )
                _mx_stage_math(
                    gm_a, gm_b, gm_sa, gm_sb, l1a2, l1b2, l1sa2, l1sb2, l0a, l0b, acc,
                    block_row, block_col, kk, k_tiles, sk, ab1, l1_1, l0_ready, l0_avail,
                )
        tla.wait_flag(l1_0)
        tla.wait_flag(l1_1)
        tla.wait_flag(l0_avail)
        tla.copy(gm_c_t, acc, tla.params.CopyL0C2DstParams(unit_flag=0b11))


@tla.jit
def _bf16_tiles(mm3, weight, qn, l1a, l1b, l0a, l0b, l0c, flags):
    """Batched BF16 GEMM. Qc is the leading columns of each head in BF16 MM3."""
    ab_ready, l0_ready, l1_avail, l0_avail = flags
    full_n = mm3.origin_shape[1]
    rows = mm3.origin_shape[0]
    weight_k = weight.origin_shape[0]
    n_dim = weight.origin_shape[1]
    head_dim = (_KR * weight_k) // (full_n - weight_k)
    heads = weight_k // head_dim
    span = head_dim + _KR
    dtype_a = mm3.ptr.dtype
    grid_m = (rows + _TM - 1) // _TM
    grid_n = (n_dim + _TN - 1) // _TN
    per_head = grid_m * grid_n
    total = heads * per_head
    for block in tla.range(tla.arch.block_idx(), total, tla.arch.block_num()):
        head = block // per_head
        inner = block - head * per_head
        block_row = inner // grid_n
        block_col = inner - block_row * grid_n
        gm_a = tla.make_tensor(
            mm3.ptr + head * span,
            tla.make_layout(
                tla.make_shape(rows, head_dim),
                tla.make_stride(full_n, 1),
                origin_shape=tla.make_shape(rows, head_dim),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        gm_b = tla.make_tensor(
            weight.ptr + head * head_dim * n_dim,
            tla.make_layout(
                tla.make_shape(head_dim, n_dim),
                tla.make_stride(n_dim, 1),
                origin_shape=tla.make_shape(head_dim, n_dim),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        gm_c = tla.make_tensor(
            qn.ptr + head * rows * n_dim,
            tla.make_layout(
                tla.make_shape(rows, n_dim),
                tla.make_stride(n_dim, 1),
                origin_shape=tla.make_shape(rows, n_dim),
                layoutTag=tla.arch.RowMajor,
            ),
        )
        k_tiles = (head_dim + _TK - 1) // _TK
        gm_c_t = tla.tile_view(gm_c, tla.make_shape(_TM, _TN), tla.make_coord(block_row, block_col))
        acc = tla.make_tensor_like(l0c, gm_c_t)
        tla.set_flag(l1_avail)
        tla.set_flag(l0_avail)
        for kk in tla.range(0, k_tiles, 1):
            gm_a_t = tla.tile_view(gm_a, tla.make_shape(_TM, _TK), tla.make_coord(block_row, kk))
            gm_b_t = tla.tile_view(gm_b, tla.make_shape(_TK, _TN), tla.make_coord(kk, block_col))
            m_valid = gm_a_t.origin_shape[0]
            n_valid = gm_b_t.origin_shape[1]
            k_valid = gm_a_t.origin_shape[1]
            k_l0 = (k_valid + 63) // 64 * 64
            t_l1a = tla.make_tensor(l1a, tla.make_layout_with_tag((m_valid, k_l0), dtype_a, tla.arch.zN))
            t_l1b = tla.make_tensor(l1b, tla.make_layout_with_tag((k_l0, n_valid), dtype_a, tla.arch.zN))
            tla.wait_flag(l1_avail)
            tla.copy(tla.tile_view(t_l1a, tla.make_shape(m_valid, k_valid), tla.make_coord(0, 0)), gm_a_t)
            tla.copy(tla.tile_view(t_l1b, tla.make_shape(k_valid, n_valid), tla.make_coord(0, 0)), gm_b_t)
            if k_l0 > k_valid:
                tla.get_tile(t_l1a, tla.make_coord(0, k_valid), tla.make_shape(m_valid, k_l0 - k_valid)).fill(0)
                tla.get_tile(t_l1b, tla.make_coord(k_valid, 0), tla.make_shape(k_l0 - k_valid, n_valid)).fill(0)
            tla.set_flag(ab_ready)
            tla.wait_flag(ab_ready)
            t_l0a = tla.make_tensor_like(l0a, t_l1a, tla.arch.zN)
            t_l0b = tla.make_tensor_like(l0b, t_l1b, tla.arch.nZ)
            tla.wait_flag(l0_avail)
            tla.copy(t_l0a, t_l1a)
            tla.copy(t_l0b, t_l1b)
            tla.set_flag(l1_avail)
            tla.set_flag(l0_ready)
            tla.wait_flag(l0_ready)
            tla.mmad(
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


@tla.jit
def _e4m3(val):
    """E4M3FN byte for a value already clamped to [-448, 448]."""
    sign_b = tla.Int32(0)
    ax = val
    if val < tla.Float32(0.0):
        sign_b = tla.Int32(128)
        ax = -val
    bits = ax.bitcast(tla.Int32)
    exp = bits // tla.Int32(8388608)
    frac = bits % tla.Int32(8388608)
    unbiased = exp - tla.Int32(127)
    outb = sign_b
    if exp > tla.Int32(0):
        if unbiased > tla.Int32(8):
            outb = sign_b + tla.Int32(126)
        elif unbiased < tla.Int32(-10):
            outb = sign_b
        elif unbiased == tla.Int32(-10):
            if frac > tla.Int32(0):
                outb = sign_b + tla.Int32(1)
        elif unbiased >= tla.Int32(-6):
            stored = unbiased + tla.Int32(7)
            mant = (frac // tla.Int32(1048576)) % tla.Int32(8)
            round_bit = (frac // tla.Int32(524288)) % tla.Int32(2)
            sticky = frac % tla.Int32(524288)
            round_up = tla.Int32(0)
            if round_bit == tla.Int32(1):
                if sticky > tla.Int32(0):
                    round_up = tla.Int32(1)
                if (mant % tla.Int32(2)) == tla.Int32(1):
                    round_up = tla.Int32(1)
            if round_up == tla.Int32(1):
                mant = mant + tla.Int32(1)
            if mant == tla.Int32(8):
                mant = tla.Int32(0)
                stored = stored + tla.Int32(1)
            saturated = tla.Int32(0)
            if stored > tla.Int32(15):
                saturated = tla.Int32(1)
            if stored == tla.Int32(15):
                if mant >= tla.Int32(7):
                    saturated = tla.Int32(1)
            if saturated == tla.Int32(1):
                outb = sign_b + tla.Int32(126)
            else:
                outb = sign_b + stored * tla.Int32(8) + mant
        else:
            sig = tla.Int32(8388608) + frac
            mant = tla.Int32(0)
            rem = tla.Int32(0)
            if unbiased == tla.Int32(-9):
                mant = sig // tla.Int32(8388608)
                rem = sig % tla.Int32(8388608)
            elif unbiased == tla.Int32(-8):
                mant = sig // tla.Int32(4194304)
                rem = sig % tla.Int32(4194304)
            else:
                mant = sig // tla.Int32(2097152)
                rem = sig % tla.Int32(2097152)
            half = tla.Int32(1048576)
            if unbiased == tla.Int32(-9):
                half = tla.Int32(4194304)
            elif unbiased == tla.Int32(-8):
                half = tla.Int32(2097152)
            round_up_s = tla.Int32(0)
            if rem > half:
                round_up_s = tla.Int32(1)
            if rem == half:
                if (mant % tla.Int32(2)) == tla.Int32(1):
                    round_up_s = tla.Int32(1)
            if round_up_s == tla.Int32(1):
                mant = mant + tla.Int32(1)
            if mant >= tla.Int32(8):
                outb = sign_b + tla.Int32(8)
            else:
                outb = sign_b + mant
    return outb


@tla.jit
def _pack_fp8_64(reg, ub_bytes):
    """Pack 64 FP32 lanes into 64 E4M3FN bytes. SIMT has no E4M3 cast."""
    full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    sat = tla.params.SatMode.NOSAT
    rint = tla.params.RoundMode.CAST_RINT
    cast0 = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO, sat_mode=sat, round_mode=rint)
    cast1 = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE, sat_mode=sat, round_mode=rint)
    cast2 = tla.params.CastParams(reg_slot=tla.params.RegSlot.TWO, sat_mode=sat, round_mode=rint)
    cast3 = tla.params.CastParams(reg_slot=tla.params.RegSlot.THREE, sat_mode=sat, round_mode=rint)
    even, odd = tla.deinterleave(reg, reg)
    ee, eo = tla.deinterleave(even, even)
    oe, oo = tla.deinterleave(odd, odd)
    p0 = ee.to(tla.Float8E4M3FN, cast0, mask=full).bitcast(tla.UInt8)
    p1 = oe.to(tla.Float8E4M3FN, cast1, mask=full).bitcast(tla.UInt8)
    p2 = eo.to(tla.Float8E4M3FN, cast2, mask=full).bitcast(tla.UInt8)
    p3 = oo.to(tla.Float8E4M3FN, cast3, mask=full).bitcast(tla.UInt8)
    packed = tla.bitwise_or(tla.bitwise_or(p0, p1), tla.bitwise_or(p2, p3))
    tla.tile_view(ub_bytes, tla.make_shape(1, 64), tla.make_coord(0, 0)).store(packed.bitcast(tla.Float8E4M3FN))


def _lane64(tensor, chunk):
    return tla.tile_view(tensor, tla.make_shape(1, 64), tla.make_coord(0, chunk))


def _fp8_piece(base, chunk):
    """A 64-byte piece that owns its own (1, 64) view. Subtiles of a wide FP8 tile store NaNs."""
    return tla.make_tensor(
        base + chunk * 64,
        tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)),
    )


@tla.jit
def _cast_fp8_rows(src, dst, ub_f32, ub_f8, scratch, columns):
    """Copy one row, prime the pack pipe, pack every group, store the row once."""
    aiv = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    nav = tla.arch.block_num() * 2
    rows = src.origin_shape[0]
    chunks = columns // 64
    # SIMT just wrote these rows. Drain that store before MTE2 reads them.
    tla.pipe_barrier(tla.pipes.ALL)
    row_f = tla.make_tensor(
        ub_f32.ptr,
        tla.make_layout(tla.make_shape(1, columns), tla.make_stride(columns, 1)),
    )
    row_o = tla.make_tensor(
        ub_f8.ptr,
        tla.make_layout(tla.make_shape(1, columns), tla.make_stride(columns, 1)),
    )
    for row_i in tla.range(aiv, rows, nav):
        gm_f = tla.get_tile(src, tla.make_coord(row_i, 0), tla.make_shape(1, columns))
        gm_o = tla.get_tile(dst, tla.make_coord(row_i, 0), tla.make_shape(1, columns))
        tla.copy(row_f, gm_f)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            _pack_fp8_64(_lane64(row_f, 0).load(), scratch)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            for chunk_p in tla.range(chunks):
                _pack_fp8_64(_lane64(row_f, chunk_p).load(), _fp8_piece(ub_f8.ptr, chunk_p))
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(gm_o, row_o)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _widen_gamma(dst, src, columns):
    with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        for col in tla.range(tid, columns, _THREADS):
            dst[col] = src[col].to(tla.Float32)


@tla.jit
def _splat64(dst, scalars, slot):
    with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        if tid < 64:
            if slot == 0:
                dst[0, tid] = scalars[0]
            elif slot == 2:
                dst[0, tid] = scalars[2]
            else:
                dst[0, tid] = scalars[4]


def _mx_inv(amax):
    """1/scale for one broadcast amax. Zero groups use inverse 0 and code 0."""
    mask_i = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int32)
    mask_f = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    bits = amax.bitcast(tla.Int32)
    exp_field = tla.shift_right(bits, 23, mask=mask_i)
    code = tla.sub(exp_field, tla.full(8, dtype=tla.Int32), mask=mask_i)
    pos = tla.cmp(amax, tla.full(0.0, dtype=tla.Float32), "gt", mask=mask_f)
    code = tla.where(pos, code, tla.full(0, dtype=tla.Int32))
    scale_bits = tla.mul(code, tla.full(8388608, dtype=tla.Int32), mask=mask_i)
    scale = scale_bits.bitcast(tla.Float32)
    inv = tla.div(tla.full(1.0, dtype=tla.Float32), scale, mask=mask_f)
    inv = tla.where(pos, inv, tla.full(0.0, dtype=tla.Float32))
    return code, inv


@tla.jit
def _simd_query_quant(mm1, ub_row, ub_gamma, ub_f8, ub_eps, ub_alpha, ub_inv, scratch, codes, query_fp8, scale_u8, columns):
    """RMSNorm and MX quant of one query row, held in UB."""
    aiv = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    nav = tla.arch.block_num() * 2
    rows = mm1.origin_shape[0]
    chunks = columns // 64
    row_f = tla.make_tensor(
        ub_row.ptr,
        tla.make_layout(tla.make_shape(1, columns), tla.make_stride(columns, 1)),
    )
    gamma = tla.make_tensor(
        ub_gamma.ptr,
        tla.make_layout(tla.make_shape(1, columns), tla.make_stride(columns, 1)),
    )
    row_o = tla.make_tensor(
        ub_f8.ptr,
        tla.make_layout(tla.make_shape(1, columns), tla.make_stride(columns, 1)),
    )
    for row_i in tla.range(aiv, rows, nav):
        gm_f = tla.get_tile(mm1, tla.make_coord(row_i, 0), tla.make_shape(1, columns))
        gm_o = tla.get_tile(query_fp8, tla.make_coord(row_i, 0), tla.make_shape(1, columns))
        tla.copy(row_f, gm_f)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            half, _ = tla.update_mask(32, dtype=tla.Float32)
            rotate = tla.arange(32, dtype=tla.Int32)
            eps_v = _lane64(ub_eps, 0).load()
            alpha_v = _lane64(ub_alpha, 0).load()
            inv_n = _lane64(ub_inv, 0).load()
            acc = tla.full(0.0, dtype=tla.Float32)
            for chunk_s in tla.range(chunks):
                value = _lane64(row_f, chunk_s).load()
                acc = tla.add(acc, tla.mul(value, value, mask=mask), mask=mask)
            total = tla.full(acc.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32)
            mean_sq = tla.mul(total, inv_n, mask=mask)
            rstd = tla.div(
                tla.full(1.0, dtype=tla.Float32),
                tla.sqrt(tla.add(mean_sq, eps_v, mask=mask), mask=mask),
                mask=mask,
            )
            for chunk_w in tla.range(chunks):
                raw = _lane64(row_f, chunk_w).load()
                weight = _lane64(gamma, chunk_w).load()
                scaled = tla.mul(tla.mul(tla.mul(raw, rstd, mask=mask), weight, mask=mask), alpha_v, mask=mask)
                absl = tla.abs(scaled)
                amax0 = tla.full(absl.reduce(tla.ReductionOp.MAX, mask=half), dtype=tla.Float32)
                high = tla.gather(absl, rotate)
                amax1 = tla.full(high.reduce(tla.ReductionOp.MAX, mask=half), dtype=tla.Float32)
                code0, inv0 = _mx_inv(amax0)
                code1, inv1 = _mx_inv(amax1)
                low_q = tla.mul(scaled, inv0, mask=mask)
                high_q = tla.mul(tla.gather(scaled, rotate), inv1, mask=mask)
                placed = tla.gather(high_q, rotate)
                merged = tla.where(half, low_q, placed)
                merged = tla.max(merged, tla.full(-448.0, dtype=tla.Float32), mask=mask)
                merged = tla.min(merged, tla.full(448.0, dtype=tla.Float32), mask=mask)
                _pack_fp8_64(merged, _fp8_piece(ub_f8.ptr, chunk_w))
                tla.make_tensor(
                    codes.ptr + (chunk_w * 2) * 64,
                    tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                ).store(code0)
                tla.make_tensor(
                    codes.ptr + (chunk_w * 2 + 1) * 64,
                    tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                ).store(code1)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(gm_o, row_o)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid_s, _, _ = tla.arch.thread_idx()
            groups = columns // 32
            if tid_s < groups:
                scale_u8[row_i, tid_s] = codes[tid_s * 64].to(tla.UInt8)


@tla.jit
def _splat_kv(ub_eps, ub_alpha, ub_inv, scalars):
    with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        if tid < 64:
            ub_eps[0, tid] = scalars[1]
            ub_alpha[0, tid] = scalars[3]
            ub_inv[0, tid] = scalars[5]


@tla.jit
def _simd_kv_cache(mm2, gamma_kv, sin, cos, index, scalars, cache, ub_row, ub_gamma, ub_eps, ub_alpha, ub_inv, scratch, codes, pack):
    """RMSNorm, per-128 quant and the 656-byte cache pack from one UB row."""
    aiv = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    nav = tla.arch.block_num() * 2
    rows = mm2.origin_shape[0]
    _widen_gamma(ub_gamma, gamma_kv, _KV)
    _splat_kv(ub_eps, ub_alpha, ub_inv, scalars)
    tla.pipe_barrier(tla.pipes.ALL)
    row_f = tla.make_tensor(
        ub_row.ptr,
        tla.make_layout(tla.make_shape(1, _KV + _KR), tla.make_stride(_KV + _KR, 1)),
    )
    gamma = tla.make_tensor(
        ub_gamma.ptr,
        tla.make_layout(tla.make_shape(1, _KV), tla.make_stride(_KV, 1)),
    )
    pack_f8 = tla.recast_ptr(pack.ptr, dtype=tla.Float8E4M3FN)
    for row_i in tla.range(aiv, rows, nav):
        gm_f = tla.get_tile(mm2, tla.make_coord(row_i, 0), tla.make_shape(1, _KV + _KR))
        tla.copy(row_f, gm_f)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
            eps_v = _lane64(ub_eps, 0).load()
            alpha_v = _lane64(ub_alpha, 0).load()
            inv_n = _lane64(ub_inv, 0).load()
            acc = tla.full(0.0, dtype=tla.Float32)
            for chunk_s in tla.range(8):
                value = _lane64(row_f, chunk_s).load()
                acc = tla.add(acc, tla.mul(value, value, mask=mask), mask=mask)
            total = tla.full(acc.reduce(tla.ReductionOp.ADD, mask=mask), dtype=tla.Float32)
            rstd = tla.div(
                tla.full(1.0, dtype=tla.Float32),
                tla.sqrt(tla.add(tla.mul(total, inv_n, mask=mask), eps_v, mask=mask), mask=mask),
                mask=mask,
            )
            for tile in tla.range(4):
                raw0 = _lane64(row_f, tile * 2).load()
                raw1 = _lane64(row_f, tile * 2 + 1).load()
                g0 = _lane64(gamma, tile * 2).load()
                g1 = _lane64(gamma, tile * 2 + 1).load()
                s0 = tla.mul(tla.mul(tla.mul(raw0, rstd, mask=mask), g0, mask=mask), alpha_v, mask=mask)
                s1 = tla.mul(tla.mul(tla.mul(raw1, rstd, mask=mask), g1, mask=mask), alpha_v, mask=mask)
                m0 = tla.full(tla.abs(s0).reduce(tla.ReductionOp.MAX, mask=mask), dtype=tla.Float32)
                m1 = tla.full(tla.abs(s1).reduce(tla.ReductionOp.MAX, mask=mask), dtype=tla.Float32)
                amax = tla.max(tla.max(m0, m1, mask=mask), tla.full(1.0e-4, dtype=tla.Float32), mask=mask)
                inv = tla.div(tla.full(448.0, dtype=tla.Float32), amax, mask=mask)
                q0 = tla.min(tla.max(tla.mul(s0, inv, mask=mask), tla.full(-448.0, dtype=tla.Float32), mask=mask), tla.full(448.0, dtype=tla.Float32), mask=mask)
                q1 = tla.min(tla.max(tla.mul(s1, inv, mask=mask), tla.full(-448.0, dtype=tla.Float32), mask=mask), tla.full(448.0, dtype=tla.Float32), mask=mask)
                _lane64(row_f, tile * 2).store(q0)
                _lane64(row_f, tile * 2 + 1).store(q1)
                tla.make_tensor(
                    codes.ptr + tile * 64,
                    tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
                ).store(tla.div(amax, tla.full(448.0, dtype=tla.Float32), mask=mask).bitcast(tla.Int32))
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            _pack_fp8_64(_lane64(row_f, 0).load(), scratch)
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simd"):
            for chunk_p in tla.range(8):
                _pack_fp8_64(_lane64(row_f, chunk_p).load(), _fp8_piece(pack_f8, chunk_p))
        tla.pipe_barrier(tla.pipes.ALL)
        with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            if tid < 4:
                scale_bits = codes[tid * 64].bitcast(tla.UInt32)
                pack[640 + tid * 4] = (scale_bits % tla.UInt32(256)).to(tla.UInt8)
                pack[640 + tid * 4 + 1] = ((scale_bits // tla.UInt32(256)) % tla.UInt32(256)).to(tla.UInt8)
                pack[640 + tid * 4 + 2] = ((scale_bits // tla.UInt32(65536)) % tla.UInt32(256)).to(tla.UInt8)
                pack[640 + tid * 4 + 3] = (scale_bits // tla.UInt32(16777216)).to(tla.UInt8)
            if tid < _HALF:
                even = row_f[0, _KV + tid * 2]
                odd = row_f[0, _KV + tid * 2 + 1]
                lower = even * cos[row_i, tid].to(tla.Float32) - odd * sin[row_i, tid].to(tla.Float32)
                upper = even * sin[row_i, _HALF + tid].to(tla.Float32) + odd * cos[row_i, _HALF + tid].to(tla.Float32)
                low_bits = lower.to(tla.BFloat16).bitcast(tla.UInt16)
                up_bits = upper.to(tla.BFloat16).bitcast(tla.UInt16)
                pack[_KV + tid * 2] = (low_bits % tla.UInt16(256)).to(tla.UInt8)
                pack[_KV + tid * 2 + 1] = (low_bits // tla.UInt16(256)).to(tla.UInt8)
                pack[_KV + _KR + tid * 2] = (up_bits % tla.UInt16(256)).to(tla.UInt8)
                pack[_KV + _KR + tid * 2 + 1] = (up_bits // tla.UInt16(256)).to(tla.UInt8)
            tla.arch.sync_threads()
            slot = index[row_i]
            if slot >= 0:
                for byte_s in tla.range(tid, _CACHE, _THREADS):
                    cache[slot, byte_s] = pack[byte_s]
        # The next token reuses this UB pack. Drain the cache store first.
        tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _norm_quant_cache(
    mm1, mm2, gamma_q, gamma_kv, sin, cos, index, scalars, query_u8, kv_u8, scale_u8, cache, partial, pack,
    ub_f32, ub_f8, scratch, ub_gamma, ub_eps, ub_alpha, ub_inv, codes,
):
    aiv = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    nav = tla.arch.block_num() * 2
    rows = mm1.origin_shape[0]
    width = mm1.origin_shape[1]
    _widen_gamma(ub_gamma, gamma_q, width)
    _splat64(ub_eps, scalars, 0)
    _splat64(ub_alpha, scalars, 2)
    _splat64(ub_inv, scalars, 4)
    tla.pipe_barrier(tla.pipes.ALL)
    q_fp8 = tla.make_tensor(
        tla.recast_ptr(query_u8.ptr, dtype=tla.Float8E4M3FN),
        tla.make_layout(
            tla.make_shape(rows, width),
            tla.make_stride(width, 1),
            origin_shape=tla.make_shape(rows, width),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    _simd_query_quant(
        mm1, ub_f32, ub_gamma, ub_f8, ub_eps, ub_alpha, ub_inv, scratch, codes, q_fp8, scale_u8, width
    )
    _simd_kv_cache(
        mm2, gamma_kv, sin, cos, index, scalars, cache, ub_f32, ub_gamma, ub_eps, ub_alpha, ub_inv, scratch, codes, pack
    )


def _bf_piece(base, chunk):
    return tla.make_tensor(
        base + chunk * 64,
        tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)),
    )


@tla.jit
def _split_rope_simt(mm3, sin, cos, scalars, qc, rope_ws, query_rope):
    aiv = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    nav = tla.arch.block_num() * 2
    rows = rope_ws.origin_shape[0]
    heads = rope_ws.origin_shape[1] // _KR
    head_dim = qc.origin_shape[1]
    span = head_dim + _KR
    with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        layout = scalars[6].to(tla.Int32)
        for row in tla.range(aiv, rows, nav):
            for head in tla.range(0, heads, 1):
                base = head * span
                rope_col = head * _KR
                if tid < _HALF:
                    even = mm3[row, base + head_dim + tid * 2].to(tla.Float32)
                    odd = mm3[row, base + head_dim + tid * 2 + 1].to(tla.Float32)
                    lower = even * cos[row, tid].to(tla.Float32) - odd * sin[row, tid].to(tla.Float32)
                    upper = (
                        even * sin[row, _HALF + tid].to(tla.Float32)
                        + odd * cos[row, _HALF + tid].to(tla.Float32)
                    )
                    rope_ws[row, rope_col + tid] = lower.to(tla.BFloat16)
                    rope_ws[row, rope_col + _HALF + tid] = upper.to(tla.BFloat16)
                    if layout == tla.Int32(0):
                        query_rope[row, rope_col + tid] = rope_ws[row, rope_col + tid]
                        query_rope[row, rope_col + _HALF + tid] = rope_ws[row, rope_col + _HALF + tid]


@tla.jit
def _split_rope(mm3, sin, cos, scalars, qc, rope_ws, query_rope, ub_fp, ub_bf, ub_trig):
    """Cast Qc and apply RoPE from one UB-resident MM3 row when each head is 128+64."""
    head_dim = qc.origin_shape[1]
    if head_dim == 128:
        aiv = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
        nav = tla.arch.block_num() * 2
        rows = rope_ws.origin_shape[0]
        heads = rope_ws.origin_shape[1] // _KR
        span = 192
        width = heads * span
        row_bf = tla.make_tensor(
            tla.recast_ptr(ub_fp.ptr, dtype=tla.BFloat16),
            tla.make_layout(tla.make_shape(1, 49152), tla.make_stride(49152, 1)),
        )
        for row in tla.range(aiv, rows, nav):
            tla.copy(
                tla.get_tile(row_bf, tla.make_coord(0, 0), tla.make_shape(1, width)),
                tla.get_tile(mm3, tla.make_coord(row, 0), tla.make_shape(1, width)),
            )
            tla.copy(
                tla.get_tile(ub_trig, tla.make_coord(0, 0), tla.make_shape(1, _KR)),
                tla.get_tile(sin, tla.make_coord(row, 0), tla.make_shape(1, _KR)),
            )
            tla.copy(
                tla.get_tile(ub_trig, tla.make_coord(0, _KR), tla.make_shape(1, _KR)),
                tla.get_tile(cos, tla.make_coord(row, 0), tla.make_shape(1, _KR)),
            )
            tla.pipe_barrier(tla.pipes.ALL)
            with tla.vec.func(mode="simt", thread_block_dim=_THREADS):
                tid, _, _ = tla.arch.thread_idx()
                for head_q in tla.range(0, heads, 1):
                    if tid < _HALF:
                        qr = head_q * span + 128
                        even = row_bf[0, qr + tid * 2].to(tla.Float32)
                        odd = row_bf[0, qr + tid * 2 + 1].to(tla.Float32)
                        lower = even * ub_trig[0, _KR + tid].to(tla.Float32) - odd * ub_trig[0, tid].to(tla.Float32)
                        upper = (
                            even * ub_trig[0, tid + _HALF].to(tla.Float32)
                            + odd * ub_trig[0, _KR + _HALF + tid].to(tla.Float32)
                        )
                        low_bf = lower.to(tla.BFloat16)
                        up_bf = upper.to(tla.BFloat16)
                        rope_ws[row, head_q * _KR + tid] = low_bf
                        rope_ws[row, head_q * _KR + _HALF + tid] = up_bf
                        query_rope[row, head_q * _KR + tid] = low_bf
                        query_rope[row, head_q * _KR + _HALF + tid] = up_bf
            tla.pipe_barrier(tla.pipes.ALL)
    else:
        _split_rope_simt(mm3, sin, cos, scalars, qc, rope_ws, query_rope)


@tla.jit
def _store_query(qn, rope_ws, scalars, query, ub_bf):
    aiv = tla.arch.block_idx() * 2 + tla.arch.sub_block_idx()
    nav = tla.arch.block_num() * 2
    rows = rope_ws.origin_shape[0]
    heads = rope_ws.origin_shape[1] // _KR
    out_dim = query.origin_shape[1] // heads
    stage = tla.make_tensor(
        ub_bf.ptr,
        tla.make_layout(tla.make_shape(1, _KV), tla.make_stride(_KV, 1)),
    )
    rope_stage = tla.make_tensor(
        ub_bf.ptr + _KV,
        tla.make_layout(tla.make_shape(1, _KR), tla.make_stride(_KR, 1)),
    )
    for row in tla.range(aiv, rows, nav):
        for head in tla.range(0, heads, 1):
            tla.copy(stage, tla.get_tile(qn, tla.make_coord(head * rows + row, 0), tla.make_shape(1, _KV)))
            tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(tla.get_tile(query, tla.make_coord(row, head * out_dim), tla.make_shape(1, _KV)), stage)
            if out_dim == _KV + _KR:
                tla.copy(rope_stage, tla.get_tile(rope_ws, tla.make_coord(row, head * _KR), tla.make_shape(1, _KR)))
                tla.pipe_barrier(tla.pipes.ALL)
                tla.copy(
                    tla.get_tile(query, tla.make_coord(row, head * out_dim + _KV), tla.make_shape(1, _KR)),
                    rope_stage,
                )


@tla.kernel(core_ratio=tla.arch.C1V2)
def mla_prolog_kernel(
    token_x: tla.Tensor,
    weight_dq: tla.Tensor,
    weight_dkv: tla.Tensor,
    weight_uq: tla.Tensor,
    weight_uk: tla.Tensor,
    scale_x: tla.Tensor,
    scale_dq: tla.Tensor,
    scale_dkv: tla.Tensor,
    scale_uq: tla.Tensor,
    gamma_q: tla.Tensor,
    gamma_kv: tla.Tensor,
    sin: tla.Tensor,
    cos: tla.Tensor,
    index: tla.Tensor,
    scalars: tla.Tensor,
    mm1: tla.Tensor,
    mm2: tla.Tensor,
    mm3: tla.Tensor,
    qc: tla.Tensor,
    qn: tla.Tensor,
    rope_ws: tla.Tensor,
    query: tla.Tensor,
    query_rope: tla.Tensor,
    query_norm: tla.Tensor,
    scale_u8: tla.Tensor,
    scale_mx: tla.Tensor,
    query_u8: tla.Tensor,
    kv_u8: tla.Tensor,
    cache: tla.Tensor,
) -> None:
    l1a = tla.allocate(_TM * 256, token_x.ptr.dtype, tla.AddressSpace.l1, 512)
    l1b = tla.allocate(256 * _TN, token_x.ptr.dtype, tla.AddressSpace.l1, 512)
    l1sa = tla.allocate(_TM * 8, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb = tla.allocate(8 * _TN, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1a2 = tla.allocate(_TM * 256, token_x.ptr.dtype, tla.AddressSpace.l1, 512)
    l1b2 = tla.allocate(256 * _TN, token_x.ptr.dtype, tla.AddressSpace.l1, 512)
    l1sa2 = tla.allocate(_TM * 8, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l1sb2 = tla.allocate(8 * _TN, tla.Float8E8M0, tla.AddressSpace.l1, 512)
    l0a = tla.allocate(_TM * 256, token_x.ptr.dtype, tla.AddressSpace.l0a, 1024)
    l0b = tla.allocate(256 * _TN, token_x.ptr.dtype, tla.AddressSpace.l0b, 1024)
    l0c = tla.allocate(_TM * _TN, tla.Float32, tla.AddressSpace.l0c, 1024)
    l1a_f = tla.allocate(_TM * _TK, tla.BFloat16, tla.AddressSpace.l1, 512)
    l1b_f = tla.allocate(_TK * _TN, tla.BFloat16, tla.AddressSpace.l1, 512)
    l0a_f = tla.allocate(_TM * _TK, tla.BFloat16, tla.AddressSpace.l0a, 1024)
    l0b_f = tla.allocate(_TK * _TN, tla.BFloat16, tla.AddressSpace.l0b, 1024)
    partial = tla.make_tensor(
        tla.allocate(_THREADS, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(_THREADS), tla.make_stride(1)),
    )
    pack = tla.make_tensor(
        tla.allocate(_CACHE, tla.UInt8, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(_CACHE), tla.make_stride(1)),
    )
    cast_f = tla.make_tensor(
        tla.allocate(2048, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(2048), tla.make_stride(1)),
    )
    cast_b = tla.make_tensor(
        tla.allocate(2048, tla.Float8E4M3FN, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(2048), tla.make_stride(1)),
    )
    cast_scratch = tla.make_tensor(
        tla.allocate(64, tla.Float8E4M3FN, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)),
    )
    norm_gamma = tla.make_tensor(
        tla.allocate(2048, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(2048), tla.make_stride(1)),
    )
    norm_eps = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)),
    )
    norm_alpha = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)),
    )
    norm_inv = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 64), tla.make_stride(64, 1)),
    )
    norm_codes = tla.make_tensor(
        tla.allocate(4096, tla.Int32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(4096), tla.make_stride(1)),
    )
    rope_fp = tla.make_tensor(
        tla.allocate(24576, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 24576), tla.make_stride(24576, 1)),
    )
    rope_bf = tla.make_tensor(
        tla.allocate(16384, tla.BFloat16, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 16384), tla.make_stride(16384, 1)),
    )
    rope_trig = tla.make_tensor(
        tla.allocate(128, tla.BFloat16, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(1, 128), tla.make_stride(128, 1)),
    )
    cast_ld = tla.flag("cast_ld", tla.pipes.MTE2, tla.pipes.VECTOR)
    cast_st = tla.flag("cast_st", tla.pipes.VECTOR, tla.pipes.MTE3)
    mx1 = (
        tla.flag("mx1_ab0", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx1_ab1", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx1_l0", tla.pipes.MTE1, tla.pipes.CUBE),
        tla.flag("mx1_l1a", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx1_l1b", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx1_l0a", tla.pipes.CUBE, tla.pipes.MTE1),
    )
    mx2 = (
        tla.flag("mx2_ab0", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx2_ab1", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx2_l0", tla.pipes.MTE1, tla.pipes.CUBE),
        tla.flag("mx2_l1a", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx2_l1b", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx2_l0a", tla.pipes.CUBE, tla.pipes.MTE1),
    )
    mx3 = (
        tla.flag("mx3_ab0", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx3_ab1", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("mx3_l0", tla.pipes.MTE1, tla.pipes.CUBE),
        tla.flag("mx3_l1a", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx3_l1b", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("mx3_l0a", tla.pipes.CUBE, tla.pipes.MTE1),
    )
    bf = (
        tla.flag("bf_ab", tla.pipes.MTE2, tla.pipes.MTE1),
        tla.flag("bf_l0", tla.pipes.MTE1, tla.pipes.CUBE),
        tla.flag("bf_l1a", tla.pipes.MTE1, tla.pipes.MTE2),
        tla.flag("bf_l0a", tla.pipes.CUBE, tla.pipes.MTE1),
    )
    with tla.cube():
        _mx_tiles(token_x, weight_dq, scale_x, scale_dq, mm1, l1a, l1b, l1sa, l1sb, l1a2, l1b2, l1sa2, l1sb2, l0a, l0b, l0c, mx1)
        _mx_tiles(token_x, weight_dkv, scale_x, scale_dkv, mm2, l1a, l1b, l1sa, l1sb, l1a2, l1b2, l1sa2, l1sb2, l0a, l0b, l0c, mx2)
        tla.sync_all()
        tla.sync_all()
        _mx_tiles(query_norm, weight_uq, scale_mx, scale_uq, mm3, l1a, l1b, l1sa, l1sb, l1a2, l1b2, l1sa2, l1sb2, l0a, l0b, l0c, mx3)
        tla.sync_all()
        _bf16_tiles(mm3, weight_uk, qn, l1a_f, l1b_f, l0a_f, l0b_f, l0c, bf)
        tla.sync_all()
    with tla.vector():
        tla.sync_all()
        _norm_quant_cache(
            mm1, mm2, gamma_q, gamma_kv, sin, cos, index, scalars, query_u8, kv_u8, scale_u8, cache,
            partial, pack, cast_f, cast_b, cast_scratch, norm_gamma, norm_eps, norm_alpha, norm_inv, norm_codes,
        )
        tla.pipe_barrier(tla.pipes.ALL)
        tla.sync_all()
        tla.sync_all()
        _split_rope(mm3, sin, cos, scalars, qc, rope_ws, query_rope, rope_fp, rope_bf, rope_trig)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.sync_all()
        _store_query(qn, rope_ws, scalars, query, rope_bf)
        tla.pipe_barrier(tla.pipes.ALL)


def _empty_outputs(tokens, heads, layout, device, cache):
    if int(layout) == 1:
        query = torch.empty(tokens, heads, 576, dtype=torch.bfloat16, device=device)
        query_rope = torch.empty(0, dtype=torch.bfloat16, device=device)
    else:
        query = torch.empty(tokens, heads, 512, dtype=torch.bfloat16, device=device)
        query_rope = torch.empty(tokens, heads, 64, dtype=torch.bfloat16, device=device)
    query_norm = torch.empty(tokens, 0, dtype=torch.float8_e4m3fn, device=device)
    # The real low-rank width is filled by the caller for T>0. T=0 keeps the
    # second dim at the gamma length, which the caller passes in separately.
    return query, query_rope, query_norm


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
    global _PLAN
    oracle = _oracle_mod()
    device = token_x.device
    tokens = int(token_x.shape[0])
    hidden = int(token_x.shape[1])
    low_rank = int(gamma_cq.shape[0])
    heads, head_dim, kv_dim = (int(v) for v in weight_uk.shape)
    if low_rank % 32 != 0 or hidden % 32 != 0:
        raise RuntimeError("MX groups must be even")
    if tokens > 0:
        sig = (
            tokens,
            hidden,
            low_rank,
            heads,
            head_dim,
            kv_dim,
            int(query_layout),
            int(weight_layout),
            int(kv_cache.shape[0]),
            _stamp(token_x),
            _stamp(weight_dq),
            _stamp(weight_uq_qr),
            _stamp(weight_uk),
            _stamp(weight_dkv_kr),
            _stamp(gamma_cq),
            _stamp(gamma_ckv),
            _stamp(rope_sin),
            _stamp(rope_cos),
            _stamp(kv_cache),
            _stamp(kr_cache),
            _stamp(cache_index),
            _stamp(scale_x),
            _stamp(scale_w_dq),
            _stamp(scale_w_uq_qr),
            _stamp(scale_w_dkv_kr),
            float(eps_cq),
            float(eps_ckv),
            float(qc_qr_scale),
            float(kc_scale),
        )
        plan = _PLAN
        if plan is not None and plan[0] == sig:
            plan[1](*plan[2], block_num=plan[3])
            torch.npu.synchronize()
            return plan[4]
    weight_dq = oracle._as_kn(weight_dq, hidden, low_rank, weight_layout)
    weight_dkv_kr = oracle._as_kn(weight_dkv_kr, hidden, _KV + _KR, weight_layout)
    weight_uq_qr = oracle._as_kn(weight_uq_qr, low_rank, heads * (head_dim + _KR), weight_layout)
    empty = torch.empty(0, dtype=torch.float32, device=device)
    if tokens == 0:
        query, query_rope, _ = _empty_outputs(0, heads, query_layout, device, kv_cache)
        query_norm = torch.empty(0, low_rank, dtype=torch.float8_e4m3fn, device=device)
        norm_scale = torch.empty(0, low_rank // 32, dtype=torch.float8_e8m0fnu, device=device)
        return query, query_rope, kv_cache, kr_cache, empty, query_norm, norm_scale

    mm1 = _ws("mm1", (tokens, low_rank), torch.float32, device)
    mm2 = _ws("mm2", (tokens, _KV + _KR), torch.float32, device)
    mm3 = _ws("mm3", (tokens, heads * (head_dim + _KR)), torch.bfloat16, device)
    qc = _ws("qc", (heads * tokens, head_dim), torch.bfloat16, device)
    qn = _ws("qn", (heads * tokens, kv_dim), torch.bfloat16, device)
    rope_ws = _ws("rope", (tokens, heads * _KR), torch.bfloat16, device)
    query_norm = _ws("qnorm", (tokens, low_rank), torch.float8_e4m3fn, device)
    norm_scale = _ws("qscale", (tokens, low_rank // 32), torch.float8_e8m0fnu, device)
    kv_u8 = _ws("kvu8", (tokens, _KV), torch.uint8, device)
    # The kernel writes only the indexed slots. Untouched rows stay as the caller left them.
    updated = kv_cache if kv_cache.is_contiguous() else kv_cache.contiguous()
    if int(query_layout) == 1:
        query = _ws("query", (tokens, heads, _KV + _KR), torch.bfloat16, device)
        query_rope = torch.empty(0, dtype=torch.bfloat16, device=device)
        rope_out = rope_ws
    else:
        query = _ws("query", (tokens, heads, kv_dim), torch.bfloat16, device)
        query_rope = _ws("qrope", (tokens, heads, _KR), torch.bfloat16, device)
        rope_out = query_rope.view(tokens, heads * _KR)
    query_flat = query.view(tokens, heads * query.shape[-1])
    weight_flat = weight_uk.reshape(heads * head_dim, kv_dim)
    scalars = _ws("scalars", (7,), torch.float32, device)
    scalars.copy_(
        torch.tensor(
            [float(eps_cq), float(eps_ckv), float(qc_qr_scale), float(kc_scale), 1.0 / low_rank, 1.0 / _KV, float(int(query_layout))],
            dtype=torch.float32,
        )
    )
    if cache_index.dtype == torch.int32 and cache_index.is_contiguous():
        index32 = cache_index
    else:
        index32 = _ws("index32", tuple(cache_index.shape), torch.int32, device)
        index32.copy_(cache_index)
    bound = (
        _cached(token_x, "fp8", lambda: _static_fp8(token_x)),
        _cached(weight_dq, "fp8", lambda: _static_fp8(weight_dq)),
        _cached(weight_dkv_kr, "fp8", lambda: _static_fp8(weight_dkv_kr)),
        _cached(weight_uq_qr, "fp8", lambda: _static_fp8(weight_uq_qr)),
        _cached(weight_flat, "nd", lambda: _static(weight_flat)),
        _scale_binding(scale_x, "a", _prepare_scale_a),
        _scale_binding(scale_w_dq, "bdq", _prepare_scale_b),
        _scale_binding(scale_w_dkv_kr, "bdkv", _prepare_scale_b),
        _scale_binding(scale_w_uq_qr, "buq", _prepare_scale_b),
        _cached(gamma_cq, "nd", lambda: _static(gamma_cq)),
        _cached(gamma_ckv, "nd", lambda: _static(gamma_ckv)),
        _cached(rope_sin, "nd", lambda: _static(rope_sin)),
        _cached(rope_cos, "nd", lambda: _static(rope_cos)),
        _cached(index32, "nd", lambda: _static(index32)),
        _cached(scalars, "nd", lambda: _static(scalars)),
        _cached(mm1, "nd", lambda: _static(mm1)),
        _cached(mm2, "nd", lambda: _static(mm2)),
        _cached(mm3, "nd", lambda: _static(mm3)),
        _cached(qc, "nd", lambda: _static(qc)),
        _cached(qn, "nd", lambda: _static(qn)),
        _cached(rope_ws, "nd", lambda: _static(rope_ws)),
        _cached(query_flat, "nd", lambda: _static(query_flat)),
        _cached(rope_out, "nd", lambda: _static(rope_out)),
        _cached(query_norm, "fp8", lambda: _static_fp8(query_norm)),
        _cached(norm_scale.view(torch.uint8), "u8", lambda: _static(norm_scale.view(torch.uint8))),
        _cached(norm_scale, "e8", lambda: _bind_scale_inplace(norm_scale)),
        _cached(query_norm.view(torch.uint8), "u8", lambda: _static(query_norm.view(torch.uint8))),
        _cached(kv_u8, "u8", lambda: _static(kv_u8)),
        _cached(updated.view(torch.uint8).view(-1, updated.shape[-1]), "cache", lambda: _static(updated.view(torch.uint8).view(-1, updated.shape[-1]))),
    )
    key = (
        tokens,
        hidden,
        low_rank,
        heads,
        head_dim,
        kv_dim,
        int(query_layout),
        int(updated.shape[0]),
    )
    artifact = _COMPILED.get(key)
    if artifact is None:
        artifact = tla.compile(mla_prolog_kernel, *bound, options="--npu-arch 3510")
        _COMPILED[key] = artifact
    block_num = _cube_count(device)
    artifact(*bound, block_num=block_num)
    torch.npu.synchronize()
    outputs = (query, query_rope, updated, kr_cache, empty, query_norm, norm_scale)
    _PLAN = (sig, artifact, bound, block_num, outputs)
    return outputs
