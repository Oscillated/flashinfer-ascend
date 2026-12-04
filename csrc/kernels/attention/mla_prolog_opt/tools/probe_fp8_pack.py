"""Check the 64-lane FP32 to E4M3 pack against torch."""

import catlass.tla as tla
from catlass.tla.runtime import from_dlpack


@tla.jit
def _pack(reg, ub):
    full = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
    sat = tla.params.SatMode.NOSAT
    rint = tla.params.RoundMode.CAST_RINT
    c0 = tla.params.CastParams(reg_slot=tla.params.RegSlot.ZERO, sat_mode=sat, round_mode=rint)
    c1 = tla.params.CastParams(reg_slot=tla.params.RegSlot.ONE, sat_mode=sat, round_mode=rint)
    c2 = tla.params.CastParams(reg_slot=tla.params.RegSlot.TWO, sat_mode=sat, round_mode=rint)
    c3 = tla.params.CastParams(reg_slot=tla.params.RegSlot.THREE, sat_mode=sat, round_mode=rint)
    even, odd = tla.deinterleave(reg, reg)
    ee, eo = tla.deinterleave(even, even)
    oe, oo = tla.deinterleave(odd, odd)
    p0 = ee.to(tla.Float8E4M3FN, c0, mask=full).bitcast(tla.UInt8)
    p1 = oe.to(tla.Float8E4M3FN, c1, mask=full).bitcast(tla.UInt8)
    p2 = eo.to(tla.Float8E4M3FN, c2, mask=full).bitcast(tla.UInt8)
    p3 = oo.to(tla.Float8E4M3FN, c3, mask=full).bitcast(tla.UInt8)
    packed = tla.bitwise_or(tla.bitwise_or(p0, p1), tla.bitwise_or(p2, p3))
    tla.tile_view(ub, tla.make_shape(64), tla.make_coord(0)).store(packed.bitcast(tla.Float8E4M3FN))


@tla.kernel
def cast64(src: tla.Tensor, dst: tla.Tensor) -> None:
    ub_f = tla.make_tensor(
        tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
    )
    ub_o = tla.make_tensor(
        tla.allocate(64, tla.Float8E4M3FN, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(64), tla.make_stride(1)),
    )
    loaded = tla.flag("ld", tla.pipes.MTE2, tla.pipes.VECTOR)
    stored = tla.flag("st", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        src_t = tla.tile_view(src, tla.make_shape(64), tla.make_coord(0))
        dst_t = tla.tile_view(dst, tla.make_shape(64), tla.make_coord(0))
        tla.copy(ub_f, src_t)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            _pack(ub_f.load(), ub_o)
        tla.set_flag(stored)
        tla.wait_flag(stored)
        tla.copy(dst_t, ub_o)
        tla.pipe_barrier(tla.pipes.ALL)


def main():
    import torch

    torch.npu.set_device(0)
    src = torch.linspace(-400, 400, 64, dtype=torch.float32, device="npu")
    dst = torch.empty(64, dtype=torch.float8_e4m3fn, device="npu")
    a = from_dlpack(src, layout_tag=tla.arch.RowMajor)
    b = from_dlpack(dst.view(torch.uint8), layout_tag=tla.arch.RowMajor, element_type=tla.Float8E4M3FN, origin_shape=(64,))
    art = tla.compile(cast64, a, b, options="--npu-arch 3510")
    art(a, b, block_num=1)
    torch.npu.synchronize()
    got = dst.view(torch.uint8).cpu().tolist()
    ref = src.cpu().to(torch.float8_e4m3fn).view(torch.uint8).tolist()
    print("got", got[:16])
    print("ref", ref[:16])
    print("match", sum(x == y for x, y in zip(got, ref)), "of", 64)
    mapping = []
    for i, byte in enumerate(got):
        hits = [j for j, refb in enumerate(ref) if refb == byte]
        mapping.append(hits[0] if len(hits) == 1 else hits)
    print("map", mapping)


if __name__ == "__main__":
    main()
