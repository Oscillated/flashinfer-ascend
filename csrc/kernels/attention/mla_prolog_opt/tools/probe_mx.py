"""One small shape: DSL MX GEMM against reference._mx_gemm, then the full run."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import reference
from mla_prolog import _COMPILED, _mx, run


def fp8(shape):
    return (torch.randn(shape, device="npu") * 0.2).to(torch.float8_e4m3fn)


def e8(shape):
    return torch.randint(120, 130, shape, device="cpu", dtype=torch.uint8).view(torch.float8_e8m0fnu).to("npu")


def main():
    tokens, hidden, low_rank, heads, head_dim = 2, 256, 128, 2, 128
    up = heads * (head_dim + 64)
    left = fp8((tokens, hidden))
    right = fp8((hidden, low_rank))
    sa = e8((tokens, hidden // 32))
    sb = e8((low_rank, hidden // 32))
    got = _mx(left, right, sa, sb)
    exp = reference._mx_gemm(left, right, sa, sb)
    diff = (got - exp).abs()
    print("gemm_max", float(diff.max()), "gemm_mean", float(diff.mean()))
    normed = reference._rmsnorm(got, torch.ones(low_rank, device="npu").to(torch.bfloat16), 1e-5)
    qn, qs = reference._mx_quant(normed)
    wu = fp8((low_rank, up))
    sw = e8((up, low_rank // 32))
    got3 = _mx(qn, wu, qs, sw)
    exp3 = reference._mx_gemm(qn, wu, qs, sw)
    d3 = (got3 - exp3).abs()
    print("mm3_max", float(d3.max()), "mm3_mean", float(d3.mean()))
    sb_bits = qs.view(torch.uint8).cpu()
    print("qscale", sb_bits[:1].tolist())

    args = (
        left,
        right,
        fp8((low_rank, up)),
        (torch.randn(heads, head_dim, 512, device="npu") * 0.05).to(torch.bfloat16),
        fp8((hidden, 576)),
        torch.ones(low_rank, device="npu").to(torch.bfloat16),
        torch.ones(512, device="npu").to(torch.bfloat16),
        torch.randn(tokens, 64, device="npu").to(torch.bfloat16),
        torch.randn(tokens, 64, device="npu").to(torch.bfloat16),
        fp8((2, 128, 1, 656)),
        torch.empty(0, dtype=torch.bfloat16, device="npu"),
        torch.tensor([0, 3], device="npu"),
        sa,
        sb,
        e8((up, low_rank // 32)),
        e8((576, hidden // 32)),
        1e-5,
        1e-5,
        1.0,
        1.0,
        0,
        0,
    )
    _COMPILED.clear()
    cand = run(*args)
    base = reference.run(*args)
    scale_delta = (cand[6].view(torch.uint8).int() - base[6].view(torch.uint8).int()).abs()
    print("scale_max", float(scale_delta.max()) if scale_delta.numel() else 0.0)
    recomputed = _mx(base[5], args[2], base[6], args[14])
    oracle_up = reference._mx_gemm(base[5], args[2], base[6], args[14])
    print("re_mm3", float((recomputed - oracle_up).abs().max()))
    up = oracle_up.reshape(tokens, heads, head_dim + 64)
    qc = up[..., :head_dim].to(torch.bfloat16)
    qr = reference._rope_interleave_half(up[..., head_dim:], args[7], args[8]).to(torch.bfloat16)
    qn = torch.einsum("tnd,ndk->tnk", qc.float(), args[3].float()).to(torch.bfloat16)
    print(
        "manual_q",
        float((qn.float() - base[0].float()).abs().max()),
        "manual_rope",
        float((qr.float() - base[1].float()).abs().max()),
    )
    for name, a, b in zip(("query", "rope", "cache", "norm"), (cand[0], cand[1], cand[2], cand[5]), (base[0], base[1], base[2], base[5])):
        da = a.float() if a.dtype != torch.float8_e4m3fn else a.view(torch.uint8).float()
        db = b.float() if b.dtype != torch.float8_e4m3fn else b.view(torch.uint8).float()
        if a.dtype == torch.float8_e4m3fn:
            delta = (a.view(torch.int8).int() - b.view(torch.int8).int()).abs()
        else:
            delta = (a.float() - b.float()).abs()
        print(name, tuple(a.shape), "max", float(delta.max()) if delta.numel() else 0.0)
    raw_c = cand[2].view(torch.uint8).view(-1, 656)
    raw_b = base[2].view(torch.uint8).view(-1, 656)
    kv_c = raw_c[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    kv_b = raw_b[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    kr_c = raw_c[:, 512:640].contiguous().view(torch.bfloat16).float()
    kr_b = raw_b[:, 512:640].contiguous().view(torch.bfloat16).float()
    sc_c = raw_c[:, 640:].contiguous().view(torch.float32)
    sc_b = raw_b[:, 640:].contiguous().view(torch.float32)
    print("cache_kv", float((kv_c - kv_b).abs().max()))
    print("cache_kr", float((kr_c - kr_b).abs().max()))
    print("cache_scale", float((sc_c - sc_b).abs().max()))


if __name__ == "__main__":
    main()
