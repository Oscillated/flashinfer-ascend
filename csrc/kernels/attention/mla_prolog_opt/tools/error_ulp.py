"""Report BF16 ulps and the MM3 FP32 gap for one workload row."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import reference
from mla_prolog import _mx, _oracle, _rmsnorm_kernel, run


def _helper():
    spec = importlib.util.spec_from_file_location("validate_reference", ROOT / "tools" / "validate_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ulp(values):
    bits = values.view(torch.int16).to(torch.int32)
    exp = (bits >> 7) & 0xFF
    # BF16 ulp = 2^(unbiased_exp - 7); subnormals use the minimum spacing 2^-133.
    spacing = torch.where(
        exp == 0,
        torch.full_like(values.float(), 2.0**-133),
        torch.pow(2.0, exp.to(torch.float32) - 134.0),
    )
    return spacing


def _report(name, cand, ref):
    err = (cand.float() - ref.float()).abs()
    spacing = _ulp(ref)
    ratio = err / spacing
    flat = int(err.argmax())
    print(
        name,
        "max_abs",
        float(err.max()),
        "at_ref",
        float(ref.float().flatten()[flat]),
        "ulp",
        float(spacing.flatten()[flat]),
        "max_ulps",
        float(ratio.max()),
        "gt1ulp",
        int((ratio > 1.0 + 1e-3).sum()),
        "numel",
        err.numel(),
    )


def main():
    uuid = sys.argv[1]
    helper = _helper()
    row = next(item for item in helper.load_rows(ROOT / "workload.jsonl") if item["uuid"] == uuid)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(helper.seed_for(uuid))
    values = [helper.make_tensor(row["inputs"][name], generator, "npu:0") for name in row["inputs"]]
    cand = run(*values)
    base = reference.run(*values)
    names = (
        "query",
        "query_rope",
        "kv_cache",
        "kr_cache",
        "dequant_scale_q_nope",
        "query_norm",
        "dequant_scale_q_norm",
    )
    for name, left, right in zip(names, cand, base):
        if left.numel() == 0 or left.dtype != torch.bfloat16:
            continue
        _report(name, left, right)
        err = (left.float() - right.float()).abs()
        spacing = _ulp(right)
        ratio = err / spacing
        order = torch.argsort(ratio.flatten(), descending=True)[:8]
        for index in order.tolist():
            print(
                " ",
                name,
                "ulps",
                float(ratio.flatten()[index]),
                "abs",
                float(err.flatten()[index]),
                "ref",
                float(right.float().flatten()[index]),
            )

    got = dict(zip(row["inputs"], values))
    oracle = _oracle()
    token_x = got["token_x"]
    weight_dq = got["weight_dq"]
    weight_uq_qr = got["weight_uq_qr"]
    weight_uk = got["weight_uk"]
    gamma_cq = got["gamma_cq"]
    scale_x = got["scale_x"]
    scale_w_dq = got["scale_w_dq"]
    scale_w_uq_qr = got["scale_w_uq_qr"]
    weight_layout = got["weight_layout"]
    hidden = token_x.shape[1]
    low_rank = int(gamma_cq.shape[0])
    heads, head_dim, _ = weight_uk.shape
    weight_uq_qr = oracle._as_kn(weight_uq_qr, low_rank, int(heads) * (int(head_dim) + 64), weight_layout)
    weight_dq = oracle._as_kn(weight_dq, hidden, low_rank, weight_layout)
    projected = _mx(token_x, weight_dq, scale_x, scale_w_dq)
    normalized = _rmsnorm_kernel(projected, gamma_cq, got["eps_cq"]) * float(got["qc_qr_scale"])
    query_norm, norm_scale = oracle._mx_quant(normalized)
    kernel_up = _mx(query_norm, weight_uq_qr, norm_scale, scale_w_uq_qr)
    oracle_up = reference._mx_gemm(query_norm, weight_uq_qr, norm_scale, scale_w_uq_qr)
    gap = (kernel_up - oracle_up).abs()
    rel = gap / oracle_up.abs().clamp(min=1.0)
    print(
        "mm3_fp32",
        "max_abs",
        float(gap.max()),
        "max_rel_vs_1",
        float(rel.max()),
        "p99",
        float(torch.quantile(gap.flatten().float(), 0.99)),
        "median",
        float(gap.median()),
    )


if __name__ == "__main__":
    main()
