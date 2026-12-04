"""Locate non-finite cache rows and the largest BF16 cache-rope gaps."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import reference
from mla_prolog import run


def _helper():
    spec = importlib.util.spec_from_file_location("validate_reference", ROOT / "tools" / "validate_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _regions(cache):
    raw = cache.view(torch.uint8).view(-1, cache.shape[-1])
    return (
        raw[:, :512].contiguous().view(torch.float8_e4m3fn).float(),
        raw[:, 512:640].contiguous().view(torch.bfloat16).float(),
        raw[:, 640:656].contiguous().view(torch.float32),
    )


def _ulp(values):
    bits = values.to(torch.bfloat16).view(torch.int16).to(torch.int32)
    exp = (bits >> 7) & 0xFF
    return torch.where(
        exp == 0,
        torch.full_like(values, 2.0**-133),
        torch.pow(2.0, exp.to(torch.float32) - 134.0),
    )


def main():
    helper = _helper()
    rows = {item["uuid"]: item for item in helper.load_rows(ROOT / "workload.jsonl")}
    for uuid in sys.argv[1:]:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(helper.seed_for(uuid))
        values = [helper.make_tensor(rows[uuid]["inputs"][name], generator, "npu:0") for name in rows[uuid]["inputs"]]
        cand = run(*values)
        base = reference.run(*values)
        print("==", uuid)
        for label, left, right in (
            ("query", cand[0], base[0]),
            ("query_rope", cand[1], base[1]),
            ("query_norm", cand[5], base[5]),
        ):
            if left.numel() == 0:
                print(label, "empty")
                continue
            lf = left.float()
            rf = right.float()
            err = (lf - rf).abs()
            print(
                label,
                "cand_nan",
                int(torch.isnan(lf).sum()),
                "ref_nan",
                int(torch.isnan(rf).sum()),
                "max",
                float(torch.nan_to_num(err, nan=-1).max()),
            )
        ck, cr, cs = _regions(cand[2])
        bk, br, bs = _regions(base[2])
        for label, left, right in (("kv", ck, bk), ("kr", cr, br), ("scale", cs, bs)):
            err = (left - right).abs()
            print(
                label,
                "cand_nan",
                int(torch.isnan(left).sum()),
                "ref_nan",
                int(torch.isnan(right).sum()),
                "cand_inf",
                int(torch.isinf(left).sum()),
                "ref_inf",
                int(torch.isinf(right).sum()),
                "max",
                float(torch.nan_to_num(err, nan=-1).max()),
            )
        err = (cr - br).abs()
        spacing = _ulp(br)
        ratio = err / spacing
        flat = int(err.argmax())
        print(
            "kr_max_abs",
            "ulps",
            float(ratio.flatten()[flat]),
            "abs",
            float(err.flatten()[flat]),
            "ref",
            float(br.flatten()[flat]),
            "cand",
            float(cr.flatten()[flat]),
            "ulp",
            float(spacing.flatten()[flat]),
            "gt1",
            int((ratio > 1.01).sum()),
        )
        if cand[0].numel():
            qerr = (cand[0].float() - base[0].float()).abs()
            qref = base[0].float()
            qspace = _ulp(qref)
            qratio = qerr / qspace
            flat = int(qerr.argmax())
            print(
                "query_max_abs",
                "ulps",
                float(qratio.flatten()[flat]),
                "abs",
                float(qerr.flatten()[flat]),
                "ref",
                float(qref.flatten()[flat]),
                "cand",
                float(cand[0].float().flatten()[flat]),
                "ulp",
                float(qspace.flatten()[flat]),
                "gt1",
                int((qratio > 1.01).sum()),
                "gt2",
                int((qratio > 2.01).sum()),
            )
        if cand[5].numel():
            nerr = (cand[5].float() - base[5].float()).abs()
            flat = int(nerr.argmax())
            print(
                "norm_max_abs",
                "abs",
                float(nerr.flatten()[flat]),
                "ref",
                float(base[5].float().flatten()[flat]),
                "cand",
                float(cand[5].float().flatten()[flat]),
            )


if __name__ == "__main__":
    main()
