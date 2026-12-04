"""Compare one workload case against reference.run."""

import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from mla_prolog import run
import reference


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "validate_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    uuid = sys.argv[1]
    helper = _load("validate_reference")
    rows = helper.load_rows(ROOT / "workload.jsonl")
    row = next(item for item in rows if item["uuid"] == uuid)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(helper.seed_for(uuid))
    values = [helper.make_tensor(row["inputs"][name], generator, "npu:0") for name in row["inputs"]]
    base = reference.run(*values)
    cand = run(*values)
    names = ("query", "query_rope", "kv_cache", "kr_cache", "dequant_scale_q_nope", "query_norm", "dequant_scale_q_norm")
    for name, a, b in zip(names, cand, base):
        if a.shape != b.shape:
            print(name, "SHAPE", tuple(a.shape), tuple(b.shape))
            continue
        if a.numel() == 0:
            print(name, "empty")
            continue
        if a.dtype == torch.float8_e4m3fn and name == "kv_cache":
            ra = a.view(torch.uint8).view(-1, a.shape[-1])
            rb = b.view(torch.uint8).view(-1, b.shape[-1])
            kv = (ra[:, :512].contiguous().view(torch.float8_e4m3fn).float() - rb[:, :512].contiguous().view(torch.float8_e4m3fn).float()).abs()
            kr = (ra[:, 512:640].contiguous().view(torch.bfloat16).float() - rb[:, 512:640].contiguous().view(torch.bfloat16).float()).abs()
            sc = (ra[:, 640:].contiguous().view(torch.float32) - rb[:, 640:].contiguous().view(torch.float32)).abs()
            print(name, "kv", float(kv.max()), "kr", float(kr.max()), "scale", float(sc.max()))
            continue
        if a.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            delta = (a.view(torch.int8).int() - b.view(torch.int8).int()).abs()
        else:
            delta = (a.float() - b.float()).abs()
        print(name, tuple(a.shape), "max", float(delta.max()))


if __name__ == "__main__":
    main()
