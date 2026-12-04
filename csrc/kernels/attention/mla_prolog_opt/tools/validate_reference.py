"""Run reference.py on one workload shard and record per-case results."""

from __future__ import annotations

import argparse
import importlib.util
import json
import signal
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


class CaseTimeout(Exception):
    pass


def _timeout(signum, frame):
    raise CaseTimeout("case exceeded 60s")


def load_reference():
    spec = importlib.util.spec_from_file_location("mla_prolog_reference", ROOT / "reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def seed_for(uuid):
    return int.from_bytes(uuid.encode("utf-8"), "little") % (2**31 - 1)


def make_tensor(spec, generator, device):
    kind = spec["type"]
    if kind == "scalar":
        return spec["value"]
    shape = tuple(spec["shape"])
    dtype = spec["dtype"]
    if kind == "literal":
        return torch.tensor(spec["value"], dtype=getattr(torch, dtype), device=device)
    low = spec.get("low", -0.5)
    high = spec.get("high", 0.5)
    values = torch.empty(shape, dtype=torch.float32).uniform_(low, high, generator=generator)
    if dtype == "float8_e4m3fn":
        return values.to(torch.float8_e4m3fn).to(device)
    if dtype == "float8_e8m0fnu":
        exponents = torch.randint(120, 136, shape, generator=generator, dtype=torch.uint8)
        return exponents.view(torch.float8_e8m0fnu).to(device)
    torch_dtype = getattr(torch, dtype)
    return values.to(torch_dtype).to(device)


def _cache_regions_finite(cache):
    if cache.numel() == 0:
        return True
    raw = cache.view(torch.uint8).view(-1, cache.shape[-1])
    kv = raw[:, :512].contiguous().view(torch.float8_e4m3fn)
    kr = raw[:, 512:640].contiguous().view(torch.bfloat16)
    scales = raw[:, 640:656].contiguous().view(torch.float32)
    return finite(kv) and finite(kr) and finite(scales)


def finite(tensor):
    if tensor.numel() == 0:
        return True
    if tensor.dtype == torch.float8_e8m0fnu:
        bits = tensor.view(torch.uint8).to(torch.float32)
        tensor = torch.pow(torch.tensor(2.0, dtype=torch.float32, device=tensor.device), bits - 127.0)
    elif tensor.dtype == torch.float8_e4m3fn:
        tensor = tensor.float()
    return bool(torch.isfinite(tensor).all())


def same(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if left.numel() == 0:
        return True
    return bool(torch.equal(left.view(torch.uint8), right.view(torch.uint8)))


def check_case(module, row, device):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed_for(row["uuid"]))
    values = [make_tensor(row["inputs"][name], generator, device) for name in row["inputs"]]
    signal.alarm(60)
    try:
        first = module.run(*values)
        second = module.run(*values)
    finally:
        signal.alarm(0)
    names = list(json.loads((ROOT / "definition.json").read_text(encoding="utf-8"))["outputs"])
    if len(first) != len(names):
        raise AssertionError(f"output count {len(first)}")
    for name, item in zip(names, first):
        if name == "kv_cache":
            if not _cache_regions_finite(item):
                raise AssertionError("non-finite cache region")
            continue
        if not finite(item):
            raise AssertionError(f"non-finite output {name}")
    for left, right in zip(first, second):
        if not same(left, right):
            raise AssertionError("reference is not deterministic")
    query, query_rope, cache, kr, scale_q, query_norm, scale_norm = first
    tokens = row["inputs"]["token_x"]["shape"][0]
    heads = row["inputs"]["weight_uk"]["shape"][0]
    low_rank = row["inputs"]["gamma_cq"]["shape"][0]
    layout = int(row["inputs"]["query_layout"]["value"])
    if layout == 0:
        if query.shape != (tokens, heads, 512) or query_rope.shape != (tokens, heads, 64):
            raise AssertionError(f"split shapes {query.shape} {query_rope.shape}")
    else:
        if query.shape != (tokens, heads, 576) or query_rope.numel() != 0:
            raise AssertionError(f"merged shapes {query.shape} {query_rope.shape}")
    if query_norm.shape != (tokens, low_rank) or scale_norm.shape != (tokens, low_rank // 32):
        raise AssertionError("query_norm shape")
    if scale_q.numel() != 0 or kr.numel() != 0:
        raise AssertionError("unused outputs are not empty")
    index = values[11]
    if tokens and int(index.min()) < 0:
        flat_in = values[9].view(torch.uint8).view(-1, 656)
        flat_out = cache.view(torch.uint8).view(-1, 656)
        written = {int(item) for item in index.tolist() if int(item) >= 0}
        for row_id in range(flat_in.shape[0]):
            if row_id in written:
                continue
            if not torch.equal(flat_in[row_id], flat_out[row_id]):
                raise AssertionError(f"unwritten cache row {row_id} changed")
    return {"uuid": row["uuid"], "status": "passed", "shapes": [list(item.shape) for item in first]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, _timeout)
    module = load_reference()
    rows = load_rows(args.workload)
    selected = rows[args.offset : args.offset + args.limit if args.limit else None]
    results = []
    for row in selected:
        try:
            results.append(check_case(module, row, args.device))
        except Exception as exc:
            results.append(
                {
                    "uuid": row["uuid"],
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace": traceback.format_exc(limit=8),
                }
            )
    payload = {
        "device": args.device,
        "passed": sum(item["status"] == "passed" for item in results),
        "failed": sum(item["status"] == "failed" for item in results),
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": payload["passed"], "failed": payload["failed"], "output": str(output)}))
    return 0 if payload["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
