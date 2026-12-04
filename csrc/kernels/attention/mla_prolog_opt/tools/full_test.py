"""Shard a workload and compare candidate run() to reference under each case tolerance."""

from __future__ import annotations

import importlib.util
import json
import signal
import sys
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import reference
from mla_prolog import run


class CaseTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise CaseTimeout("case exceeded 60s")


def _helper():
    spec = importlib.util.spec_from_file_location("validate_reference", ROOT / "tools" / "validate_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _decode_e8m0(tensor):
    bits = tensor.view(torch.uint8).to(torch.float32)
    return torch.pow(torch.tensor(2.0, dtype=torch.float32, device=tensor.device), bits - 127.0)


def _cache_views(cache):
    raw = cache.view(torch.uint8).view(-1, cache.shape[-1])
    return (
        raw[:, :512].contiguous().view(torch.float8_e4m3fn).float(),
        raw[:, 512:640].contiguous().view(torch.bfloat16).float(),
        raw[:, 640:656].contiguous().view(torch.float32),
    )


def cache_untouched(candidate, reference, index):
    if candidate.shape != reference.shape or candidate.dtype != reference.dtype:
        return False
    width = candidate.shape[-1]
    left = candidate.view(torch.uint8).reshape(-1, width)
    right = reference.view(torch.uint8).reshape(-1, width)
    same = (left == right).all(dim=1)
    same[index[index >= 0]] = True
    return bool(same.all())


def _band(left, right, tol):
    if left.shape != right.shape:
        return False, f"shape {tuple(left.shape)} vs {tuple(right.shape)}"
    if left.numel() == 0:
        return True, "empty"
    if not bool(torch.isfinite(left).all() and torch.isfinite(right).all()):
        return False, "nonfinite"
    err = (left - right).abs()
    allow = tol["max_atol"] + tol["max_rtol"] * right.abs()
    matched = float((err <= allow).float().mean())
    worst = float(err.max())
    cap = tol["max_error_cap"]
    ok = matched >= tol["required_matched_ratio"] and (cap is None or worst <= cap)
    return ok, f"matched={matched:.6f} max={worst:.4g}"


def _pair(name, cand, ref, tols):
    if cand.shape != ref.shape or cand.dtype != ref.dtype:
        return False, f"shape/dtype {tuple(cand.shape)} {cand.dtype} vs {tuple(ref.shape)} {ref.dtype}"
    if cand.numel() == 0:
        return True, "empty"
    if name == "kv_cache":
        ck, cr, cs = _cache_views(cand)
        bk, br, bs = _cache_views(ref)
        notes = []
        ok = True
        for label, left, right, tol in (
            ("kv", ck, bk, tols["kv_cache"]),
            ("kr", cr, br, tols["query"]),
            ("scale", cs, bs, tols["dequant_scale_q_norm"]),
        ):
            piece, note = _band(left, right, tol)
            ok = ok and piece
            notes.append(f"{label} {note} ok={piece}")
        return ok, "; ".join(notes)
    if cand.dtype == torch.float8_e4m3fn:
        left, right = cand.float(), ref.float()
    elif cand.dtype == torch.float8_e8m0fnu:
        left, right = _decode_e8m0(cand), _decode_e8m0(ref)
    else:
        left, right = cand.float(), ref.float()
    return _band(left, right, tols[name])


def main():
    offset = int(sys.argv[1])
    limit = int(sys.argv[2])
    output = Path(sys.argv[3])
    helper = _helper()
    rows = helper.load_rows(ROOT / "workload.jsonl")[offset : offset + limit]
    signal.signal(signal.SIGALRM, _alarm)
    results = []
    for row in rows:
        uuid = row["uuid"]
        try:
            signal.alarm(60)
            generator = torch.Generator(device="cpu")
            generator.manual_seed(helper.seed_for(uuid))
            values = [helper.make_tensor(row["inputs"][name], generator, "npu:0") for name in row["inputs"]]
            base = reference.run(*values)
            cand = run(*values)
            names = (
                "query",
                "query_rope",
                "kv_cache",
                "kr_cache",
                "dequant_scale_q_nope",
                "query_norm",
                "dequant_scale_q_norm",
            )
            notes = []
            ok = True
            for name, left, right in zip(names, cand, base):
                piece, note = _pair(name, left, right, row["tolerance"])
                ok = ok and piece
                notes.append(f"{name}: {note}")
            untouched = cache_untouched(cand[2], base[2], values[11])
            notes.append(f"untouched cache bytes: {'equal' if untouched else 'changed'}")
            ok = ok and untouched
            results.append({"uuid": uuid, "status": "passed" if ok else "failed", "detail": " | ".join(notes)})
            print(uuid, results[-1]["status"])
        except Exception as exc:
            signal.alarm(0)
            results.append({"uuid": uuid, "status": "failed", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=6)})
            print(uuid, "failed", type(exc).__name__)
        finally:
            signal.alarm(0)
    payload = {
        "offset": offset,
        "limit": limit,
        "passed": sum(item["status"] == "passed" for item in results),
        "failed": sum(item["status"] == "failed" for item in results),
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": payload["passed"], "failed": payload["failed"], "output": str(output)}))
    return 0 if payload["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
