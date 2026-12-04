"""Freeze definition.json, workload.jsonl and workload_dev.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 128
HCKV = 512
DR = 64

TOL_BF16 = {
    "max_atol": 0.7,
    "max_rtol": 0.05,
    "required_matched_ratio": 0.99,
    "max_error_cap": 1024.0,
    "allow_negative_inf": False,
}
TOL_FP8 = {
    "max_atol": 1.0,
    "max_rtol": 0.05,
    "required_matched_ratio": 0.99,
    "max_error_cap": 32.0,
    "allow_negative_inf": False,
}
TOL_SCALE = {
    "max_atol": 1.0e-5,
    "max_rtol": 1.0e-5,
    "required_matched_ratio": 1.0,
    "max_error_cap": 1.0e-4,
    "allow_negative_inf": False,
}


def slots(tokens, batch, negative):
    if tokens == 0:
        return [], 1
    batch = max(1, min(batch, tokens))
    counts = [tokens // batch] * batch
    for i in range(tokens % batch):
        counts[i] += 1
    index = []
    cursor = 0
    for count in counts:
        base = cursor * BLOCK
        index.extend(base + i for i in range(count))
        cursor += (count + BLOCK - 1) // BLOCK
    if negative and index:
        index[0] = -1
    return index, max(cursor, 1)


def case(**kwargs):
    tokens = kwargs["tokens"]
    batch = kwargs["batch"]
    heads = kwargs["heads"]
    hidden = kwargs["hidden"]
    low_rank = kwargs["low_rank"]
    head_dim = kwargs["head_dim"]
    layout = kwargs["query_layout"]
    weight_layout = kwargs.get("weight_layout", 0)
    eps_cq = kwargs.get("eps_cq", 1.0e-5)
    eps_ckv = kwargs.get("eps_ckv", 1.0e-5)
    qc = kwargs.get("qc_qr_scale", 1.0)
    kc = kwargs.get("kc_scale", 1.0)
    negative = kwargs.get("negative", False)
    index, needed = slots(tokens, batch, negative)
    blocks = kwargs.get("blocks") or needed
    up = heads * (head_dim + DR)

    def rnd(shape, dtype, low=-0.5, high=0.5):
        return {"type": "random", "shape": list(shape), "dtype": dtype, "low": low, "high": high}

    def lit(shape, dtype, value):
        return {"type": "literal", "shape": list(shape), "dtype": dtype, "value": value}

    def weight(rows, cols):
        if weight_layout == 0:
            return rnd((rows, cols), "float8_e4m3fn")
        return rnd((cols // 32, rows // 16, 16, 32), "float8_e4m3fn")

    inputs = {
        "token_x": rnd((tokens, hidden), "float8_e4m3fn"),
        "weight_dq": weight(hidden, low_rank),
        "weight_uq_qr": weight(low_rank, up),
        "weight_uk": rnd((heads, head_dim, HCKV), "bfloat16", -0.05, 0.05),
        "weight_dkv_kr": weight(hidden, HCKV + DR),
        "gamma_cq": rnd((low_rank,), "bfloat16", 0.5, 1.5),
        "gamma_ckv": rnd((HCKV,), "bfloat16", 0.5, 1.5),
        "rope_sin": rnd((tokens, DR), "bfloat16", -1.0, 1.0),
        "rope_cos": rnd((tokens, DR), "bfloat16", -1.0, 1.0),
        "kv_cache": rnd((blocks, BLOCK, 1, 656), "float8_e4m3fn"),
        "kr_cache": rnd((0,), "bfloat16"),
        "cache_index": lit((tokens,), "int64", index),
        "scale_x": rnd((tokens, hidden // 32), "float8_e8m0fnu"),
        "scale_w_dq": rnd((low_rank, hidden // 32), "float8_e8m0fnu"),
        "scale_w_uq_qr": rnd((up, low_rank // 32), "float8_e8m0fnu"),
        "scale_w_dkv_kr": rnd((HCKV + DR, hidden // 32), "float8_e8m0fnu"),
        "eps_cq": {"type": "scalar", "value": eps_cq},
        "eps_ckv": {"type": "scalar", "value": eps_ckv},
        "qc_qr_scale": {"type": "scalar", "value": qc},
        "kc_scale": {"type": "scalar", "value": kc},
        "query_layout": {"type": "scalar", "value": layout},
        "weight_layout": {"type": "scalar", "value": weight_layout},
    }
    row = {
        "uuid": kwargs["uuid"],
        "axes": None,
        "origin": kwargs["origin"],
        "inputs": inputs,
        "tolerance": {
            "query": TOL_BF16,
            "query_rope": TOL_BF16,
            "kv_cache": TOL_FP8,
            "kr_cache": TOL_BF16,
            "dequant_scale_q_nope": TOL_SCALE,
            "query_norm": TOL_FP8,
            "dequant_scale_q_norm": TOL_SCALE,
        },
    }
    if kwargs["origin"] == "user":
        row["source"] = kwargs["uuid"]
    return row


def main():
    rows = []
    for tokens in (1, 32, 64, 128, 256):
        for batch in (1, 64):
            blocks = 5388 if (tokens, batch) == (128, 1) else None
            rows.append(
                case(
                    uuid=f"dcp-t{tokens}-b{batch}",
                    origin="user",
                    tokens=tokens,
                    batch=batch,
                    heads=12,
                    hidden=7168,
                    low_rank=1536,
                    head_dim=128,
                    query_layout=0,
                    blocks=blocks,
                )
            )
    for tokens in (1, 32, 96):
        for batch in (1, 24):
            blocks = 11136 if (tokens, batch) == (32, 1) else None
            rows.append(
                case(
                    uuid=f"ltp-t{tokens}-b{batch}",
                    origin="user",
                    tokens=tokens,
                    batch=batch,
                    heads=96,
                    hidden=7168,
                    low_rank=1536,
                    head_dim=128,
                    query_layout=1,
                    blocks=blocks,
                )
            )
    extra = [
        ("gen-t7", 7, 1, 12, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-t16", 16, 1, 12, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-t127", 127, 1, 12, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-t129", 129, 1, 12, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-n1", 8, 1, 1, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-n8", 8, 1, 8, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-n16", 8, 1, 16, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-n32", 8, 1, 32, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-n64", 8, 1, 64, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-n128", 8, 1, 128, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-he1024", 8, 1, 4, 1024, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-he8192", 4, 1, 4, 8192, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-hcq2048", 8, 1, 4, 7168, 2048, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-d192", 8, 1, 4, 7168, 1536, 192, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-alpha0", 8, 1, 4, 7168, 1536, 128, 0, 0, False, 0.0, 0.0, 1e-5),
        ("gen-alpha-half", 8, 1, 4, 7168, 1536, 128, 0, 0, False, 0.5, 1.5, 1e-5),
        ("gen-eps", 8, 1, 4, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-6),
        ("gen-t0", 0, 1, 12, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-negative", 8, 1, 4, 7168, 1536, 128, 0, 0, True, 1.0, 1.0, 1e-5),
        ("gen-merge-switch", 16, 1, 12, 7168, 1536, 128, 1, 0, False, 1.0, 1.0, 1e-5),
        ("gen-split-switch", 16, 1, 96, 7168, 1536, 128, 0, 0, False, 1.0, 1.0, 1e-5),
        ("gen-nz", 16, 1, 4, 7168, 1536, 128, 0, 1, False, 1.0, 1.0, 1e-5),
    ]
    dev_extra = {
        "gen-t7",
        "gen-t127",
        "gen-n1",
        "gen-n128",
        "gen-he1024",
        "gen-hcq2048",
        "gen-d192",
        "gen-alpha0",
        "gen-alpha-half",
        "gen-eps",
        "gen-t0",
        "gen-negative",
        "gen-merge-switch",
        "gen-split-switch",
        "gen-nz",
    }
    for item in extra:
        uuid, tokens, batch, heads, hidden, low_rank, head_dim, query_layout, weight_layout, negative, qc, kc, eps = item
        rows.append(
            case(
                uuid=uuid,
                origin="agent_supplemented",
                tokens=tokens,
                batch=batch,
                heads=heads,
                hidden=hidden,
                low_rank=low_rank,
                head_dim=head_dim,
                query_layout=query_layout,
                weight_layout=weight_layout,
                negative=negative,
                qc_qr_scale=qc,
                kc_scale=kc,
                eps_cq=eps,
                eps_ckv=eps,
            )
        )
    (ROOT / "workload.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    dev = [row for row in rows if row["origin"] == "user" or row["uuid"] in dev_extra]
    (ROOT / "workload_dev.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dev),
        encoding="utf-8",
    )
    reference = (ROOT / "reference.py").read_text(encoding="utf-8")
    definition = {
        "name": "mla_prolog",
        "op_type": "attention",
        "axes": {},
        "inputs": {
            "token_x": {"shape": None, "dtype": "float8_e4m3fn"},
            "weight_dq": {"shape": None, "dtype": "float8_e4m3fn"},
            "weight_uq_qr": {"shape": None, "dtype": "float8_e4m3fn"},
            "weight_uk": {"shape": None, "dtype": "bfloat16"},
            "weight_dkv_kr": {"shape": None, "dtype": "float8_e4m3fn"},
            "gamma_cq": {"shape": None, "dtype": "bfloat16"},
            "gamma_ckv": {"shape": None, "dtype": "bfloat16"},
            "rope_sin": {"shape": None, "dtype": "bfloat16"},
            "rope_cos": {"shape": None, "dtype": "bfloat16"},
            "kv_cache": {"shape": None, "dtype": "float8_e4m3fn"},
            "kr_cache": {"shape": None, "dtype": "bfloat16"},
            "cache_index": {"shape": None, "dtype": "int64"},
            "scale_x": {"shape": None, "dtype": "float8_e8m0fnu"},
            "scale_w_dq": {"shape": None, "dtype": "float8_e8m0fnu"},
            "scale_w_uq_qr": {"shape": None, "dtype": "float8_e8m0fnu"},
            "scale_w_dkv_kr": {"shape": None, "dtype": "float8_e8m0fnu"},
            "eps_cq": {"shape": None, "dtype": "float32"},
            "eps_ckv": {"shape": None, "dtype": "float32"},
            "qc_qr_scale": {"shape": None, "dtype": "float32"},
            "kc_scale": {"shape": None, "dtype": "float32"},
            "query_layout": {"shape": None, "dtype": "int64"},
            "weight_layout": {"shape": None, "dtype": "int64"},
        },
        "outputs": {
            "query": {"shape": None, "dtype": "bfloat16"},
            "query_rope": {"shape": None, "dtype": "bfloat16"},
            "kv_cache": {"shape": None, "dtype": "float8_e4m3fn"},
            "kr_cache": {"shape": None, "dtype": "bfloat16"},
            "dequant_scale_q_nope": {"shape": None, "dtype": "float32"},
            "query_norm": {"shape": None, "dtype": "float8_e4m3fn"},
            "dequant_scale_q_norm": {"shape": None, "dtype": "float8_e8m0fnu"},
        },
        "reference": reference,
    }
    (ROOT / "definition.json").write_text(json.dumps(definition, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"workload {len(rows)} dev {len(dev)}")


if __name__ == "__main__":
    main()
