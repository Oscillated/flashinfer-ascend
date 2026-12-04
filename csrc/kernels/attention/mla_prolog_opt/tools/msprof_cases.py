"""Collect one msprof text export per workload case.

torch_npu.profiler drives msprof with Level1 and PipeUtilization and writes
kernel_details.csv, the same table msprof exports for pipe ratios.
"""

from __future__ import annotations

import csv
import importlib.util
import signal
import sys
from pathlib import Path

import torch
import torch_npu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import mla_prolog as op

OUT = ROOT / "evidence" / "msprof-baseline"
COLS = (
    "Duration(us)",
    "aic_mac_time(us)",
    "aic_mac_ratio",
    "aic_mte1_time(us)",
    "aic_mte1_ratio",
    "aic_mte2_time(us)",
    "aic_mte2_ratio",
    "aic_fixpipe_time(us)",
    "aic_fixpipe_ratio",
    "aic_scalar_time(us)",
    "aic_scalar_ratio",
    "aiv_vec_time(us)",
    "aiv_vec_ratio",
    "aiv_scalar_time(us)",
    "aiv_scalar_ratio",
    "aiv_mte2_time(us)",
    "aiv_mte2_ratio",
    "aiv_mte3_time(us)",
    "aiv_mte3_ratio",
    "cube_utilization(%)",
    "Block Num",
    "Mix Block Num",
)


class CaseTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise CaseTimeout("case exceeded 120s")


def _helper():
    spec = importlib.util.spec_from_file_location(
        "validate_reference", ROOT / "tools" / "validate_reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile_kernel(launch, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        export_type=[torch_npu.profiler.ExportType.Text],
        data_simplification=True,
    )
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        schedule=torch_npu.profiler.schedule(
            wait=0, warmup=1, active=1, repeat=1, skip_first=1
        ),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out_dir)),
        experimental_config=exp_cfg,
    ) as prof:
        for _ in range(3):
            launch()
            prof.step()
    torch.npu.synchronize()
    found = list(out_dir.rglob("kernel_details.csv"))
    return found[0] if found else None


def kernel_row(csv_path: Path):
    if csv_path is None:
        return None
    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    hits = [row for row in rows if "mla_prolog" in (row.get("Name") or "")]
    if not hits:
        return None
    return max(hits, key=lambda row: float(row.get("Duration(us)") or 0))


def main():
    helper = _helper()
    rows = helper.load_rows(ROOT / "workload.jsonl")
    summary = OUT / "summary.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGALRM, _alarm)
    with summary.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["uuid", "status", "kernel_csv", *COLS])
        for row in rows:
            uuid = row["uuid"]
            signal.alarm(120)
            status = "ok"
            picked = None
            csv_path = None
            try:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(helper.seed_for(uuid))
                values = [
                    helper.make_tensor(row["inputs"][name], generator, "npu:0")
                    for name in row["inputs"]
                ]
                op.run(*values)
                torch.npu.synchronize()
                csv_path = profile_kernel(lambda: op.run(*values), OUT / uuid)
                picked = kernel_row(csv_path)
                if picked is None:
                    status = "no-kernel"
            except CaseTimeout:
                status = "timeout"
            except Exception as exc:
                status = f"error:{type(exc).__name__}:{exc}"
            finally:
                signal.alarm(0)
            fields = [""] * len(COLS)
            if picked is not None:
                fields = [picked.get(col, "") for col in COLS]
            rel = ""
            if csv_path is not None:
                rel = str(csv_path.relative_to(ROOT))
            writer.writerow([uuid, status, rel, *fields])
            handle.flush()
            print(uuid, status, fields[0], flush=True)


if __name__ == "__main__":
    main()
