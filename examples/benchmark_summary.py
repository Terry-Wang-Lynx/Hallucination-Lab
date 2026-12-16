"""Standalone stdlib timing and benchmark metrics JSON summary/comparison tool.

Pure Python standard library (zero AF3, JAX, or model imports). Summarizes
benchmark metrics JSON files, compares same-schema datasets, and provides
lightweight generic process and stage timing helpers.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
import contextlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
from typing import Any

_GB = 1_000_000_000.0
_MIB = 1024.0


def host_vmhwm_kb() -> int:
    """Return current process host memory high-water mark in KiB."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    rss_div = 1024 if sys.platform == "darwin" else 1
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) // rss_div


@contextlib.contextmanager
def stage_timer(records: list[dict[str, Any]], name: str) -> Iterator[dict[str, Any]]:
    """Record wall time and host high-water RSS for a named Python code block."""
    rec: dict[str, Any] = {"name": name}
    t0 = time.perf_counter()
    try:
        yield rec
    finally:
        rec["wall_s"] = time.perf_counter() - t0
        rec["host_vmhwm_kb"] = host_vmhwm_kb()
        records.append(rec)


def _stats(samples: Sequence[float]) -> dict[str, Any]:
    vals = [float(x) for x in samples]
    if not vals or any(x <= 0.0 for x in vals):
        raise ValueError("Latency samples must be non-empty positive numbers.")
    total = sum(vals)
    med = float(statistics.median(vals))
    return {
        "n": len(vals),
        "sum_s": total,
        "mean_s": total / len(vals),
        "median_s": med,
        "min_s": min(vals),
        "max_s": max(vals),
        "agg_rate": len(vals) / total,
        "inv_med_rate": 1.0 / med,
    }


def time_command(argv: Sequence[str], repeats: int = 1) -> dict[str, Any]:
    """Measure launch-to-exit wall time and child peak RSS for a generic command."""
    if not argv or repeats < 1:
        raise ValueError("Provide a non-empty command and repeats >= 1.")
    rss_div = 1024 if sys.platform == "darwin" else 1
    runs: list[dict[str, Any]] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        with subprocess.Popen(
            list(argv),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as proc:
            if hasattr(os, "wait4"):
                _, status, rusage = os.wait4(proc.pid, 0)
                rc = os.waitstatus_to_exitcode(status)
                proc.returncode = rc
                rss_kb: int | None = int(rusage.ru_maxrss) // rss_div
            else:
                rc = proc.wait()
                rss_kb = None
        runs.append(
            {
                "returncode": int(rc),
                "wall_s": time.perf_counter() - t0,
                "max_rss_kb": rss_kb,
            }
        )
    rss_vals = [r["max_rss_kb"] for r in runs if r["max_rss_kb"] is not None]
    return {
        "argv": list(argv),
        "all_zero_exit": all(r["returncode"] == 0 for r in runs),
        "runs": runs,
        "summary": _stats([r["wall_s"] for r in runs]),
        "peak_child_rss_mib": (max(rss_vals) / _MIB) if rss_vals else None,
    }


def _mem(mem: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "gpu_bfc_gb": int(mem["jax_peak_bytes_in_use"]) / _GB,
        "gpu_smi_mib": int(mem["nvidia_smi_peak_mib"]),
        "host_mib": int(mem["host_vmhwm_kb"]) / _MIB,
    }


def summarize(data: Mapping[str, Any]) -> dict[str, Any]:
    """Independently recompute all key baseline columns from sanitized numeric data."""
    if int(data.get("schema_version", -1)) != 1:
        raise ValueError(f"Unsupported schema_version: {data.get('schema_version')!r}")
    cases: list[dict[str, Any]] = []
    for c in data["cases"]:
        vt = int(c["valid_tokens"])
        bt = int(c["bucket_tokens"])
        ev = c["eval_probe"]
        tr = c["traj_probe"]
        cli = c["cli"]
        ev_s = _stats(ev["steady_latencies_s"])
        ev_cc = ev["cold_compile_events"]
        cr = cli["cold_run"]

        cold_commits = tr["cold_4step"]["per_commit"]
        c0 = next(x for x in cold_commits if int(x["commit_seq"]) == 0)
        s0 = next(x for x in cold_commits if int(x["commit_seq"]) == 1)
        w_steps = [
            x
            for wp in tr["warm_passes"]
            for x in wp["per_commit"]
            if int(x["commit_seq"]) > 0
        ]
        w_s = _stats([x["wall_s"] for x in w_steps])
        w_hits = sum(bool(x["cache_hit"]) for x in w_steps)
        if w_hits == 0:
            regime = "all_miss"
        elif w_hits == len(w_steps):
            regime = "all_hit"
        else:
            regime = "mixed"

        tr_start = float(tr["startup_s"]["total_to_ready_s"])
        tr_cold = float(tr["cold_4step"]["total_in_memory_wall_s"])
        cr_subproc = cr.get("subprocess_wall_s")
        cr_hits = sum(bool(h) for h in cr["cache_hits"])

        cases.append(
            {
                "case_id": c["case_id"],
                "label": c["label"],
                "valid_tokens": vt,
                "bucket_tokens": bt,
                "num_msa": int(c["num_msa"]),
                "startup": {
                    "import_ms": float(c["import_probe"]["import_s"]) * 1000.0,
                    **{k: float(v) for k, v in ev["startup_s"].items()},
                },
                "eval": {
                    "cold_wall_s": float(ev["cold_first_call_wall_s"]),
                    "main_compile_s": float(ev["main_backend_compile_s"]),
                    "compile_trace_s": float(ev_cc["jaxpr_trace_s"]),
                    "compile_mlir_s": float(ev_cc["mlir_lower_s"]),
                    "compile_backend_s": float(ev_cc["backend_compile_s"]),
                    "zero_compile": all(
                        int(x) == 0 for x in ev["steady_compile_event_counts"]
                    ),
                    **ev_s,
                    "valid_tok_s": vt * ev_s["agg_rate"],
                    "bucket_tok_s": bt * ev_s["agg_rate"],
                    **_mem(ev["memory"]),
                },
                "traj": {
                    "cold_startup_s": tr_start,
                    "cold_4step_s": tr_cold,
                    "cold_total_s": tr_start + tr_cold,
                    "c0_wall_s": float(c0["wall_s"]),
                    "c0_be_s": float(c0["backend_compile_s"]),
                    "s0_wall_s": float(s0["wall_s"]),
                    "s0_be_s": float(s0["backend_compile_s"]),
                    "zero_compile": all(
                        int(x["compile_event_count"]) == 0 for x in w_steps
                    ),
                    **w_s,
                    "valid_tok_s": vt * w_s["agg_rate"],
                    "bucket_tok_s": bt * w_s["agg_rate"],
                    "cache_hits": f"{w_hits}/{len(w_steps)}",
                    "cache_regime": regime,
                    **_mem(tr["memory"]),
                },
                "cli": {
                    "run_engine_s": float(cr["engine_wall_s"]),
                    "run_subproc_s": None if cr_subproc is None else float(cr_subproc),
                    "run_host_mib": int(cr["max_rss_kb"]) / _MIB,
                    "run_gpu_bfc_gb": int(cr["jax_peak_bytes_in_use"]) / _GB,
                    "run_cache_hits": f"{cr_hits}/{len(cr['cache_hits'])}",
                    "score_subproc_s": float(cli["cold_score"]["subprocess_wall_s"]),
                    "export_json_s": float(cli["export"]["json_wall_s"]),
                    "export_md_s": float(cli["export"]["markdown_wall_s"]),
                    "extra_runs": [
                        {
                            "label": r["label"],
                            "subproc_s": float(r["subprocess_wall_s"]),
                            "engine_s": float(r["engine_wall_s"]),
                        }
                        for r in cli.get("extra_cli_runs", [])
                    ],
                },
            }
        )
    return {
        "dataset_id": data.get("dataset_id", ""),
        "cases": cases,
    }


def _index_cases(
    cases: Sequence[Mapping[str, Any]],
    role: str,
) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    duplicates: list[str] = []
    for case in cases:
        cid = case["case_id"]
        if cid in indexed:
            duplicates.append(str(cid))
        else:
            indexed[cid] = case
    if duplicates:
        raise ValueError(f"Duplicate case_id in {role}: {sorted(set(duplicates))}")
    if not indexed:
        raise ValueError(f"No cases in {role}.")
    return indexed


def compare(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Compare two same-schema datasets by case_id (speedup > 1 means faster candidate)."""
    b_map = _index_cases(summarize(baseline)["cases"], "baseline")
    c_map = _index_cases(summarize(candidate)["cases"], "candidate")
    missing = sorted(set(b_map) - set(c_map))
    extra = sorted(set(c_map) - set(b_map))
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing in candidate: {missing}")
        if extra:
            details.append(f"extra in candidate: {extra}")
        raise ValueError(
            "Mismatched case_id sets between baseline and candidate "
            f"({'; '.join(details)})."
        )

    rows: list[dict[str, Any]] = []
    for cid, b in b_map.items():
        c = c_map[cid]
        rows.append(
            {
                "case_id": cid,
                "label": b["label"],
                "eval_med_speedup_x": b["eval"]["median_s"] / c["eval"]["median_s"],
                "warm8_med_speedup_x": b["traj"]["median_s"] / c["traj"]["median_s"],
                "warm8_tput_ratio_x": c["traj"]["agg_rate"] / b["traj"]["agg_rate"],
                "cold_total_speedup_x": (
                    b["traj"]["cold_total_s"] / c["traj"]["cold_total_s"]
                ),
                "cli_run_speedup_x": b["cli"]["run_engine_s"] / c["cli"]["run_engine_s"],
                "gpu_bfc_gb_delta": c["traj"]["gpu_bfc_gb"] - b["traj"]["gpu_bfc_gb"],
                "gpu_smi_mib_delta": (
                    c["traj"]["gpu_smi_mib"] - b["traj"]["gpu_smi_mib"]
                ),
                "host_mib_delta": c["traj"]["host_mib"] - b["traj"]["host_mib"],
                "cache_regime": (
                    f"{b['traj']['cache_regime']} -> {c['traj']['cache_regime']}"
                ),
                "zero_compile_ok": all(
                    (
                        b["eval"]["zero_compile"],
                        c["eval"]["zero_compile"],
                        b["traj"]["zero_compile"],
                        c["traj"]["zero_compile"],
                    )
                ),
            }
        )
    return {
        "baseline": baseline.get("dataset_id", ""),
        "candidate": candidate.get("dataset_id", ""),
        "cases": rows,
    }


def _print_summary(res: Mapping[str, Any]) -> None:
    print(f"Dataset: {res['dataset_id']} (separate subprocess metrics are non-additive)")
    for c in res["cases"]:
        st = c["startup"]
        ev = c["eval"]
        tr = c["traj"]
        cli = c["cli"]
        print(
            f"\n[{c['label']}] tokens={c['valid_tokens']}/{c['bucket_tokens']} "
            f"num_msa={c['num_msa']}"
        )
        print(
            f"  startup : import={st['import_ms']:.2f}ms | "
            f"eval_ready={st['total_to_ready_s']:.3f}s "
            f"(imp={st['import_s']:.3f} init={st['backend_init_s']:.3f} "
            f"prep={st['input_prepare_s']:.3f} wt={st['weights_adapter_s']:.3f})"
        )
        print(
            f"  eval    : cold={ev['cold_wall_s']:.3f}s "
            f"(main_be={ev['main_compile_s']:.3f}s, "
            f"sums={ev['compile_trace_s']:.3f}/{ev['compile_mlir_s']:.3f}/"
            f"{ev['compile_backend_s']:.3f}s) | "
            f"warm5 med={ev['median_s']:.4f}s mean={ev['mean_s']:.4f}s "
            f"({ev['min_s']:.4f}-{ev['max_s']:.4f}s) "
            f"agg={ev['agg_rate']:.4f}/s "
            f"({ev['valid_tok_s']:.1f}/{ev['bucket_tok_s']:.1f} tok/s) "
            f"1/med={ev['inv_med_rate']:.4f} 0c={ev['zero_compile']} | "
            f"mem={ev['gpu_bfc_gb']:.3f}GB/{ev['gpu_smi_mib']}MiB "
            f"host={ev['host_mib']:.1f}MiB"
        )
        print(
            f"  traj    : cold_total={tr['cold_total_s']:.2f}s "
            f"({tr['cold_startup_s']:.2f}+{tr['cold_4step_s']:.2f}s) "
            f"c0={tr['c0_wall_s']:.2f}s(be={tr['c0_be_s']:.2f}s) "
            f"s0={tr['s0_wall_s']:.2f}s(be={tr['s0_be_s']:.2f}s) | "
            f"warm8 sum={tr['sum_s']:.4f}s med={tr['median_s']:.4f}s "
            f"mean={tr['mean_s']:.4f}s ({tr['min_s']:.4f}-{tr['max_s']:.4f}s) "
            f"agg={tr['agg_rate']:.4f}/s "
            f"({tr['valid_tok_s']:.1f}/{tr['bucket_tok_s']:.1f} tok/s) "
            f"1/med={tr['inv_med_rate']:.4f} 0c={tr['zero_compile']} "
            f"cache={tr['cache_hits']}({tr['cache_regime']}) | "
            f"mem={tr['gpu_bfc_gb']:.3f}GB/{tr['gpu_smi_mib']}MiB "
            f"host={tr['host_mib']:.1f}MiB"
        )
        print(
            f"  cli     : run_engine={cli['run_engine_s']:.2f}s "
            f"host={cli['run_host_mib']:.1f}MiB "
            f"gpu={cli['run_gpu_bfc_gb']:.3f}GB "
            f"cache={cli['run_cache_hits']} | "
            f"score_subproc={cli['score_subproc_s']:.2f}s | "
            f"export json={cli['export_json_s']:.3f}s md={cli['export_md_s']:.3f}s"
        )
        if cli["extra_runs"]:
            ext = ", ".join(
                f"{r['label']}:{r['subproc_s']:.2f}s({r['engine_s']:.2f}s eng)"
                for r in cli["extra_runs"]
            )
            print(f"  cli_ext : {ext}")


def _print_compare(res: Mapping[str, Any]) -> None:
    for r in res["cases"]:
        print(
            f"[{r['label']}] "
            f"eval={r['eval_med_speedup_x']:.3f}x "
            f"warm8={r['warm8_med_speedup_x']:.3f}x "
            f"tput={r['warm8_tput_ratio_x']:.3f}x "
            f"cold={r['cold_total_speedup_x']:.3f}x "
            f"cli={r['cli_run_speedup_x']:.3f}x "
            f"gpu={r['gpu_bfc_gb_delta']:+.3f}GB/{r['gpu_smi_mib_delta']:+d}MiB "
            f"host={r['host_mib_delta']:+.1f}MiB "
            f"cache=({r['cache_regime']}) "
            f"0c={r['zero_compile_ok']}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        split_at = raw.index("--")
        raw, cmd_args = raw[:split_at], raw[split_at + 1:]
    else:
        cmd_args = []

    parser = argparse.ArgumentParser(
        description="Stdlib timing and benchmark metrics JSON summary/comparison tool."
    )
    parser.add_argument(
        "metrics",
        nargs="?",
        type=Path,
        default=None,
        help="Path to a benchmark metrics JSON file.",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        help="Candidate metrics JSON file to compare against metrics.",
    )
    parser.add_argument(
        "--time-cmd",
        action="store_true",
        help="Time a command passed after `--`.",
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(raw)

    if args.time_cmd:
        if not cmd_args:
            parser.error("--time-cmd requires a command after `--`")
        res = time_command(cmd_args, repeats=args.repeats)
        if args.as_json:
            print(json.dumps(res, indent=2))
        else:
            rss = (
                "n/a"
                if res["peak_child_rss_mib"] is None
                else f"{res['peak_child_rss_mib']:.1f}MiB"
            )
            s = res["summary"]
            print(
                f"n={s['n']} med={s['median_s']:.4f}s mean={s['mean_s']:.4f}s "
                f"rss={rss} ok={res['all_zero_exit']}"
            )
        return 0 if res["all_zero_exit"] else 1

    if args.metrics is None:
        if args.compare is not None:
            parser.error("Provide a baseline metrics JSON file when using --compare.")
        parser.print_help()
        return 0

    base = json.loads(args.metrics.read_text(encoding="utf-8"))
    if args.compare is not None:
        cand = json.loads(args.compare.read_text(encoding="utf-8"))
        res = compare(base, cand)
        if args.as_json:
            print(json.dumps(res, indent=2))
        else:
            _print_compare(res)
        return 0

    res = summarize(base)
    if args.as_json:
        print(json.dumps(res, indent=2))
    else:
        _print_summary(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
