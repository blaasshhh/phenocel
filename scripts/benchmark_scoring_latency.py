"""Reproducible S3A latency and RAM benchmark over local PhenoCel v0.1 indices.

Composes ``phenocel.index.ContextIndex`` and ``phenocel.scoring.DualSpaceScorer``
outside ``src/`` to measure, per context in an isolated clean subprocess:
1. Cold load latency and memory footprint via Windows x64 ``PROCESS_MEMORY_COUNTERS_EX``
   (separately reporting stable private RAM ``private_usage_mb`` & ``in_memory_mb``,
   transient CSR->CSC conversion peak ``peak_private_mb`` / ``peak_working_set_mb``,
   and ``working_set_mb`` including faulted ``stage2_lfc.npy`` ``mmap`` pages).
2. Stage 2 ``warmup_stage2()`` latency and post-warmup memory footprint.
3. Mode A (indexed query) latency separating cold first ``stage1_row`` extraction
   (uncached) vs warm repeat execution (memoized ``stage1_row``).
4. Mode B (external discrete signature and continuous LFC map) latency for
   ``top_n in {100, 150}`` and ``stage1_xsum`` / ``stage2_xsum`` including strict
   Pydantic ``MatchResult`` construction (top-25).
5. Mode C (``target_modulators``) latency including strict ``MatchResult`` top-25.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from phenocel.index import ContextIndex, IndexRegistry
from phenocel.schemas import ContextId
from phenocel.scoring import DualSpaceScorer, RankMetric, to_match_results


def measure_process_memory_bytes() -> dict[str, int]:
    """Measure process memory counters via stdlib ``ctypes`` x64 ``PROCESS_MEMORY_COUNTERS_EX``."""
    if sys.platform == "win32":

        class _ProcessMemoryCountersEx(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.GetCurrentProcess.argtypes = []
        h_proc = kernel32.GetCurrentProcess()

        ok = False
        try:
            psapi_fn = ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
            psapi_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            psapi_fn.restype = ctypes.c_int
            ok = bool(psapi_fn(h_proc, ctypes.byref(counters), counters.cb))
        except Exception:
            ok = False
        if not ok:
            try:
                k32_fn = kernel32.K32GetProcessMemoryInfo
                k32_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
                k32_fn.restype = ctypes.c_int
                ok = bool(k32_fn(h_proc, ctypes.byref(counters), counters.cb))
            except Exception:
                ok = False

        if ok:
            return {
                "private_usage_bytes": int(counters.PrivateUsage),
                "peak_private_bytes": int(counters.PeakPagefileUsage),
                "working_set_bytes": int(counters.WorkingSetSize),
                "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
            }
        return {
            "private_usage_bytes": 0,
            "peak_private_bytes": 0,
            "working_set_bytes": 0,
            "peak_working_set_bytes": 0,
        }

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    multiplier = 1 if sys.platform == "darwin" else 1024
    peak_rss = int(usage.ru_maxrss) * multiplier
    return {
        "private_usage_bytes": peak_rss,
        "peak_private_bytes": peak_rss,
        "working_set_bytes": peak_rss,
        "peak_working_set_bytes": peak_rss,
    }


def _bytes_to_mib(n_bytes: int) -> float:
    return float(n_bytes) / float(1024 * 1024)


def _summarize_ms(samples_ms: Sequence[float]) -> dict[str, float | int]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "n_runs": int(arr.size),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def benchmark_single_context(
    context_id: ContextId,
    *,
    index_root: Path | None = None,
    version: str = "v0.1",
    n_repeats: int = 25,
    top_k: int = 25,
) -> dict[str, Any]:
    """Run the full S3A memory and latency benchmark for one context in the current process."""
    reg = IndexRegistry(root=index_root, version=version, offline=True)

    gc.collect()
    mem_before = measure_process_memory_bytes()
    t0 = time.perf_counter()
    idx = ContextIndex.load(context_id, registry=reg, verify_sha256=False)
    cold_load_s = time.perf_counter() - t0
    gc.collect()
    mem_after_load = measure_process_memory_bytes()
    fp_after_load = idx.memory_footprint_bytes()

    scorer = DualSpaceScorer(idx)

    # 1. Mode A: Indexed query (separate cold first extraction vs warm cached stage1_row).
    # In k562_aligned, Mode A screens CRISPRi -> small_molecule candidates (real cross-modality).
    if context_id == "k562_aligned":
        anchor_row = idx.crispr_row("ABL1")
        mode_a_modalities: tuple[Literal["small_molecule"], ...] | None = ("small_molecule",)
        cold_probe_rows = [
            idx.crispr_row(g)
            for g in (
                "ABL1",
                "BCR",
                "HDAC1",
                "HDAC2",
                "MTOR",
                "MYC",
                "HSP90AA1",
                "PSMB5",
                "TOP2A",
                "AURKB",
            )
        ]
    else:
        anchor_row = idx.resolve("imatinib")
        mode_a_modalities = None
        cold_probe_rows = [
            int(r) for r in np.linspace(0, idx.n_perturbations - 1, 10, dtype=np.int64)
        ]

    # Pre-load null quantiles so Mode A cold measurement isolates stage1_row extraction.
    _ = idx.null_quantiles("stage1_xsum_n150")
    _ = idx.null_promiscuity("stage1_xsum_n150")
    _ = idx.null_quantiles("stage1_xsum_n100")
    _ = idx.null_promiscuity("stage1_xsum_n100")

    mode_a_cold_extract_ms: list[float] = []
    mode_a_cold_e2e_ms: list[float] = []
    for row in cold_probe_rows:
        idx.clear_stage1_row_cache()
        t_ext0 = time.perf_counter()
        q_cold = scorer.indexed_query(row)
        t_ext1 = time.perf_counter()
        res_cold = scorer.search(
            q_cold,
            direction="mimic",
            rank_metric="stage1_xsum",
            top_n=150,
            top_k=top_k,
            modalities=mode_a_modalities,
        )
        _ = to_match_results(idx, res_cold)
        t_ext2 = time.perf_counter()
        mode_a_cold_extract_ms.append((t_ext1 - t_ext0) * 1000.0)
        mode_a_cold_e2e_ms.append((t_ext2 - t_ext0) * 1000.0)

    # Warm Mode A (memoized stage1_row): separate pure search_core vs full E2E + MatchResult.
    idx.clear_stage1_row_cache()
    q_anchor_prebuilt = scorer.indexed_query(anchor_row)
    mode_a_warm: dict[str, Any] = {}
    for top_n in (100, 150):
        # Prime top-k Stage 2 row stats for steady-state measurement.
        res_prime = scorer.search(
            q_anchor_prebuilt,
            direction="mimic",
            rank_metric="stage1_xsum",
            top_n=top_n,
            top_k=top_k,
            modalities=mode_a_modalities,
        )
        _ = to_match_results(idx, res_prime)

        core_ms: list[float] = []
        for _ in range(n_repeats):
            t_s = time.perf_counter()
            _ = scorer.search(
                q_anchor_prebuilt,
                direction="mimic",
                rank_metric="stage1_xsum",
                top_n=top_n,
                top_k=top_k,
                modalities=mode_a_modalities,
            )
            core_ms.append((time.perf_counter() - t_s) * 1000.0)

        e2e_ms: list[float] = []
        for _ in range(n_repeats):
            t_s = time.perf_counter()
            q_w = scorer.indexed_query(anchor_row)
            r_w = scorer.search(
                q_w,
                direction="mimic",
                rank_metric="stage1_xsum",
                top_n=top_n,
                top_k=top_k,
                modalities=mode_a_modalities,
            )
            _ = to_match_results(idx, r_w)
            e2e_ms.append((time.perf_counter() - t_s) * 1000.0)
        mode_a_warm[f"stage1_xsum_n{top_n}"] = {
            "search_core": _summarize_ms(core_ms),
            "e2e_with_match_result": _summarize_ms(e2e_ms),
        }

    # 2. Warm up Stage 2 row stats and measure memory after touching stage2_lfc.npy mmap.
    t_w0 = time.perf_counter()
    scorer.warmup_stage2()
    warmup_stage2_s = time.perf_counter() - t_w0
    gc.collect()
    mem_after_warmup = measure_process_memory_bytes()
    fp_after_warmup = idx.memory_footprint_bytes()

    # 3. Mode B: External discrete signature & continuous LFC map across N in {100, 150}.
    rng = np.random.default_rng(314159)
    perm_idx = rng.permutation(idx.n_genes)
    sig_up = [idx.gene_vocab[int(c)] for c in perm_idx[:150]]
    sig_down = [idx.gene_vocab[int(c)] for c in perm_idx[150:300]]
    lfc_map = {
        idx.gene_vocab[int(c)]: float(rng.uniform(0.5, 3.5)) for c in perm_idx[:150]
    } | {
        idx.gene_vocab[int(c)]: float(-rng.uniform(0.5, 3.5)) for c in perm_idx[150:300]
    }

    q_sig_prebuilt = scorer.signature_query(sig_up, sig_down)
    q_lfc_prebuilt = scorer.lfc_query(lfc_map)
    mode_b_signature: dict[str, Any] = {}
    mode_b_lfc: dict[str, Any] = {}
    for rank_metric_raw in ("stage1_xsum", "stage2_xsum"):
        rank_metric = cast(RankMetric, rank_metric_raw)
        for top_n in (100, 150):
            key = f"{rank_metric}_n{top_n}"

            # Prime null arrays & cache.
            _ = to_match_results(
                idx,
                scorer.search(
                    q_sig_prebuilt,
                    direction="reverse",
                    rank_metric=rank_metric,
                    top_n=top_n,
                    top_k=top_k,
                ),
            )
            sig_core_ms: list[float] = []
            for _ in range(n_repeats):
                t_s = time.perf_counter()
                _ = scorer.search(
                    q_sig_prebuilt,
                    direction="reverse",
                    rank_metric=rank_metric,
                    top_n=top_n,
                    top_k=top_k,
                )
                sig_core_ms.append((time.perf_counter() - t_s) * 1000.0)

            sig_e2e_ms: list[float] = []
            for _ in range(n_repeats):
                t_s = time.perf_counter()
                q_s = scorer.signature_query(sig_up, sig_down)
                r_s = scorer.search(
                    q_s, direction="reverse", rank_metric=rank_metric, top_n=top_n, top_k=top_k
                )
                _ = to_match_results(idx, r_s)
                sig_e2e_ms.append((time.perf_counter() - t_s) * 1000.0)
            mode_b_signature[key] = {
                "search_core": _summarize_ms(sig_core_ms),
                "e2e_with_match_result": _summarize_ms(sig_e2e_ms),
            }

            _ = to_match_results(
                idx,
                scorer.search(
                    q_lfc_prebuilt,
                    direction="reverse",
                    rank_metric=rank_metric,
                    top_n=top_n,
                    top_k=top_k,
                ),
            )
            lfc_core_ms: list[float] = []
            for _ in range(n_repeats):
                t_s = time.perf_counter()
                _ = scorer.search(
                    q_lfc_prebuilt,
                    direction="reverse",
                    rank_metric=rank_metric,
                    top_n=top_n,
                    top_k=top_k,
                )
                lfc_core_ms.append((time.perf_counter() - t_s) * 1000.0)

            lfc_e2e_ms: list[float] = []
            for _ in range(n_repeats):
                t_s = time.perf_counter()
                q_l = scorer.lfc_query(lfc_map)
                r_l = scorer.search(
                    q_l, direction="reverse", rank_metric=rank_metric, top_n=top_n, top_k=top_k
                )
                _ = to_match_results(idx, r_l)
                lfc_e2e_ms.append((time.perf_counter() - t_s) * 1000.0)
            mode_b_lfc[key] = {
                "search_core": _summarize_ms(lfc_core_ms),
                "e2e_with_match_result": _summarize_ms(lfc_e2e_ms),
            }

    # 4. Mode C: target_modulators (biologically expressed lineage-appropriate targets).
    if context_id == "k562_aligned":
        single_target = ["MYC"] if "MYC" in idx.gene_to_col else [idx.gene_vocab[0]]
        multi_targets: dict[str, Literal["up", "down"]] = (
            {"MYC": "down", "HBG2": "up"}
            if ("MYC" in idx.gene_to_col and "HBG2" in idx.gene_to_col)
            else {idx.gene_vocab[0]: "down", idx.gene_vocab[1]: "up"}
        )
    else:
        single_target = ["EGFR"] if "EGFR" in idx.gene_to_col else [idx.gene_vocab[0]]
        multi_targets = (
            {"GPNMB": "up", "EGFR": "down"}
            if ("GPNMB" in idx.gene_to_col and "EGFR" in idx.gene_to_col)
            else {idx.gene_vocab[0]: "up", idx.gene_vocab[1]: "down"}
        )

    _ = to_match_results(
        idx, scorer.target_modulators(single_target, direction="down", top_k=top_k)
    )
    mode_c_single_core_ms: list[float] = []
    mode_c_single_e2e_ms: list[float] = []
    for _ in range(n_repeats):
        t_s = time.perf_counter()
        _ = scorer.target_modulators(single_target, direction="down", top_k=top_k)
        mode_c_single_core_ms.append((time.perf_counter() - t_s) * 1000.0)
    for _ in range(n_repeats):
        t_s = time.perf_counter()
        r_c = scorer.target_modulators(single_target, direction="down", top_k=top_k)
        _ = to_match_results(idx, r_c)
        mode_c_single_e2e_ms.append((time.perf_counter() - t_s) * 1000.0)

    _ = to_match_results(idx, scorer.target_modulators(multi_targets, top_k=top_k))
    mode_c_multi_core_ms: list[float] = []
    mode_c_multi_e2e_ms: list[float] = []
    for _ in range(n_repeats):
        t_s = time.perf_counter()
        _ = scorer.target_modulators(multi_targets, top_k=top_k)
        mode_c_multi_core_ms.append((time.perf_counter() - t_s) * 1000.0)
    for _ in range(n_repeats):
        t_s = time.perf_counter()
        r_cm = scorer.target_modulators(multi_targets, top_k=top_k)
        _ = to_match_results(idx, r_cm)
        mode_c_multi_e2e_ms.append((time.perf_counter() - t_s) * 1000.0)

    mem_final = measure_process_memory_bytes()
    fp_final = idx.memory_footprint_bytes()
    n_perts = idx.n_perturbations
    n_genes = idx.n_genes
    idx.close()

    stable_private_delta_mb = max(
        0.0,
        _bytes_to_mib(mem_after_load["private_usage_bytes"] - mem_before["private_usage_bytes"]),
    )
    peak_private_delta_mb = max(
        0.0,
        _bytes_to_mib(mem_after_load["peak_private_bytes"] - mem_before["private_usage_bytes"]),
    )
    in_memory_load_mb = _bytes_to_mib(fp_after_load["in_memory_total_bytes"])
    in_memory_final_mb = _bytes_to_mib(fp_final["in_memory_total_bytes"])

    return {
        "context_id": context_id,
        "index_version": version,
        "n_perturbations": n_perts,
        "n_genes": n_genes,
        "cold_load_seconds": float(cold_load_s),
        "warmup_stage2_seconds": float(warmup_stage2_s),
        "memory_mb": {
            "ram_budget_mb": 150.0,
            "in_memory_after_load_mb": in_memory_load_mb,
            "in_memory_after_queries_mb": in_memory_final_mb,
            "stage1_csc_mb": _bytes_to_mib(fp_after_load["stage1_csc_bytes"]),
            "stage2_mmap_file_mb": _bytes_to_mib(fp_after_load["stage2_mmap_file_bytes"]),
            "private_before_load_mb": _bytes_to_mib(mem_before["private_usage_bytes"]),
            "private_after_load_mb": _bytes_to_mib(mem_after_load["private_usage_bytes"]),
            "stable_private_delta_mb": stable_private_delta_mb,
            "peak_private_after_load_mb": _bytes_to_mib(mem_after_load["peak_private_bytes"]),
            "transient_csr_to_csc_peak_private_delta_mb": peak_private_delta_mb,
            "working_set_before_load_mb": _bytes_to_mib(mem_before["working_set_bytes"]),
            "working_set_after_load_mb": _bytes_to_mib(mem_after_load["working_set_bytes"]),
            "peak_working_set_after_load_mb": _bytes_to_mib(
                mem_after_load["peak_working_set_bytes"]
            ),
            "private_after_stage2_warmup_mb": _bytes_to_mib(
                mem_after_warmup["private_usage_bytes"]
            ),
            "working_set_after_stage2_warmup_mb": _bytes_to_mib(
                mem_after_warmup["working_set_bytes"]
            ),
            "private_final_mb": _bytes_to_mib(mem_final["private_usage_bytes"]),
            "working_set_final_mb": _bytes_to_mib(mem_final["working_set_bytes"]),
            "in_memory_after_warmup_mb": _bytes_to_mib(fp_after_warmup["in_memory_total_bytes"]),
            "stable_private_within_150mb_budget": bool(
                in_memory_load_mb <= 150.0 and stable_private_delta_mb <= 150.0
            ),
        },
        "latency_ms": {
            "mode_a_indexed": {
                "modalities_filter": list(mode_a_modalities) if mode_a_modalities else None,
                "cold_first_extraction_only": _summarize_ms(mode_a_cold_extract_ms),
                "cold_first_extraction_e2e_stage1_xsum_n150": _summarize_ms(mode_a_cold_e2e_ms),
                "warm_cached": mode_a_warm,
            },
            "mode_b_signature": mode_b_signature,
            "mode_b_lfc": mode_b_lfc,
            "mode_c_target_modulators": {
                "single_target": {
                    "target_genes": list(single_target),
                    "direction": "down",
                    "search_core": _summarize_ms(mode_c_single_core_ms),
                    "e2e_with_match_result": _summarize_ms(mode_c_single_e2e_ms),
                },
                "multi_target_mixed": {
                    "target_genes": dict(multi_targets),
                    "search_core": _summarize_ms(mode_c_multi_core_ms),
                    "e2e_with_match_result": _summarize_ms(mode_c_multi_e2e_ms),
                },
            },
        },
    }


def _run_context_in_subprocess(
    context_id: ContextId,
    *,
    index_root: Path | None,
    version: str,
    n_repeats: int,
    top_k: int,
) -> dict[str, Any]:
    """Isolate each context benchmark in a clean subprocess for uncontaminated peak RAM."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single-context",
        context_id,
        "--version",
        version,
        "--repeats",
        str(n_repeats),
        "--top-k",
        str(top_k),
    ]
    if index_root is not None:
        cmd.extend(["--index-root", str(index_root)])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        env=dict(os.environ),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Subprocess benchmark for {context_id!r} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return cast(dict[str, Any], json.loads(proc.stdout))


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark PhenoCel S3A scoring latency and memory footprint."
    )
    parser.add_argument(
        "--index-root",
        type=Path,
        default=None,
        help="Optional indices root (defaults to $PHENOCEL_INDEX_ROOT or ~/.cache/phenocel).",
    )
    parser.add_argument("--version", type=str, default="v0.1")
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/s3a_scoring_latency.json"),
        help="Output path for structured JSON benchmark summary.",
    )
    parser.add_argument(
        "--single-context",
        type=str,
        choices=("tahoe_solid", "k562_aligned"),
        default=None,
        help="Internal worker mode: benchmark one context and emit JSON to stdout.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.single_context is not None:
        result = benchmark_single_context(
            cast(ContextId, args.single_context),
            index_root=args.index_root,
            version=args.version,
            n_repeats=args.repeats,
            top_k=args.top_k,
        )
        print(json.dumps(result, allow_nan=False))
        return 0

    contexts_out: dict[str, Any] = {}
    for ctx in ("tahoe_solid", "k562_aligned"):
        ctx_id = cast(ContextId, ctx)
        contexts_out[ctx] = _run_context_in_subprocess(
            ctx_id,
            index_root=args.index_root,
            version=args.version,
            n_repeats=args.repeats,
            top_k=args.top_k,
        )

    payload: dict[str, Any] = {
        "schema_version": "s3a_scoring_latency_v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "index_version": args.version,
        "repeats_per_benchmark": int(args.repeats),
        "top_k": int(args.top_k),
        "contexts": contexts_out,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"[benchmark_scoring_latency] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
