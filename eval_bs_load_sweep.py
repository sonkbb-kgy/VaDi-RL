from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import t as student_t

from env import MultiUAVMECEnv
from run_experiment import build_agent, build_env_config, run_episode
from utils import load_json, read_csv, write_csv


ROOT = Path(__file__).resolve().parent

SWEEP_KEYS = (
    "reward",
    "mean_aoi_s",
    "p95_aoi_s",
    "completion_ratio",
    "drop_ratio",
    "wait_action_fraction",
    "collect_action_fraction",
    "local_action_fraction",
    "offload_action_fraction",
    "bs_0_offload_fraction",
    "mean_bs_queue_occupancy",
    "mean_uav_buffer_occupancy",
    "constraint_violation_rate",
    "mean_uav_energy_j",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluation sweep over the mean BS background load (default 70%~95%)."
    )
    parser.add_argument("--protocol", default="configs/protocol.json")
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--source-scenario", default="nominal")
    parser.add_argument(
        "--methods",
        help="Comma-separated methods (defaults to reporting.main_methods).",
    )
    parser.add_argument(
        "--loads",
        help="Comma-separated BS load means in [0.05, 0.95] (default: reporting.bs_load_values).",
    )
    parser.add_argument("--horizon-slots", type=int)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--gpus", help="Comma-separated GPU IDs, e.g. '0,1'.")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--skip-complete", action="store_true")
    parser.add_argument("--worker-method", help=argparse.SUPPRESS)
    parser.add_argument("--worker-seed-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def _detect_gpus() -> List[str]:
    try:
        n = torch.cuda.device_count()
        if n > 0:
            return [str(i) for i in range(n)]
    except Exception:
        pass
    return []


def _run_worker(args: argparse.Namespace) -> None:
    torch.set_num_threads(max(int(args.torch_threads), 1))
    protocol = load_json((ROOT / args.protocol).resolve())
    method = args.worker_method
    spec = protocol["methods"][method]
    is_learned = spec["family"] != "baseline"
    horizon = int(
        args.horizon_slots
        if args.horizon_slots is not None
        else protocol["training"]["horizon_slots"]
    )
    loads = [float(x) for x in args.loads.split(",") if x.strip()]
    test_seeds = [int(s) for s in protocol["final_test"]["seeds"]]

    train_seed_name = args.worker_seed_dir.name
    train_seed = int(train_seed_name.replace("seed_", "")) if train_seed_name.startswith("seed_") else 0

    agent = None
    if is_learned:
        ckpt_path = args.worker_seed_dir / "checkpoints" / "best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        template_env = MultiUAVMECEnv(
            build_env_config(protocol, args.source_scenario, horizon, test_seeds[0], method=method)
        )
        agent, _ = build_agent(template_env, protocol, method, train_seed, args.device)
        assert agent is not None
        agent.load(ckpt_path)

    rows: List[Dict[str, Any]] = []
    for load_val in loads:
        for eval_seed in test_seeds:
            cfg = build_env_config(protocol, args.source_scenario, horizon, eval_seed, method=method)
            cfg.bs_load_mean = tuple(float(load_val) for _ in range(cfg.num_base_stations))
            eval_env = MultiUAVMECEnv(cfg)
            if agent is not None:
                if hasattr(agent, "oracle"):
                    agent.oracle = eval_env
            metrics = run_episode(
                eval_env,
                eval_seed,
                method,
                agent,
                training=False,
                train_frequency=1,
            )
            row: Dict[str, Any] = {
                "method": method,
                "train_seed": train_seed,
                "bs_load": round(load_val, 4),
                "bs_load_pct": int(round(load_val * 100)),
                "eval_seed": eval_seed,
            }
            for k in SWEEP_KEYS:
                row[k] = float(metrics.get(k, float("nan")))
            rows.append(row)

    write_csv(args.worker_out, rows)


def _aggregate_sweep(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_method_load_tseed: Dict[Tuple[str, float, int], List[Dict[str, Any]]] = {}
    for r in rows:
        key = (str(r["method"]), float(r["bs_load"]), int(r["train_seed"]))
        by_method_load_tseed.setdefault(key, []).append(r)

    by_method_load: Dict[Tuple[str, float], List[Dict[str, float]]] = {}
    for (method, bs_load, train_seed), grp in sorted(by_method_load_tseed.items()):
        seed_agg = {
            k: float(np.nanmean([float(x[k]) for x in grp])) for k in SWEEP_KEYS
        }
        seed_agg["_n_eval"] = float(len(grp))
        by_method_load.setdefault((method, bs_load), []).append(seed_agg)

    raw_by_ml: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    for r in rows:
        raw_by_ml.setdefault((str(r["method"]), float(r["bs_load"])), []).append(r)

    summary: List[Dict[str, Any]] = []
    for (method, bs_load), seed_rows in sorted(by_method_load.items()):
        out: Dict[str, Any] = {
            "method": method,
            "bs_load": round(bs_load, 4),
            "bs_load_pct": int(round(bs_load * 100)),
            "num_train_seeds": len(seed_rows),
        }
        use_rows = seed_rows if len(seed_rows) > 1 else raw_by_ml[(method, bs_load)]
        for k in SWEEP_KEYS:
            vals = np.asarray([float(x[k]) for x in use_rows], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            mean = float(np.mean(vals)) if vals.size else float("nan")
            std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            ci95 = (
                float(student_t.ppf(0.975, df=vals.size - 1) * std / np.sqrt(vals.size))
                if vals.size > 1 else 0.0
            )
            out[f"{k}_mean"] = mean
            out[f"{k}_std"] = std
            out[f"{k}_ci95"] = ci95
        summary.append(out)
    return summary


def main() -> None:
    args = parse_args()
    if args.worker_method:
        _run_worker(args)
        return

    protocol_path = (ROOT / args.protocol).resolve()
    protocol = load_json(protocol_path)
    result_root = args.result_root.resolve()

    if args.methods:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    else:
        methods = list(protocol["reporting"]["main_methods"])

    if args.loads:
        loads = [float(x.strip()) for x in args.loads.split(",") if x.strip()]
    else:
        loads = [float(x) for x in protocol["reporting"]["bs_load_values"]]
    loads_str = ",".join(f"{v:.2f}" for v in loads)

    sweep_dir = result_root / "bs_load_sweep"
    parts_dir = sweep_dir / "_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    gpu_ids = (
        [g.strip() for g in args.gpus.split(",") if g.strip()]
        if args.gpus
        else _detect_gpus()
    )

    jobs: List[Tuple[str, Path, Path]] = []
    for method in methods:
        spec = protocol["methods"][method]
        is_baseline = spec["family"] == "baseline"
        method_dir = result_root / args.source_scenario / method
        if is_baseline:
            seed_dirs = sorted(method_dir.glob("seed_*")) if method_dir.exists() else []
            sdir = seed_dirs[0] if seed_dirs else (method_dir / "seed_0")
            jobs.append((method, sdir, parts_dir / f"{method}_{sdir.name}.csv"))
        else:
            seed_dirs = sorted(
                d for d in method_dir.glob("seed_*")
                if (d / "checkpoints" / "best.pt").exists()
            )
            if not seed_dirs:
                print(
                    f"[WARN] Skipping {method}: no checkpoints/best.pt found under {method_dir}",
                    flush=True,
                )
                continue
            for sdir in seed_dirs:
                jobs.append((method, sdir, parts_dir / f"{method}_{sdir.name}.csv"))

    if not jobs:
        raise SystemExit(
            f"No evaluable methods/checkpoints found under {result_root / args.source_scenario}"
        )

    print(
        f"=== [BS LOAD SWEEP] {len(jobs)} workers x {len(loads)} loads ({loads_str}) "
        f"| source={args.source_scenario} | gpus={gpu_ids or ['cpu']} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    max_workers = max(int(args.max_workers), 1)
    pending = list(jobs)
    active: List[Dict[str, Any]] = []
    rr = 0
    failed = 0

    while pending or active:
        while pending and len(active) < max_workers:
            method, sdir, out_csv = pending.pop(0)
            expected = len(loads) * len(protocol["final_test"]["seeds"])
            if args.skip_complete and len(read_csv(out_csv)) == expected:
                print(f"  [SKIP] {out_csv.name}", flush=True)
                continue
            family = protocol["methods"][method]["family"]
            use_cpu = (
                family in ("baseline", "ppo")
                or args.device == "cpu"
                or not gpu_ids
            )
            gpu_id = None if use_cpu else gpu_ids[rr % len(gpu_ids)]
            if not use_cpu:
                rr += 1
            worker_device = "cpu" if gpu_id is None else "cuda"

            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--protocol",
                str(protocol_path),
                "--result-root",
                str(result_root),
                "--source-scenario",
                args.source_scenario,
                "--loads",
                loads_str,
                "--device",
                worker_device,
                "--torch-threads",
                str(args.torch_threads),
                "--worker-method",
                method,
                "--worker-seed-dir",
                str(sdir),
                "--worker-out",
                str(out_csv),
            ]
            if args.horizon_slots is not None:
                cmd += ["--horizon-slots", str(args.horizon_slots)]

            env = os.environ.copy()
            env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
            env["OMP_NUM_THREADS"] = str(args.torch_threads)
            env["MKL_NUM_THREADS"] = str(args.torch_threads)
            env["OPENBLAS_NUM_THREADS"] = str(args.torch_threads)
            if gpu_id is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu_id
            else:
                env["CUDA_VISIBLE_DEVICES"] = ""

            proc = subprocess.Popen(cmd, cwd=ROOT, env=env)
            active.append({"proc": proc, "tag": f"{method}/{sdir.name}", "t0": time.perf_counter()})

        still = []
        for item in active:
            rc = item["proc"].poll()
            if rc is None:
                still.append(item)
            else:
                dt = time.perf_counter() - item["t0"]
                if rc != 0:
                    failed += 1
                    print(f"  [FAIL] {item['tag']} (rc={rc}, {dt:.1f}s)", flush=True)
                else:
                    print(f"  [DONE] {item['tag']} ({dt:.1f}s)", flush=True)
        active = still
        if active:
            time.sleep(0.3)

    if failed > 0:
        raise SystemExit(f"BS load sweep failed with {failed} worker error(s).")

    all_rows: List[Dict[str, Any]] = []
    for _, _, out_csv in jobs:
        if out_csv.exists():
            all_rows.extend(read_csv(out_csv))

    ep_csv = sweep_dir / "bs_load_sweep_episodes.csv"
    sum_csv = sweep_dir / "bs_load_sweep_summary.csv"
    write_csv(ep_csv, all_rows)
    write_csv(sum_csv, _aggregate_sweep(all_rows))
    print(
        f"=== [BS LOAD SWEEP DONE] elapsed={time.perf_counter() - t0:.1f}s "
        f"| saved {sum_csv} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
