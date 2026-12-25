from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from utils import load_json


ROOT = Path(__file__).resolve().parent

METHOD_PRIORITY = {
    "masked_d2sac": 0,
    "masked_diffusion": 0,
    "masked_ar": 0,
    "vadi_noreplay": 0,
    "vadi_w1": 0,
    "vadi_w2": 0,
    "vadi_w4": 0,
    "vadi_w6": 0,
    "vadi_w8": 0,
    "diffusion": 1,
    "rld2_eaw": 1,
    "rld2_noreplay": 1,
    "d2sac": 1,
    "masked_ppo": 2,
    "ppo": 2,
}


def detect_gpu_ids() -> List[str]:
    try:
        import torch
        count = torch.cuda.device_count()
        if count > 0:
            return [str(i) for i in range(count)]
    except Exception:
        pass
    return []


def parse_gpu_map(spec: Optional[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not spec:
        return mapping
    for item in spec.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        mapping[k.strip()] = v.strip()
    return mapping


def run_is_complete(run_dir: Path, protocol: dict) -> bool:
    path = run_dir / "final_test_manifest.json"
    if not path.is_file():
        return False
    done = json.loads(path.read_text(encoding="utf-8"))["evaluation_seeds"]
    return done == [int(s) for s in protocol["final_test"]["seeds"]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Global parallel multi-GPU runner for PyTorch VaDi-RL experiments."
    )
    parser.add_argument("--protocol", default="configs/protocol.json")
    parser.add_argument(
        "--scenario",
        "--scenarios",
        dest="scenarios",
        default="nominal",
        help="Comma-separated scenario(s), (the paper uses 'nominal').",
    )
    parser.add_argument(
        "--methods",
        help="Comma-separated methods. Defaults to reporting.main_methods in protocol.json.",
    )
    parser.add_argument("--seeds", help="Comma-separated training seeds override.")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--horizon-slots", type=int)
    parser.add_argument("--checkpoint-interval", type=int)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument(
        "--gpus",
        help="Comma-separated GPU IDs to distribute jobs across, e.g. '0,1'. Auto-detected if omitted.",
    )
    parser.add_argument(
        "--gpu-map",
        help="Optional per-method GPU pinning, e.g. 'masked_diffusion=0,default=1'.",
    )
    parser.add_argument(
        "--max-workers",
        "--parallel-seeds",
        dest="max_workers",
        type=int,
        default=1,
        help="Maximum concurrent (scenario, method, seed) worker processes.",
    )
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--stage", choices=("all", "train", "val", "test"), default="all")
    parser.add_argument("--fixed-uav-starts", help="Passed through to run_experiment.py.")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--job-timeout-hours", type=float,
                        help="Kill a run that takes longer; it then counts as failed.")
    parser.add_argument("--skip-complete", action="store_true",
                        help="Skip runs already tested on the protocol's test seeds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol_path = (ROOT / args.protocol).resolve()
    protocol = load_json(protocol_path)

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    for sc in scenarios:
        if sc not in protocol["scenarios"]:
            raise ValueError(f"Unknown scenario {sc!r}.")

    if args.methods:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    else:
        methods = list(protocol["reporting"]["main_methods"])

    output_root = (
        args.output_root.resolve()
        if args.output_root
        else (ROOT / protocol["output_root"]).resolve()
    )

    gpu_ids = (
        [g.strip() for g in args.gpus.split(",") if g.strip()]
        if args.gpus
        else detect_gpu_ids()
    )
    gpu_map = parse_gpu_map(args.gpu_map)
    max_workers = max(int(args.max_workers), 1)

    jobs: List[Tuple[int, str, str, int]] = []
    for scenario in scenarios:
        if args.seeds:
            sc_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        else:
            sc_seeds = list(
                protocol.get("scenario_training_seeds", {}).get(
                    scenario, protocol["training_seeds"]
                )
            )
        for method in methods:
            is_baseline = protocol["methods"][method]["family"] == "baseline"
            run_seeds = [sc_seeds[0]] if is_baseline else sc_seeds
            prio = METHOD_PRIORITY.get(method, 3)
            for seed in run_seeds:
                run_dir = output_root / scenario / method / f"seed_{seed}"
                if args.skip_complete and run_is_complete(run_dir, protocol):
                    print(f"[SKIP] {scenario}/{method}/seed_{seed} is complete", flush=True)
                    continue
                if args.stage in ("all", "train") and run_dir.exists():
                    raise SystemExit(f"Refusing to overwrite existing run: {run_dir}")
                jobs.append((prio, scenario, method, seed))

    jobs.sort(key=lambda item: (item[0], item[1], item[3]))
    total_jobs = len(jobs)
    print(
        f"=== [SUITE] {total_jobs} jobs | max_workers={max_workers} | "
        f"gpus={gpu_ids or ['cpu']} | gpu_map={gpu_map or 'round-robin'} ===",
        flush=True,
    )

    pending = list(jobs)
    active: List[Dict] = []
    completed = 0
    failed = 0
    rr_counter = 0

    def start_timer(proc: subprocess.Popen) -> Optional[threading.Timer]:
        if args.job_timeout_hours is None:
            return None
        timer = threading.Timer(3600.0 * args.job_timeout_hours, proc.kill)
        timer.daemon = True
        timer.start()
        return timer

    def pick_gpu(method: str) -> Optional[str]:
        nonlocal rr_counter
        if args.device == "cpu" or not gpu_ids:
            return None
        if method in gpu_map:
            return gpu_map[method]
        if "default" in gpu_map:
            return gpu_map["default"]
        chosen = gpu_ids[rr_counter % len(gpu_ids)]
        rr_counter += 1
        return chosen

    t_suite_start = time.perf_counter()
    while pending or active:
        while pending and len(active) < max_workers:
            _, scenario, method, seed = pending.pop(0)
            run_dir = output_root / scenario / method / f"seed_{seed}"
            log_path = output_root / "logs" / scenario / f"{method}_seed{seed}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)

            is_baseline = protocol["methods"][method]["family"] == "baseline"
            is_ppo = protocol["methods"][method]["family"] == "ppo"
            worker_device = args.device
            gpu_id = None
            if is_baseline:
                worker_device = "cpu"
            elif args.device == "auto" and is_ppo:
                worker_device = "cpu"
            else:
                gpu_id = pick_gpu(method)
                worker_device = "cuda" if gpu_id is not None else "cpu"

            cmd = [
                sys.executable,
                "-u",
                str(ROOT / "run_experiment.py"),
                "--protocol",
                str(protocol_path),
                "--method",
                method,
                "--scenario",
                scenario,
                "--seed",
                str(seed),
                "--device",
                worker_device,
                "--torch-threads",
                str(args.torch_threads),
                "--stage",
                args.stage,
                "--output-dir",
                str(run_dir),
            ]

            if args.episodes is not None:
                cmd += ["--episodes", str(args.episodes)]
            if args.horizon_slots is not None:
                cmd += ["--horizon-slots", str(args.horizon_slots)]
            if args.checkpoint_interval is not None:
                cmd += ["--checkpoint-interval", str(args.checkpoint_interval)]
            if args.fixed_uav_starts:
                cmd += ["--fixed-uav-starts", args.fixed_uav_starts]
            if args.skip_plots:
                cmd.append("--no-plots")

            env = os.environ.copy()
            env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
            env["OMP_NUM_THREADS"] = str(args.torch_threads)
            env["MKL_NUM_THREADS"] = str(args.torch_threads)
            env["OPENBLAS_NUM_THREADS"] = str(args.torch_threads)
            env["NUMEXPR_NUM_THREADS"] = str(args.torch_threads)
            if gpu_id is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu_id
            elif worker_device == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""

            tag = f"{scenario}/{method}/seed_{seed}"
            dev_label = f"cuda:{gpu_id}" if gpu_id is not None else "cpu"
            print(
                f"[START {completed + len(active) + 1}/{total_jobs}] {tag} "
                f"on {dev_label} -> {log_path.relative_to(output_root)}",
                flush=True,
            )
            if max_workers == 1:
                with log_path.open("a", encoding="utf-8", buffering=1) as fh:
                    proc = subprocess.Popen(
                        cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                    )
                    assert proc.stdout is not None
                    timer = start_timer(proc)
                    for line in proc.stdout:
                        sys.stdout.write(line)
                        fh.write(line)
                    rc = proc.wait()
                    if timer is not None:
                        timer.cancel()
                elapsed = time.perf_counter() - t_suite_start
                completed += 1
                if rc != 0:
                    failed += 1
                    print(f"[FAIL] {tag} (rc={rc})", flush=True)
                    raise SystemExit(f"Job failed: {tag}")
                print(f"[DONE {completed}/{total_jobs}] {tag} (total={elapsed:.1f}s)", flush=True)
            else:
                fh = log_path.open("a", encoding="utf-8")
                proc = subprocess.Popen(
                    cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT
                )
                active.append(
                    {
                        "proc": proc,
                        "timer": start_timer(proc),
                        "fh": fh,
                        "tag": tag,
                        "log_path": log_path,
                        "t0": time.perf_counter(),
                    }
                )

        if active:
            still_running = []
            for item in active:
                rc = item["proc"].poll()
                if rc is None:
                    still_running.append(item)
                else:
                    item["fh"].close()
                    if item["timer"] is not None:
                        item["timer"].cancel()
                    completed += 1
                    dt = time.perf_counter() - item["t0"]
                    if rc != 0:
                        failed += 1
                        print(
                            f"[FAIL {completed}/{total_jobs}] {item['tag']} "
                            f"(rc={rc}, {dt:.1f}s) — see {item['log_path']}",
                            flush=True,
                        )
                    else:
                        print(
                            f"[DONE {completed}/{total_jobs}] {item['tag']} ({dt:.1f}s)",
                            flush=True,
                        )
            active = still_running
            if active:
                time.sleep(0.5)

    if failed > 0:
        raise SystemExit(f"Suite finished with {failed} failed job(s).")

    if not args.skip_plots and args.stage in ("all", "test", "val"):
        split = "final_test" if args.stage in ("all", "test") else "validation"
        for scenario in scenarios:
            fig_dir = output_root / "figures" / scenario
            cmd = [
                sys.executable,
                str(ROOT / "plot_results.py"),
                "--result-root",
                str(output_root),
                "--output-dir",
                str(fig_dir),
                "--scenario",
                scenario,
                "--methods",
                ",".join(methods),
                "--split",
                split,
            ]
            subprocess.run(cmd, cwd=ROOT, check=True)
        print(
            f"\n=== [SUITE COMPLETED] elapsed={time.perf_counter() - t_suite_start:.1f}s "
            f"| results={output_root} ===",
            flush=True,
        )


if __name__ == "__main__":
    main()
