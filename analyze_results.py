from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.stats import ttest_1samp, ttest_ind

from utils import load_json, read_csv, write_csv, write_json

ROOT = Path(__file__).resolve().parent
DEFAULT_METRICS = (
    "objective_reward",
    "mean_aoi_s",
    "completion_ratio",
    "projected_uav_action_rate",
)
SWEEP_METRICS = (
    "mean_aoi_s",
    "completion_ratio",
    "mean_bs_queue_occupancy",
    "offload_action_fraction",
)


def is_learned_method(protocol: Mapping[str, Any], method: str) -> bool:
    return protocol["methods"][method]["family"] != "baseline"


def method_seeds(protocol: Mapping[str, Any], scenario: str, method: str) -> List[int]:
    seeds = list(
        protocol.get("scenario_training_seeds", {}).get(
            scenario, protocol["training_seeds"]
        )
    )
    return [int(s) for s in (seeds if is_learned_method(protocol, method) else seeds[:1])]


def extract_metric(row: Mapping[str, str], metric: str, protocol: Mapping[str, Any]) -> float:
    if metric == "local_processing_share":
        local = float(row["local_action_fraction"])
        offload = float(row["offload_action_fraction"])
        return local / max(local + offload, 1.0e-12)
    if metric == "objective_reward" and "objective_reward" not in row:
        return (
            float(row["reward_completion"])
            + float(row["reward_drop"])
            - float(protocol["environment"]["reward_aoi_weight"])
            * float(row["mean_aoi_s"])
            * float(protocol["training"]["horizon_slots"])
        )
    return float(row[metric])


def load_metric_matrix(
    result_root: Path,
    protocol: Mapping[str, Any],
    scenario: str,
    method: str,
    metric: str,
) -> np.ndarray:
    test_seeds = [int(s) for s in protocol["final_test"]["seeds"]]
    matrix: List[List[float]] = []
    for seed in method_seeds(protocol, scenario, method):
        csv_path = (
            result_root
            / scenario
            / method
            / f"seed_{seed}"
            / "final_test_episode_metrics.csv"
        )
        rows = {int(r["evaluation_seed"]): r for r in read_csv(csv_path)}
        if not all(s in rows for s in test_seeds):
            raise FileNotFoundError(f"Incomplete test results in {csv_path}")
        matrix.append([extract_metric(rows[s], metric, protocol) for s in test_seeds])
    return np.asarray(matrix, dtype=np.float64)


def two_way_bootstrap_means(
    matrices: Mapping[str, np.ndarray],
    draws: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    num_envs = next(iter(matrices.values())).shape[1]
    env_weights = rng.multinomial(
        num_envs, np.full(num_envs, 1.0 / num_envs), size=draws
    ) / float(num_envs)
    samples: Dict[str, np.ndarray] = {}
    for method, values in matrices.items():
        num_seeds = values.shape[0]
        seed_weights = rng.multinomial(
            num_seeds, np.full(num_seeds, 1.0 / num_seeds), size=draws
        ) / float(num_seeds)
        samples[method] = np.einsum("bs,sk,bk->b", seed_weights, values, env_weights)
    return samples


def percentile_ci(sample: np.ndarray) -> Tuple[float, float]:
    return (
        float(np.percentile(sample, 2.5)),
        float(np.percentile(sample, 97.5)),
    )


def bootstrap_two_sided_p(sample: np.ndarray) -> float:
    return float(
        min(
            1.0,
            2.0 * (1.0 + min(int(np.sum(sample <= 0.0)), int(np.sum(sample >= 0.0))))
            / float(len(sample) + 1),
        )
    )


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    arr = np.asarray(p_values, dtype=np.float64)
    adjusted = np.full(len(arr), np.nan, dtype=np.float64)
    valid = np.where(np.isfinite(arr))[0]
    if valid.size == 0:
        return adjusted.tolist()
    order = valid[np.argsort(arr[valid])]
    running = 0.0
    m = len(order)
    for rank, idx in enumerate(order):
        running = max(running, float(m - rank) * float(arr[idx]))
        adjusted[idx] = min(running, 1.0)
    return adjusted.tolist()


def build_contrast_families(available: Sequence[str]) -> Dict[str, List[Tuple[str, str]]]:
    present = set(available)
    vadi = "masked_diffusion"
    raw_families: Dict[str, List[Tuple[str, str]]] = {
        "main": [
            (vadi, "random"),
            (vadi, "nearest_greedy"),
            (vadi, "ppo"),
            (vadi, "d2sac"),
        ],
        "masked": [
            (vadi, "masked_ppo"),
            (vadi, "masked_d2sac"),
            (vadi, "masked_ar"),
            ("masked_ppo", "ppo"),
            ("masked_d2sac", "d2sac"),
        ],
        "ablation": [
            ("vadi_noreplay", "rld2_noreplay"),
            (vadi, "rld2_eaw"),
            ("vadi_w1", "vadi_noreplay"),
            (vadi, "vadi_w1"),
        ],
        "eaw": [
            (vadi, "vadi_w1"),
            (vadi, "vadi_w2"),
            (vadi, "vadi_w6"),
            (vadi, "vadi_w8"),
        ],
    }
    filtered: Dict[str, List[Tuple[str, str]]] = {}
    for family, pairs in raw_families.items():
        kept = [(a, b) for a, b in pairs if a in present and b in present]
        if kept:
            filtered[family] = kept
    return filtered


def evaluate_contrasts(
    matrices: Mapping[str, np.ndarray],
    pairs: Sequence[Tuple[str, str]],
    draws: int,
    rng: np.random.Generator,
    extra: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    used_methods = {m for pair in pairs for m in pair}
    subset = {m: matrices[m] for m in used_methods}
    boot = two_way_bootstrap_means(subset, draws, rng)
    rows: List[Dict[str, Any]] = []
    for a, b in pairs:
        diff_sample = boot[a] - boot[b]
        ci_low, ci_high = percentile_ci(diff_sample)
        seed_a = matrices[a].mean(axis=1)
        seed_b = matrices[b].mean(axis=1)
        p_welch = float("nan")
        if len(seed_a) > 1 and (np.ptp(seed_a) + np.ptp(seed_b)) > 0.0:
            if len(seed_b) > 1:
                p_welch = float(ttest_ind(seed_a, seed_b, equal_var=False).pvalue)
            else:
                p_welch = float(ttest_1samp(seed_a, float(seed_b[0])).pvalue)
        rows.append(
            {
                **extra,
                "contrast": f"{a} - {b}",
                "estimate": float(matrices[a].mean() - matrices[b].mean()),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "p_bootstrap": bootstrap_two_sided_p(diff_sample),
                "p_welch": p_welch,
            }
        )
    boot_adj = holm_adjust([r["p_bootstrap"] for r in rows])
    welch_adj = holm_adjust([r["p_welch"] for r in rows])
    for row, p_b, p_w in zip(rows, boot_adj, welch_adj):
        row["p_bootstrap_holm"] = p_b
        row["p_welch_holm"] = p_w
    return rows


def discover_methods(
    result_root: Path,
    protocol: Mapping[str, Any],
    scenario: str,
    requested: Sequence[str],
) -> List[str]:
    candidates = list(requested) if requested else list(protocol["methods"].keys())
    test_seeds = [int(s) for s in protocol["final_test"]["seeds"]]
    available: List[str] = []
    for method in candidates:
        if method not in protocol["methods"]:
            continue
        ok = True
        for seed in method_seeds(protocol, scenario, method):
            csv_path = (
                result_root
                / scenario
                / method
                / f"seed_{seed}"
                / "final_test_episode_metrics.csv"
            )
            if not csv_path.is_file():
                ok = False
                break
            rows = {int(r["evaluation_seed"]) for r in read_csv(csv_path)}
            if not all(s in rows for s in test_seeds):
                ok = False
                break
        if ok:
            available.append(method)
    return available


def analyze_sweep(
    result_root: Path,
    protocol: Mapping[str, Any],
    draws: int,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    sweep_csv = result_root / "bs_load_sweep" / "bs_load_sweep_episodes.csv"
    if not sweep_csv.is_file():
        return []
    test_seeds = [int(s) for s in protocol["final_test"]["seeds"]]
    grouped: Dict[Tuple[str, int], Dict[str, Dict[Tuple[int, int], float]]] = {}
    for row in read_csv(sweep_csv):
        load_pct = int(round(float(row["bs_load"]) * 100.0))
        method = str(row["method"])
        train_seed = int(row["train_seed"])
        eval_seed = int(row["eval_seed"])
        for metric in SWEEP_METRICS:
            if metric not in row:
                continue
            grouped.setdefault((metric, load_pct), {}).setdefault(method, {})[
                (train_seed, eval_seed)
            ] = float(row[metric])
    summary: List[Dict[str, Any]] = []
    for (metric, load_pct), by_method in sorted(grouped.items()):
        matrices: Dict[str, np.ndarray] = {}
        for method, values in by_method.items():
            seeds = sorted({k[0] for k in values})
            if all((s, e) in values for s in seeds for e in test_seeds):
                matrices[method] = np.asarray(
                    [[values[(s, e)] for e in test_seeds] for s in seeds],
                    dtype=np.float64,
                )
        if not matrices:
            continue
        boot = two_way_bootstrap_means(matrices, draws, rng)
        for method, sample in boot.items():
            ci_low, ci_high = percentile_ci(sample)
            summary.append(
                {
                    "bs_load_pct": load_pct,
                    "method": method,
                    "metric": metric,
                    "training_seeds": int(matrices[method].shape[0]),
                    "test_environments": int(matrices[method].shape[1]),
                    "mean": float(matrices[method].mean()),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute two-way bootstrap confidence intervals and Holm-adjusted tests."
    )
    parser.add_argument("--protocol", type=Path, default=Path("configs/protocol.json"))
    parser.add_argument("--result-root", type=Path, default=Path("results"))
    parser.add_argument("--scenario", type=str, default="nominal")
    parser.add_argument("--methods", type=str, default="")
    parser.add_argument("--metrics", type=str, default=",".join(DEFAULT_METRICS))
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--rng-seed", type=int, default=20261218)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sweep", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol_path = (ROOT / args.protocol).resolve() if not args.protocol.is_absolute() else args.protocol
    protocol = load_json(protocol_path)
    result_root = args.result_root.resolve()
    requested = [m.strip() for m in args.methods.split(",") if m.strip()]
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    methods = discover_methods(result_root, protocol, args.scenario, requested)
    if not methods:
        raise SystemExit(f"No complete method results found under {result_root / args.scenario}")

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else (result_root / args.scenario / "analysis")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.rng_seed)
    families = build_contrast_families(methods)

    summary_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    for metric in metrics:
        matrices = {
            method: load_metric_matrix(result_root, protocol, args.scenario, method, metric)
            for method in methods
        }
        boot = two_way_bootstrap_means(matrices, args.draws, rng)
        for method in methods:
            values = matrices[method]
            ci_low, ci_high = percentile_ci(boot[method])
            summary_rows.append(
                {
                    "scenario": args.scenario,
                    "method": method,
                    "metric": metric,
                    "training_seeds": int(values.shape[0]),
                    "test_environments": int(values.shape[1]),
                    "mean": float(values.mean()),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "sd_training_seeds": (
                        float(values.mean(axis=1).std(ddof=1)) if values.shape[0] > 1 else float("nan")
                    ),
                    "sd_test_environments": float(values.mean(axis=0).std(ddof=1)),
                }
            )
        for family, pairs in families.items():
            test_rows.extend(
                evaluate_contrasts(
                    matrices,
                    pairs,
                    args.draws,
                    rng,
                    {"scenario": args.scenario, "family": family, "metric": metric},
                )
            )

    write_csv(output_dir / "summary.csv", summary_rows)
    write_csv(output_dir / "pairwise_tests.csv", test_rows)
    payload: Dict[str, Any] = {
        "scenario": args.scenario,
        "methods": methods,
        "metrics": metrics,
        "draws": args.draws,
        "rng_seed": args.rng_seed,
        "summary": summary_rows,
        "pairwise_tests": test_rows,
    }
    if args.sweep:
        sweep_rows = analyze_sweep(result_root, protocol, args.draws, rng)
        write_csv(output_dir / "sweep_summary.csv", sweep_rows)
        payload["sweep_summary"] = sweep_rows
    write_json(output_dir / "statistics.json", payload)
    print(f"Wrote statistical analysis for {len(methods)} methods to {output_dir}")


if __name__ == "__main__":
    main()
