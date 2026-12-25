from __future__ import annotations

import argparse
import platform
import random
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from agents import (
    BASELINE_METHODS,
    DiffusionAgent,
    DiffusionConfig,
    MaskedARAgent,
    PPOAgent,
    PPOConfig,
    choose_baseline_action,
)
from env import MultiUAVMECConfig, MultiUAVMECEnv
from plot_results import plot_training_curves, plot_trajectory_diagnostic
from utils import (
    aggregate_evaluation,
    episode_local_diagnostics,
    load_json,
    save_trajectory_npz,
    select_best_checkpoint,
    summarize_episode,
    write_csv,
    write_json,
)


ROOT = Path(__file__).resolve().parent
RETURN_GAMMA = 0.997


def format_eta(seconds: float) -> str:
    sec = max(int(round(seconds)), 0)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def episode_seed(base_seed: int, episode: int) -> int:
    return int((int(base_seed) + 10_007 * int(episode)) % (2**31 - 1))


def build_env_config(
    protocol: Dict[str, Any],
    scenario: str,
    horizon: int,
    seed: int,
    method: Optional[str] = None,
) -> MultiUAVMECConfig:
    values = dict(protocol["environment"])
    values.update(protocol["scenarios"][scenario])
    if method is not None:
        values.update(protocol["methods"].get(method, {}).get("env_overrides", {}))
    values["horizon_slots"] = int(horizon)
    values["seed"] = int(seed)
    if values.get("active_arrival_slots") is not None:
        values["active_arrival_slots"] = min(
            int(values["active_arrival_slots"]), max(int(horizon) - 1, 1)
        )
    for key in (
        "move_speeds_mps",
        "packet_size_bits_range",
        "cycles_per_bit_range",
        "base_station_types",
        "bs_queue_capacity_bits",
        "bs_cpu_hz",
        "bs_carrier_frequency_hz",
        "uav_bs_bandwidth_hz",
        "bs_receiver_noise_figure_db",
        "bs_height_m",
        "bs_load_mean",
    ):
        if key in values:
            values[key] = tuple(values[key])
    return MultiUAVMECConfig(**values)


def build_agent(
    env: MultiUAVMECEnv,
    protocol: Dict[str, Any],
    method: str,
    seed: int,
    device: str,
) -> Tuple[Optional[Any], Optional[Any]]:
    spec = protocol["methods"][method]
    family = spec["family"]
    if family == "baseline":
        return None, None
    overrides = {
        k: v for k, v in spec.items() if k not in ("family", "episodes", "env_overrides")
    }
    if family == "ppo":
        cfg_dict = dict(protocol["ppo_agent"])
        cfg_dict.update(overrides)
        cfg_dict["seed"] = int(seed)
        cfg_dict["device"] = device
        cfg = PPOConfig(**cfg_dict)
        return PPOAgent(env, cfg), cfg
    if family in ("diffusion", "autoregressive"):
        cfg_dict = dict(protocol["diffusion_agent"])
        cfg_dict.update(overrides)
        cfg_dict["seed"] = int(seed)
        cfg_dict["device"] = device
        cfg = DiffusionConfig(**cfg_dict)
        agent_class = DiffusionAgent if family == "diffusion" else MaskedARAgent
        return agent_class(env, cfg), cfg
    if family == "d2sac":
        from agents.d2sac_agent import D2SACAgent, D2SACConfig

        cfg_dict = dict(protocol.get("d2sac_agent", {}))
        cfg_dict.update(overrides)
        cfg_dict["seed"] = int(seed)
        cfg_dict["device"] = device
        cfg = D2SACConfig(**cfg_dict)
        return D2SACAgent(env, cfg), cfg
    raise ValueError(f"Unsupported method family: {family!r}")


def run_episode(
    env: MultiUAVMECEnv,
    seed: int,
    method: str,
    agent: Optional[Any],
    training: bool,
    train_frequency: int,
    energy_dual: Optional[np.ndarray] = None,
    trace_path: Optional[Path] = None,
    initial_uav_positions_xy: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    state = env.reset(
        seed=int(seed),
        initial_uav_positions_xy=initial_uav_positions_xy,
    )
    ep_rng = np.random.default_rng(int(seed) + 7919)
    if not training and agent is not None and hasattr(agent, "begin_evaluation"):
        agent.begin_evaluation(int(seed))

    dual = np.zeros(env.num_uavs, dtype=np.float64)
    if energy_dual is not None:
        dual = np.asarray(energy_dual, dtype=np.float64)
    if training and agent is not None and hasattr(agent, "set_energy_dual"):
        agent.set_energy_dual(dual)

    reward_total = 0.0
    infos: List[Dict[str, Any]] = []
    policy_times: List[float] = []
    proj_times: List[float] = []
    learn_times: List[float] = []
    learn_metrics: List[Dict[str, float]] = []
    submitted_hist: List[np.ndarray] = []
    executed_hist: List[np.ndarray] = []
    diag_before = dict(agent.diagnostics) if agent is not None else {}

    trace_positions = [np.asarray(env.uav_positions, dtype=np.float64).copy()]
    trace_aoi = [np.asarray(env.device_aoi, dtype=np.float64).copy() * env.config.slot_duration_s]
    trace_energy = [np.asarray(env.cumulative_uav_energy_j, dtype=np.float64).copy()]
    trace_bs_queue: List[np.ndarray] = []
    trace_comp_ratio: List[float] = []

    for _ in range(env.config.horizon_slots):
        t0 = time.perf_counter()
        if method in BASELINE_METHODS or agent is None:
            action = choose_baseline_action(env, state, method, rng=ep_rng)
        elif (
            training
            and getattr(agent, "uses_replay_warmup", False)
            and len(agent.replay) < agent.config.learning_starts
        ):
            action = agent.sample_warmup_action(state)
        else:
            action = agent.choose_action(state, evaluation=not training)
        policy_times.append(time.perf_counter() - t0)

        next_state, env_reward, done, info = env.step(action)
        proj_times.append(float(info.get("action_projection_time_s", 0.0)))
        submitted_action = np.asarray(info["submitted_joint_action"], dtype=np.int32)
        executed_action = np.asarray(info["executed_joint_action"], dtype=np.int32)
        feasible = bool(info["joint_action_feasible"])
        if (
            agent is not None
            and getattr(getattr(agent, "config", None), "use_dynamic_feasibility_mask", False)
            and not feasible
        ):
            raise RuntimeError(
                "VaDi-RL (masked_diffusion) submitted an infeasible action; "
                "feasibility masking must prevent projection."
            )
        submitted_hist.append(submitted_action.copy())
        executed_hist.append(executed_action.copy())

        slot_energy_ratio = (
            np.asarray(info["total_uav_energy_j"], dtype=np.float64)
            / env.config.uav_energy_budget_j
        )
        constraint_reward = (
            -float(np.dot(dual, slot_energy_ratio))
            if (training and agent is not None and energy_dual is not None)
            else 0.0
        )
        paper_obj = float(info["paper_objective_reward"])
        proj_pen = float(info["projection_penalty"])
        total_step_reward = float(env_reward) + constraint_reward

        info = dict(info)
        info["objective_reward"] = paper_obj
        info["reward_energy_constraint"] = float(constraint_reward)

        if training and agent is not None:
            store_action = action if getattr(agent, "on_policy", False) else submitted_action
            agent.store_transition(
                state,
                store_action,
                total_step_reward,
                next_state,
                done,
                feasible=feasible,
                objective_reward=paper_obj,
                projection_penalty=proj_pen,
                energy_cost=slot_energy_ratio,
            )
            lt0 = time.perf_counter()
            metrics = None
            if getattr(agent, "on_policy", False):
                metrics = agent.learn(force=bool(done))
            elif agent.environment_steps % max(int(train_frequency), 1) == 0:
                metrics = agent.learn()
            learn_times.append(time.perf_counter() - lt0)
            if metrics is not None:
                learn_metrics.append(metrics)

        reward_total += total_step_reward
        infos.append(info)
        state = next_state

        trace_positions.append(np.asarray(env.uav_positions, dtype=np.float64).copy())
        trace_aoi.append(np.asarray(info["device_aoi_s"], dtype=np.float64).copy())
        trace_energy.append(np.asarray(info["cumulative_uav_energy_j"], dtype=np.float64).copy())
        trace_bs_queue.append(np.asarray(info["bs_queue_occupancy"], dtype=np.float64).copy())
        trace_comp_ratio.append(float(info["completion_ratio"]))
        if done:
            break

    result = summarize_episode(
        reward_total, infos, policy_times, proj_times, learn_times, learn_metrics
    )
    slot_objective = np.asarray([i["objective_reward"] for i in infos], dtype=np.float64)
    slot_penalty = np.asarray([i["projection_penalty"] for i in infos], dtype=np.float64)
    discount = RETURN_GAMMA ** np.arange(len(infos), dtype=np.float64)
    result["discounted_objective_reward"] = float(discount @ slot_objective)
    result["discounted_reward"] = float(discount @ (slot_objective + slot_penalty))
    submitted_arr = np.stack(submitted_hist)
    executed_arr = np.stack(executed_hist)
    modes = executed_arr[:, :, env.MODE]
    total_uav_slots = max(modes.size, 1)
    speeds = np.asarray(env.config.move_speeds_mps, dtype=np.float64)[
        executed_arr[:, :, env.SPEED]
    ]
    result["mean_horizontal_speed_mps"] = float(np.mean(speeds))
    result["p95_horizontal_speed_mps"] = float(np.percentile(speeds, 95))
    result["hover_action_fraction"] = float(np.mean(speeds <= 1e-9))
    result["mean_movement_distance_m"] = float(np.mean(speeds) * env.config.slot_duration_s)

    for name, mode_id in (
        ("wait", env.WAIT),
        ("collect", env.COLLECT),
        ("local", env.LOCAL),
        ("offload", env.OFFLOAD),
    ):
        result[f"{name}_action_fraction"] = float(np.sum(modes == mode_id) / total_uav_slots)

    offload_bs = executed_arr[:, :, env.BASE_STATION][modes == env.OFFLOAD]
    for bs in range(env.num_base_stations):
        frac = float(np.mean(offload_bs == bs)) if offload_bs.size else 0.0
        result[f"bs_{bs}_offload_fraction"] = frac
        result[f"{env.bs_labels[bs].lower()}_offload_fraction"] = frac
    for bs_type in env.BS_TYPE_NAMES:
        indices = np.flatnonzero(np.asarray(env.bs_types) == bs_type)
        result[f"{bs_type.lower()}_offload_fraction"] = (
            float(np.mean(np.isin(offload_bs, indices))) if offload_bs.size else 0.0
        )

    if agent is not None:
        result.update(episode_local_diagnostics(diag_before, dict(agent.diagnostics)))
    else:
        result["feasibility_mask_queries"] = 0.0
        result["feasibility_mask_pruning_rate"] = 0.0

    if trace_path is not None:
        save_trajectory_npz(
            trace_path,
            env,
            trace_positions,
            trace_aoi,
            trace_energy,
            trace_bs_queue,
            trace_comp_ratio,
            submitted_arr,
            executed_arr,
            result,
            slot_objective_reward=slot_objective,
            slot_projection_penalty=slot_penalty,
        )
    return result


def evaluate_on_seeds(
    protocol: Dict[str, Any],
    scenario: str,
    horizon: int,
    method: str,
    agent: Optional[Any],
    seeds: List[int],
    trace_dir: Path,
    trace_prefix: str,
    plot_dir: Optional[Path] = None,
    plot_title_prefix: str = "",
    plot_all_seeds: bool = False,
    initial_uav_positions_xy: Optional[np.ndarray] = None,
) -> List[Dict[str, float]]:
    rows = []
    for idx, eval_seed in enumerate(seeds):
        eval_env = MultiUAVMECEnv(
            build_env_config(protocol, scenario, horizon, int(eval_seed), method=method)
        )
        npz_path = trace_dir / f"{trace_prefix}_{int(eval_seed)}.npz"
        row = run_episode(
            eval_env,
            int(eval_seed),
            method,
            agent,
            training=False,
            train_frequency=1,
            trace_path=npz_path,
            initial_uav_positions_xy=initial_uav_positions_xy,
        )
        row["evaluation_seed"] = int(eval_seed)
        rows.append(row)
        if plot_dir is not None and (plot_all_seeds or idx == 0):
            plot_trajectory_diagnostic(
                npz_path,
                plot_dir / f"{trace_prefix}_{int(eval_seed)}_trajectory.png",
                title=f"{plot_title_prefix} | seed={eval_seed}",
            )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VaDi-RL / RL-D2 / D2SAC / PPO / baseline experiment runner.")
    parser.add_argument("--protocol", default="configs/protocol.json")
    parser.add_argument("--method", required=True)
    parser.add_argument("--scenario", default="nominal")
    parser.add_argument("--seed", type=int, default=20260861)
    parser.add_argument("--episodes", type=int, help="Override training episodes.")
    parser.add_argument("--horizon-slots", type=int, help="Override episode horizon slots.")
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        help="Override checkpoint save interval (default 25).",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="PyTorch CPU intra-op thread count (default 1 prevents multi-job contention).",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--stage",
        choices=("all", "train", "val", "test"),
        default="all",
        help="Run full Train->Val->Test pipeline or an individual stage.",
    )
    parser.add_argument(
        "--fixed-uav-starts",
        help=(
            "Optional fixed UAV start XY positions for eval/test, e.g. 'quadrants' "
            "or JSON '[[150,150],[850,150],[150,850]]' (not used in the paper)."
        ),
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip diagnostic plotting.")
    return parser.parse_args()


def parse_fixed_uav_starts(spec: Optional[str]) -> Optional[np.ndarray]:
    if not spec:
        return None
    if spec.strip().lower() == "quadrants":
        return np.asarray(
            [[150.0, 150.0], [850.0, 150.0], [150.0, 850.0], [850.0, 850.0]],
            dtype=np.float64,
        )
    import json as _json
    return np.asarray(_json.loads(spec), dtype=np.float64)


def main() -> None:
    args = parse_args()
    protocol_path = (ROOT / args.protocol).resolve()
    protocol = load_json(protocol_path)
    if args.method not in protocol["methods"]:
        raise ValueError(f"Unknown method {args.method!r}. Available: {list(protocol['methods'])}")
    if args.scenario not in protocol["scenarios"]:
        raise ValueError(f"Unknown scenario {args.scenario!r}.")

    training_cfg = dict(protocol["training"])
    method_spec = protocol["methods"][args.method]
    is_learned = method_spec["family"] != "baseline"

    episodes = int(args.episodes if args.episodes is not None else method_spec.get("episodes", training_cfg["episodes"]))
    horizon = int(args.horizon_slots if args.horizon_slots is not None else training_cfg["horizon_slots"])
    ckpt_interval = int(
        args.checkpoint_interval
        if args.checkpoint_interval is not None
        else training_cfg.get("checkpoint_interval_episodes", 25)
    )
    train_frequency = int(training_cfg.get("train_frequency", 8))

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else (ROOT / protocol["output_root"] / args.scenario / args.method / f"seed_{args.seed}").resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    plot_dir = output_dir / "plots"

    if args.torch_threads > 0:
        torch.set_num_threads(int(args.torch_threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    env_cfg = build_env_config(protocol, args.scenario, horizon, args.seed, method=args.method)
    env = MultiUAVMECEnv(env_cfg)
    agent, agent_cfg = build_agent(env, protocol, args.method, args.seed, args.device)
    fixed_starts = parse_fixed_uav_starts(args.fixed_uav_starts)

    manifest = {
        "protocol_version": protocol["protocol_version"],
        "method": args.method,
        "scenario": args.scenario,
        "seed": args.seed,
        "episodes": episodes,
        "horizon_slots": horizon,
        "checkpoint_interval_episodes": ckpt_interval,
        "environment": asdict(env_cfg),
        "agent": asdict(agent_cfg) if agent_cfg is not None else None,
        "trainable_parameter_count": agent.trainable_parameter_count() if agent is not None else 0,
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": str(agent.device) if agent is not None else "cpu",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        },
    }
    write_json(output_dir / "manifest.json", manifest)

    if args.stage in ("all", "train"):
        energy_cfg = protocol.get("energy_constraint", {})
        ec_enabled = bool(energy_cfg.get("enabled", False) and is_learned)
        energy_dual = np.full(
            env.num_uavs, float(energy_cfg.get("dual_initial_value", 0.0)), dtype=np.float64
        )
        dual_lr = float(energy_cfg.get("dual_learning_rate", 200.0))
        dual_max = float(energy_cfg.get("dual_max_value", 5000.0))

        training_rows: List[Dict[str, Any]] = []
        recent_ep_times: List[float] = []
        t_train_start = time.perf_counter()
        print(
            f"[TRAIN] {args.method} | scenario={args.scenario} | seed={args.seed} "
            f"| episodes={episodes} | device={manifest['runtime']['device']}",
            flush=True,
        )
        for ep in range(episodes):
            ep_t0 = time.perf_counter()
            row = run_episode(
                env,
                episode_seed(args.seed, ep),
                args.method,
                agent,
                training=is_learned,
                train_frequency=train_frequency,
                energy_dual=(energy_dual if ec_enabled else None),
            )
            if ec_enabled:
                energy_ratio = np.asarray(env.cumulative_uav_energy_j, dtype=np.float64) / env.config.uav_energy_budget_j
                energy_dual = np.clip(energy_dual + dual_lr * (energy_ratio - 1.0), 0.0, dual_max)
            row["energy_dual_mean"] = float(np.mean(energy_dual))
            row["energy_dual_max"] = float(np.max(energy_dual))
            row = {"episode": ep, **row}
            training_rows.append(row)
            write_csv(output_dir / "training_metrics.csv", training_rows)

            ep_num = ep + 1
            should_save = (
                ep_num == 1
                or ep_num % ckpt_interval == 0
                or ep_num == episodes
            )
            if is_learned and agent is not None and should_save:
                ckpt_path = ckpt_dir / f"episode_{ep_num:04d}.pt"
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                agent.save(ckpt_path)

            dt = time.perf_counter() - ep_t0
            recent_ep_times.append(dt)
            if len(recent_ep_times) > 10:
                recent_ep_times.pop(0)
            avg_dt = float(np.mean(recent_ep_times))
            eta_str = format_eta(avg_dt * (episodes - ep_num))
            print(
                f"  ep {ep_num:3d}/{episodes} ({dt:4.1f}s | ETA {eta_str:>6s}) | R={row['reward']:8.1f} "
                f"| comp={row['completion_ratio']*100:5.1f}% | AoI={row['mean_aoi_s']:5.2f}s "
                f"| E={row['mean_uav_energy_j']/1000:5.1f}kJ | viol={row['constraint_violation_rate']*100:5.1f}%",
                flush=True,
            )
        print(f"[TRAIN DONE] elapsed={format_eta(time.perf_counter() - t_train_start)}", flush=True)

    if args.stage in ("all", "val"):
        val_seeds = [int(s) for s in protocol["validation"]["seeds"]]
        eval_rows_agg: List[Dict[str, Any]] = []
        print(f"[VAL] {args.method} | scenario={args.scenario} | seeds={val_seeds}", flush=True)

        if is_learned and agent is not None:
            ckpts = sorted(ckpt_dir.glob("episode_*.pt"))
            if not ckpts:
                raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
            val_t0 = time.perf_counter()
            for ckpt_idx, ckpt_path in enumerate(ckpts, start=1):
                ep_num = int(ckpt_path.stem.split("_")[-1])
                agent.load(ckpt_path)
                seed_rows = evaluate_on_seeds(
                    protocol,
                    args.scenario,
                    horizon,
                    args.method,
                    agent,
                    val_seeds,
                    trace_dir=output_dir / "trajectories" / f"episode_{ep_num:04d}",
                    trace_prefix="validation_seed",
                    plot_dir=(None if args.no_plots else plot_dir / "validation" / f"episode_{ep_num:04d}"),
                    plot_title_prefix=f"{args.method} VAL ep={ep_num}",
                    plot_all_seeds=False,
                    initial_uav_positions_xy=fixed_starts,
                )
                agg = aggregate_evaluation(seed_rows, training_episode=ep_num)
                eval_rows_agg.append(agg)
                val_avg = (time.perf_counter() - val_t0) / ckpt_idx
                val_eta = format_eta(val_avg * (len(ckpts) - ckpt_idx))
                print(
                    f"  val ep {ep_num:4d} ({ckpt_idx:2d}/{len(ckpts)} | ETA {val_eta:>6s}) | R={agg['reward_mean']:8.1f} "
                    f"| comp={agg['completion_ratio_mean']*100:5.1f}% "
                    f"| AoI={agg['mean_aoi_s_mean']:5.2f}s "
                    f"| viol={agg['constraint_violation_rate_mean']*100:5.1f}%",
                    flush=True,
                )
        else:
            seed_rows = evaluate_on_seeds(
                protocol,
                args.scenario,
                horizon,
                args.method,
                None,
                val_seeds,
                trace_dir=output_dir / "trajectories" / "episode_0001",
                trace_prefix="validation_seed",
                plot_dir=(None if args.no_plots else plot_dir / "validation"),
                plot_title_prefix=f"{args.method} VAL",
                plot_all_seeds=False,
                initial_uav_positions_xy=fixed_starts,
            )
            agg = aggregate_evaluation(seed_rows, training_episode=1)
            eval_rows_agg.append(agg)
            print(
                f"  val baseline | R={agg['reward_mean']:8.1f} "
                f"| comp={agg['completion_ratio_mean']*100:5.1f}% "
                f"| AoI={agg['mean_aoi_s_mean']:5.2f}s",
                flush=True,
            )

        write_csv(output_dir / "evaluation_metrics.csv", eval_rows_agg)
        enforce_energy = bool(protocol.get("energy_constraint", {}).get("enabled", False))
        selection = select_best_checkpoint(
            eval_rows_agg, enforce_energy_feasibility=enforce_energy
        )
        if selection is not None:
            best_ep = int(selection["training_episode"])
            if is_learned:
                src_ckpt = ckpt_dir / f"episode_{best_ep:04d}.pt"
                best_ckpt = ckpt_dir / "best.pt"
                shutil.copy2(src_ckpt, best_ckpt)
                selection["checkpoint_path"] = str(best_ckpt)
                selection["source_checkpoint"] = str(src_ckpt)
            write_json(output_dir / "selected_checkpoint.json", selection)
            print(
                f"[VAL BEST] ep={best_ep} | R={selection['metric_value']:.1f}",
                flush=True,
            )
        if not args.no_plots and (output_dir / "training_metrics.csv").exists():
            plot_training_curves(
                output_dir / "training_metrics.csv",
                output_dir / "evaluation_metrics.csv",
                plot_dir / "training_curves.png",
                title=f"{args.method} ({args.scenario}, seed={args.seed})",
            )

    if args.stage in ("all", "test"):
        test_seeds = [int(s) for s in protocol["final_test"]["seeds"]]
        selected_ep = 1
        if is_learned and agent is not None:
            best_ckpt = ckpt_dir / "best.pt"
            if not best_ckpt.exists():
                raise FileNotFoundError(f"best.pt not found at {best_ckpt}; run validation first.")
            agent.load(best_ckpt)
            sel_path = output_dir / "selected_checkpoint.json"
            if sel_path.exists():
                selected_ep = int(load_json(sel_path)["training_episode"])

        print(
            f"[TEST] {args.method} (best ep={selected_ep}) | scenario={args.scenario} | seeds={test_seeds}",
            flush=True,
        )
        test_rows = evaluate_on_seeds(
            protocol,
            args.scenario,
            horizon,
            args.method,
            agent,
            test_seeds,
            trace_dir=output_dir / "trajectories" / "final_test",
            trace_prefix="final_test_seed",
            plot_dir=(None if args.no_plots else plot_dir / "test"),
            plot_title_prefix=f"{args.method} TEST (best ep={selected_ep})",
            plot_all_seeds=True,
            initial_uav_positions_xy=fixed_starts,
        )
        agg_test = aggregate_evaluation(test_rows, training_episode=selected_ep)
        write_csv(output_dir / "final_test_episode_metrics.csv", test_rows)
        write_csv(output_dir / "final_test_metrics.csv", [agg_test])
        write_json(
            output_dir / "final_test_manifest.json",
            {
                "method": args.method,
                "scenario": args.scenario,
                "training_seed": args.seed,
                "selected_episode": selected_ep,
                "evaluation_seeds": test_seeds,
            },
        )
        print(
            f"[TEST DONE] R={agg_test['reward_mean']:8.1f} ± {agg_test['reward_std']:.1f} "
            f"| comp={agg_test['completion_ratio_mean']*100:5.1f}% "
            f"| AoI={agg_test['mean_aoi_s_mean']:5.2f}s "
            f"| E={agg_test['mean_uav_energy_j_mean']/1000:5.1f}kJ "
            f"| viol={agg_test['constraint_violation_rate_mean']*100:5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
