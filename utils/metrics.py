from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def load_json(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
    os.replace(tmp, path)


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    for row in rows[1:]:
        for k in row.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def read_csv(path: Path) -> List[Dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


LEARNING_METRIC_KEYS = (
    "critic_loss",
    "critic_loss_q1",
    "critic_loss_q2",
    "critic_q_disagreement",
    "mean_abs_td_error",
    "policy_loss",
    "policy_objective_before",
    "policy_objective_after",
    "policy_old_kl_before",
    "policy_old_kl_after",
    "policy_update_accepted",
    "policy_rollback",
    "policy_rollback_count",
    "policy_entropy",
    "ppo_approx_kl",
    "ppo_clip_fraction",
    "ppo_update_epochs",
    "ppo_explained_variance",
    "pmd_entropy",
    "pmd_effective_sample_size",
    "pmd_empirical_kl",
    "pmd_temperature_mean",
    "replay_feasible_fraction",
)


def summarize_episode(
    reward: float,
    infos: List[Dict[str, Any]],
    policy_inference_times: List[float],
    projection_times: List[float],
    learning_times: List[float],
    learning_metrics: List[Dict[str, float]],
) -> Dict[str, float]:
    last = infos[-1]
    sums = {
        key: float(sum(np.sum(info[key]) for info in infos))
        for key in (
            "propulsion_energy_j",
            "local_computing_energy_j",
            "uav_bs_communication_energy_j",
        )
    }
    transferred = {
        key: float(sum(np.sum(info[key]) for info in infos))
        for key in ("collected_data_bits", "offloaded_data_bits")
    }
    learned: Dict[str, float] = {}
    for key in LEARNING_METRIC_KEYS:
        vals = [float(item[key]) for item in learning_metrics if key in item]
        finite = [v for v in vals if math.isfinite(v)]
        learned[key] = float(np.mean(finite)) if finite else float("nan")

    total_energy = sum(sums.values())
    reward_components = {
        key: float(sum(float(info.get(key, 0.0)) for info in infos))
        for key in (
            "reward_completion",
            "reward_aoi",
            "reward_energy",
            "reward_energy_constraint",
            "reward_drop",
            "reward_violation",
        )
    }
    objective_reward = float(sum(float(info["objective_reward"]) for info in infos))
    per_uav_energy = np.asarray(last["cumulative_uav_energy_j"], dtype=np.float64)
    energy_budget = float(last["uav_energy_budget_j"])
    energy_util = per_uav_energy / max(energy_budget, 1e-9)

    aoi_infos = [info for info in infos if info.get("aoi_scored", True)] or infos
    aoi_samples = np.concatenate(
        [np.asarray(info["device_aoi"], dtype=np.float64) for info in aoi_infos]
    )
    aoi_samples_s = np.concatenate(
        [np.asarray(info["device_aoi_s"], dtype=np.float64) for info in aoi_infos]
    )
    uav_buf = np.concatenate(
        [np.asarray(info["uav_buffer_occupancy"], dtype=np.float64) for info in infos]
    )
    bs_q = np.concatenate(
        [np.asarray(info["bs_queue_occupancy"], dtype=np.float64) for info in infos]
    )
    total_decision_times = np.asarray(policy_inference_times) + np.asarray(
        projection_times
    )

    return {
        "reward": float(reward),
        "objective_reward": objective_reward,
        **reward_components,
        "completion_ratio": float(last["completion_ratio"]),
        "admitted_completion_ratio": float(last["admitted_completion_ratio"]),
        "collection_ratio": float(last["collection_ratio"]),
        "unfinished_admitted_ratio": float(last["unfinished_admitted_ratio"]),
        "drop_ratio": float(last["drop_ratio"]),
        "deadline_drop_ratio": float(last["deadline_drop_ratio"]),
        "supersession_ratio": float(last["supersession_ratio"]),
        "mean_aoi": float(np.mean(aoi_samples)),
        "p95_aoi": float(np.percentile(aoi_samples, 95)),
        "terminal_mean_aoi": float(last["mean_aoi"]),
        "mean_aoi_s": float(np.mean(aoi_samples_s)),
        "p95_aoi_s": float(np.percentile(aoi_samples_s, 95)),
        "terminal_mean_aoi_s": float(last["mean_aoi_s"]),
        "mean_task_completion_time_s": float(last["mean_task_completion_time_s"]),
        "p95_task_completion_time_s": float(last["p95_task_completion_time_s"]),
        "generated_tasks": float(last["generated_tasks"]),
        "collected_tasks": float(last["collected_tasks"]),
        "completed_on_time": float(last["completed_on_time"]),
        "dropped_deadline": float(last["dropped_deadline"]),
        "dropped_deadline_pending": float(last["dropped_deadline_pending"]),
        "dropped_deadline_admitted": float(last["dropped_deadline_admitted"]),
        "dropped_superseded": float(last["dropped_superseded"]),
        "total_uav_energy_j": float(total_energy),
        "mean_uav_energy_j": float(np.mean(per_uav_energy)),
        "max_uav_energy_j": float(np.max(per_uav_energy)),
        "uav_energy_budget_j": energy_budget,
        "mean_energy_budget_utilization": float(np.mean(energy_util)),
        "max_energy_budget_utilization": float(np.max(energy_util)),
        "energy_budget_violation_rate": float(np.mean(energy_util > 1.0)),
        "energy_budget_excess_ratio": float(np.mean(np.maximum(energy_util - 1.0, 0.0))),
        "propulsion_energy_j": sums["propulsion_energy_j"],
        "local_computing_energy_j": sums["local_computing_energy_j"],
        "communication_energy_j": sums["uav_bs_communication_energy_j"],
        "collected_data_mbit": transferred["collected_data_bits"] / 1.0e6,
        "offloaded_data_mbit": transferred["offloaded_data_bits"] / 1.0e6,
        "completed_tasks_per_kj": float(
            1000.0 * last["completed_on_time"] / max(total_energy, 1e-9)
        ),
        "constraint_violation_rate": float(
            np.mean([not info["joint_action_feasible"] for info in infos])
        ),
        "projected_uav_action_rate": float(
            np.sum([info["projected_uav_action_count"] for info in infos])
            / max(len(infos) * len(per_uav_energy), 1)
        ),
        "max_uav_buffer_occupancy": float(np.max(uav_buf)),
        "mean_uav_buffer_occupancy": float(np.mean(uav_buf)),
        "p95_uav_buffer_occupancy": float(np.percentile(uav_buf, 95)),
        "max_bs_queue_occupancy": float(np.max(bs_q)),
        "mean_bs_queue_occupancy": float(np.mean(bs_q)),
        "p95_bs_queue_occupancy": float(np.percentile(bs_q, 95)),
        "policy_inference_time_mean_s": float(np.mean(policy_inference_times)),
        "policy_inference_time_p95_s": float(np.percentile(policy_inference_times, 95)),
        "policy_inference_time_total_s": float(np.sum(policy_inference_times)),
        "action_projection_time_mean_s": float(np.mean(projection_times)),
        "action_projection_time_p95_s": float(np.percentile(projection_times, 95)),
        "action_projection_time_total_s": float(np.sum(projection_times)),
        "total_decision_time_mean_s": float(np.mean(total_decision_times)),
        "total_decision_time_p95_s": float(np.percentile(total_decision_times, 95)),
        "total_decision_time_total_s": float(np.sum(total_decision_times)),
        "action_time_mean_s": float(np.mean(total_decision_times)),
        "action_time_p95_s": float(np.percentile(total_decision_times, 95)),
        "action_time_total_s": float(np.sum(total_decision_times)),
        "learning_time_mean_s": float(np.mean(learning_times)) if learning_times else 0.0,
        "learning_time_total_s": float(np.sum(learning_times)),
        "gradient_update_count": float(len(learning_metrics)),
        **learned,
    }


def episode_local_diagnostics(
    before: Dict[str, float], after: Dict[str, float]
) -> Dict[str, float]:
    result = dict(after)
    for key in (
        "candidate_proposals",
        "policy_rollback_count",
        "exploration_actions",
        "feasibility_mask_queries",
        "feasibility_mask_total_tokens",
        "feasibility_mask_pruned_tokens",
    ):
        result[key] = max(float(after.get(key, 0.0) - before.get(key, 0.0)), 0.0)
    mask_total = result.get("feasibility_mask_total_tokens", 0.0)
    result["feasibility_mask_pruning_rate"] = (
        result.get("feasibility_mask_pruned_tokens", 0.0) / max(mask_total, 1.0)
    )
    env_steps = max(
        float(after.get("environment_steps", 0.0) - before.get("environment_steps", 0.0)),
        1.0,
    )
    result["post_warmup_exploration_fraction"] = (
        result.get("exploration_actions", 0.0) / env_steps
    )
    return result


EVAL_AGGREGATE_KEYS = (
    "reward",
    "objective_reward",
    "discounted_reward",
    "discounted_objective_reward",
    "reward_completion",
    "reward_aoi",
    "reward_energy",
    "reward_energy_constraint",
    "reward_drop",
    "reward_violation",
    "completion_ratio",
    "admitted_completion_ratio",
    "collection_ratio",
    "unfinished_admitted_ratio",
    "drop_ratio",
    "deadline_drop_ratio",
    "supersession_ratio",
    "mean_aoi",
    "p95_aoi",
    "terminal_mean_aoi",
    "mean_aoi_s",
    "p95_aoi_s",
    "terminal_mean_aoi_s",
    "mean_task_completion_time_s",
    "p95_task_completion_time_s",
    "total_uav_energy_j",
    "mean_uav_energy_j",
    "max_uav_energy_j",
    "uav_energy_budget_j",
    "mean_energy_budget_utilization",
    "max_energy_budget_utilization",
    "energy_budget_violation_rate",
    "energy_budget_excess_ratio",
    "propulsion_energy_j",
    "local_computing_energy_j",
    "communication_energy_j",
    "collected_data_mbit",
    "offloaded_data_mbit",
    "completed_tasks_per_kj",
    "constraint_violation_rate",
    "projected_uav_action_rate",
    "max_uav_buffer_occupancy",
    "mean_uav_buffer_occupancy",
    "p95_uav_buffer_occupancy",
    "max_bs_queue_occupancy",
    "mean_bs_queue_occupancy",
    "p95_bs_queue_occupancy",
    "wait_action_fraction",
    "collect_action_fraction",
    "local_action_fraction",
    "offload_action_fraction",
    "bs_0_offload_fraction",
    "bs_1_offload_fraction",
    "bs_2_offload_fraction",
    "mbs_offload_fraction",
    "sbs_offload_fraction",
    "mean_horizontal_speed_mps",
    "p95_horizontal_speed_mps",
    "hover_action_fraction",
    "mean_movement_distance_m",
    "policy_inference_time_mean_s",
    "policy_inference_time_p95_s",
    "policy_inference_time_total_s",
    "action_projection_time_mean_s",
    "action_projection_time_p95_s",
    "action_projection_time_total_s",
    "total_decision_time_mean_s",
    "total_decision_time_p95_s",
    "total_decision_time_total_s",
    "action_time_mean_s",
    "action_time_p95_s",
    "action_time_total_s",
    "feasibility_mask_queries",
    "feasibility_mask_pruning_rate",
)


def aggregate_evaluation(rows: List[Dict[str, Any]], training_episode: int) -> Dict[str, Any]:
    result: Dict[str, Any] = {"training_episode": int(training_episode)}
    for key in EVAL_AGGREGATE_KEYS:
        values = np.asarray([row.get(key, float("nan")) for row in rows], dtype=np.float64)
        finite = values[np.isfinite(values)]
        result[f"{key}_mean"] = float(np.mean(finite)) if finite.size else float("nan")
        result[f"{key}_std"] = (
            float(np.std(finite, ddof=1))
            if finite.size > 1
            else (0.0 if finite.size == 1 else float("nan"))
        )
    return result


def select_best_checkpoint(
    evaluation_rows: List[Dict[str, Any]],
    energy_excess_tolerance: float = 0.01,
    enforce_energy_feasibility: bool = False,
) -> Optional[Dict[str, Any]]:
    eligible = []
    for row in evaluation_rows:
        reward_val = float(row.get("reward_mean", float("nan")))
        episode = int(float(row.get("training_episode", 0)))
        energy_excess = float(row.get("energy_budget_excess_ratio_mean", 0.0))
        if episode > 0 and math.isfinite(reward_val) and math.isfinite(energy_excess):
            eligible.append((reward_val, max(energy_excess, 0.0), episode, row))
    if not eligible:
        return None
    if not enforce_energy_feasibility:
        best_reward, best_excess, best_ep, best_row = max(
            eligible, key=lambda item: (item[0], -item[2])
        )
        rule = "max validation reward_mean (earliest checkpoint breaks ties)"
        metric_name = "reward_mean"
    else:
        feasible = [item for item in eligible if item[1] <= energy_excess_tolerance]
        if feasible:
            best_reward, best_excess, best_ep, best_row = max(
                feasible, key=lambda item: (item[0], -item[2])
            )
            rule = "max validation reward_mean among checkpoints within 1% energy excess"
        else:
            best_reward, best_excess, best_ep, best_row = min(
                eligible, key=lambda item: (item[1], -item[0], item[2])
            )
            rule = "min validation energy excess when none within 1%, then max reward_mean"
        metric_name = "feasible-first reward_mean"
    return {
        "training_episode": best_ep,
        "selection_metric": metric_name,
        "selection_rule": rule,
        "metric_value": best_reward,
        "energy_budget_excess_ratio_mean": best_excess,
        "evaluation_row": best_row,
    }


def save_trajectory_npz(
    trace_path: Path,
    env: Any,
    trace_positions: List[np.ndarray],
    trace_aoi: List[np.ndarray],
    trace_energy: List[np.ndarray],
    trace_bs_queue: List[np.ndarray],
    trace_completion_ratio: List[float],
    submitted_actions: np.ndarray,
    executed_actions: np.ndarray,
    result: Dict[str, float],
    **slot_arrays: np.ndarray,
) -> None:
    trace_path = Path(trace_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        trace_path,
        uav_positions=np.stack(trace_positions),
        device_positions=np.asarray(env.device_positions, dtype=np.float64),
        bs_positions=np.asarray(env.bs_positions, dtype=np.float64),
        bs_types=np.asarray(env.bs_types),
        bs_labels=np.asarray(env.bs_labels),
        actions=executed_actions,
        submitted_actions=submitted_actions,
        executed_actions=executed_actions,
        device_aoi_s=np.stack(trace_aoi),
        cumulative_uav_energy_j=np.stack(trace_energy),
        bs_queue_occupancy=np.stack(trace_bs_queue),
        slot_completion_ratio=np.asarray(trace_completion_ratio, dtype=np.float64),
        slot_duration_s=np.asarray(env.config.slot_duration_s),
        area_width_m=np.asarray(env.config.area_width_m),
        area_height_m=np.asarray(env.config.area_height_m),
        bs_coverage_radius_m=np.asarray(
            getattr(env.config, "min_device_bs_separation_m", 0.0)
        ),
        completion_ratio=np.asarray(result["completion_ratio"]),
        mean_aoi_s=np.asarray(result["mean_aoi_s"]),
        total_uav_energy_j=np.asarray(result["total_uav_energy_j"]),
        mean_uav_energy_j=np.asarray(result["mean_uav_energy_j"]),
        constraint_violation_rate=np.asarray(result["constraint_violation_rate"]),
        reward=np.asarray(result["reward"]),
        **slot_arrays,
    )
