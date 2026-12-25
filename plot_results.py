from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parent
DEFAULT_FONT_DIR = ROOT / "assets" / "fonts"

METHOD_LABELS = {
    "random": "Random",
    "nearest_greedy": "Nearest-Greedy",
    "ppo": "PPO",
    "d2sac": "D²SAC",
    "diffusion": "RL-D²",
    "rld2_eaw": "RL-D² with EAW",
    "masked_diffusion": "VaDi-RL",
    "vadi_w1": "β = 1 (w/o EAW)",
    "vadi_w2": "β = 2",
    "vadi_w4": "β = 4",
    "vadi_w6": "β = 6",
    "vadi_w8": "β = 8",
}
COLORS = {
    "random": "#CDCDCD",
    "nearest_greedy": "#AEA58E",
    "ppo": "#577185",
    "d2sac": "#8B7094",
    "diffusion": "#8C8C8C",
    "rld2_eaw": "#5F5F5F",
    "masked_diffusion": "#AA5558",
    "vadi_w1": "#7F8C8D",
    "vadi_w2": "#56B4E9",
    "vadi_w4": "#AA5558",
    "vadi_w6": "#009E73",
    "vadi_w8": "#CC79A7",
}
HATCHES = {
    "random": "/",
    "nearest_greedy": "\\",
    "ppo": ".",
    "d2sac": "x",
    "diffusion": "-",
    "rld2_eaw": "|",
    "masked_diffusion": "+",
}
UAV_COLORS = ("#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00")
MODE_NAMES = ("WAIT", "COLLECT", "LOCAL", "OFFLOAD")
MODE_COLORS = ("#95A5A6", "#2ECC71", "#3498DB", "#E74C3C")


@dataclass(frozen=True)
class MetricSpec:
    ylabel: str
    scale: float = 1.0
    fmt: str = "{:.2f}"
    bounded_pct: bool = False


METRICS: Dict[str, MetricSpec] = {
    "completion_ratio": MetricSpec("On-time task completion (%)", 100.0, "{:.1f}", True),
    "mean_aoi_s": MetricSpec("Average AoI (s)", 1.0, "{:.2f}", False),
    "mean_task_completion_time_s": MetricSpec("Mean task latency (s)", 1.0, "{:.2f}", False),
    "mean_uav_energy_j": MetricSpec("Average UAV energy (kJ/UAV)", 1.0e-3, "{:.1f}", False),
    "completed_tasks_per_kj": MetricSpec("Completed tasks per kJ", 1.0, "{:.2f}", False),
    "constraint_violation_rate": MetricSpec("Joint-action projection rate (%)", 100.0, "{:.2f}", True),
    "projected_uav_action_rate": MetricSpec("Projected per-UAV actions (%)", 100.0, "{:.2f}", True),
    "deadline_drop_ratio": MetricSpec("Deadline drop ratio (%)", 100.0, "{:.2f}", True),
    "action_time_mean_s": MetricSpec("Decision time (ms)", 1000.0, "{:.1f}", False),
    "reward": MetricSpec("Episode reward", 1.0, "{:.1f}", False),
}


def configure_style(font_dir: Optional[Path] = DEFAULT_FONT_DIR) -> None:
    if font_dir is not None and Path(font_dir).exists():
        for suffix in ("*.ttf", "*.otf"):
            for fp in sorted(Path(font_dir).glob(suffix)):
                try:
                    mpl.font_manager.fontManager.addfont(str(fp))
                except Exception:
                    pass
    try:
        findfont(FontProperties(family="Times New Roman"), fallback_to_default=False)
        serif = ["Times New Roman"]
    except ValueError:
        serif = ["DejaVu Serif"]
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": serif,
            "mathtext.fontset": "stix",
            "axes.linewidth": 1.3,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _finite(val: Any) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_trajectory_diagnostic(
    npz_path: Path,
    output_path: Path,
    title: str = "",
) -> None:
    configure_style()
    with np.load(npz_path, allow_pickle=False) as d:
        positions = np.asarray(d["uav_positions"], dtype=np.float64)
        devices = np.asarray(d["device_positions"], dtype=np.float64)
        stations = np.asarray(d["bs_positions"], dtype=np.float64)
        bs_types = np.asarray(d["bs_types"]).astype(str)
        actions = np.asarray(d["executed_actions"], dtype=np.int32)
        aoi_s = np.asarray(d["device_aoi_s"], dtype=np.float64)
        width = float(np.asarray(d["area_width_m"]).reshape(()))
        height = float(np.asarray(d["area_height_m"]).reshape(()))
        bs_cov_r = (
            float(np.asarray(d["bs_coverage_radius_m"]).reshape(()))
            if "bs_coverage_radius_m" in d
            else 0.0
        )
        comp_ratio = float(np.asarray(d["completion_ratio"]).reshape(()))
        mean_aoi = float(np.asarray(d["mean_aoi_s"]).reshape(()))
        total_energy = float(np.asarray(d["total_uav_energy_j"]).reshape(()))
        viol_rate = float(np.asarray(d["constraint_violation_rate"]).reshape(())) if "constraint_violation_rate" in d else 0.0
        reward_val = float(np.asarray(d["reward"]).reshape(())) if "reward" in d else math.nan
        slot_comp = (
            np.asarray(d["slot_completion_ratio"], dtype=np.float64)
            if "slot_completion_ratio" in d
            else None
        )

    num_uavs = positions.shape[1]
    modes = actions[:, :, 2]

    fig = plt.figure(figsize=(18.5, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.1, 0.85], wspace=0.28)

    ax0 = fig.add_subplot(gs[0, 0])
    for uav in range(num_uavs):
        color = UAV_COLORS[uav % len(UAV_COLORS)]
        xy = positions[:, uav, :2]
        ax0.plot(xy[:, 0], xy[:, 1], color=color, linewidth=2.0, alpha=0.85, label=f"UAV {uav+1}")
        collect_mask = modes[:, uav] == 1
        if np.any(collect_mask):
            ax0.scatter(
                xy[:-1][collect_mask, 0],
                xy[:-1][collect_mask, 1],
                s=14,
                color=color,
                alpha=0.45,
                marker="o",
                zorder=4,
            )
        ax0.scatter(xy[0, 0], xy[0, 1], marker="o", s=110, color=color, edgecolor="black", linewidth=1.2, zorder=8)
        ax0.annotate(f"S{uav+1}", (xy[0, 0], xy[0, 1]), xytext=(5, 5), textcoords="offset points", fontsize=10, fontweight="bold")
        ax0.scatter(xy[-1, 0], xy[-1, 1], marker="X", s=125, color=color, edgecolor="black", linewidth=1.2, zorder=8)

    ax0.scatter(devices[:, 0], devices[:, 1], marker="^", s=75, color="#F0C419", edgecolor="black", linewidth=0.9, zorder=6, label="IoT Device")
    for idx, (xy, btype) in enumerate(zip(stations, bs_types)):
        if bs_cov_r > 0.0:
            cov_circle = Circle(
                (xy[0], xy[1]),
                bs_cov_r,
                facecolor="#E15759",
                alpha=0.08,
                edgecolor="#E15759",
                linestyle="--",
                linewidth=1.4,
                zorder=2,
                label=f"BS Coverage (R={int(bs_cov_r)}m)" if idx == 0 else None,
            )
            ax0.add_patch(cov_circle)
        label_bs = "BS" if len(stations) == 1 else btype
        ax0.scatter(
            xy[0], xy[1],
            marker="s" if (btype == "MBS" or len(stations) == 1) else "D",
            s=130,
            color="#E15759" if (btype == "MBS" or len(stations) == 1) else "#7F8C8D",
            edgecolor="black",
            linewidth=1.0,
            zorder=7,
            label=label_bs if idx == 0 else None,
        )
        ax0.annotate(label_bs, (xy[0], xy[1]), xytext=(6, -13), textcoords="offset points", fontsize=9.5, fontweight="bold")

    ax0.set_xlim(0, width)
    ax0.set_ylim(0, height)
    ax0.set_aspect("equal", adjustable="box")
    ax0.set_xlabel("X (m)", fontsize=12)
    ax0.set_ylabel("Y (m)", fontsize=12)
    ax0.set_title("(a) UAV Trajectories & Nodes", fontsize=13, fontweight="bold")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    ax1 = fig.add_subplot(gs[0, 1])
    mean_aoi_curve = np.mean(aoi_s[1:], axis=1)
    slots = np.arange(1, len(mean_aoi_curve) + 1)
    l1 = ax1.plot(slots, mean_aoi_curve, color="#D55E00", linewidth=2.0, label="Mean AoI (s)")
    ax1.set_xlabel("Time Slot", fontsize=12)
    ax1.set_ylabel("Mean AoI (s)", color="#D55E00", fontsize=12)
    ax1.tick_params(axis="y", labelcolor="#D55E00")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.set_title("(b) AoI & Completion Over Time", fontsize=13, fontweight="bold")

    lines = list(l1)
    if slot_comp is not None and len(slot_comp) == len(slots):
        ax1b = ax1.twinx()
        l2 = ax1b.plot(slots, slot_comp * 100.0, color="#0072B2", linewidth=2.0, linestyle="--", label="Completion Ratio (%)")
        ax1b.set_ylabel("Completion Ratio (%)", color="#0072B2", fontsize=12)
        ax1b.tick_params(axis="y", labelcolor="#0072B2")
        ax1b.set_ylim(0, 105)
        lines += list(l2)
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=9.5, framealpha=0.9)

    ax2 = fig.add_subplot(gs[0, 2])
    fracs = [float(np.mean(modes == m) * 100.0) for m in range(4)]
    bars = ax2.bar(MODE_NAMES, fracs, color=MODE_COLORS, edgecolor="#333333", linewidth=1.0)
    for bar, val in zip(bars, fracs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax2.set_ylim(0, max(max(fracs) + 18.0, 50.0))
    ax2.set_ylabel("Action Share (%)", fontsize=12)
    ax2.set_title("(c) Service Action Composition", fontsize=13, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)

    kpi_text = (
        f"Completion : {comp_ratio * 100:.1f}%\n"
        f"Mean AoI   : {mean_aoi:.2f} s\n"
        f"Energy/UAV : {total_energy / max(num_uavs, 1) / 1000.0:.1f} kJ\n"
        f"Violations : {viol_rate * 100:.1f}%\n"
        f"Reward     : {reward_val:.1f}"
    )
    ax2.text(
        0.97,
        0.96,
        kpi_text,
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8F9FA", "edgecolor": "#BDC3C7"},
    )

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.99)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    training_csv: Path,
    eval_csv: Path,
    output_path: Path,
    title: str = "",
) -> None:
    configure_style()
    train_rows = _read_csv(training_csv)
    eval_rows = _read_csv(eval_csv)
    if not train_rows:
        return

    ep_tr = [int(float(r["episode"])) + 1 for r in train_rows]
    ep_ev = [int(float(r["training_episode"])) for r in eval_rows]

    panels = [
        ("reward", "reward_mean", "Episode Reward", 1.0),
        ("completion_ratio", "completion_ratio_mean", "On-Time Completion (%)", 100.0),
        ("mean_aoi_s", "mean_aoi_s_mean", "Mean AoI (s)", 1.0),
        ("constraint_violation_rate", "constraint_violation_rate_mean", "Violation Rate (%)", 100.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))
    for ax, (tr_k, ev_k, ylabel, scale) in zip(axes.ravel(), panels):
        y_tr = [_finite(r.get(tr_k)) * scale for r in train_rows]
        ax.plot(ep_tr, y_tr, color="#56B4E9", alpha=0.65, linewidth=1.6, label="Train")
        if len(y_tr) >= 5:
            win = min(10, len(y_tr))
            kernel = np.ones(win) / win
            smooth = np.convolve(y_tr, kernel, mode="valid")
            ax.plot(ep_tr[win - 1 :], smooth, color="#0072B2", linewidth=2.2, label=f"Train (MA{win})")
        if eval_rows:
            y_ev = [_finite(r.get(ev_k)) * scale for r in eval_rows]
            ax.plot(ep_ev, y_ev, color="#D55E00", marker="o", linewidth=2.2, markersize=6, label="Validation")
        ax.set_xlabel("Episode", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=9.5)

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _seed_mean_ci(values: Sequence[float]) -> Tuple[float, float, int]:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return math.nan, math.nan, 0
    mean = float(np.mean(arr))
    if n == 1:
        return mean, math.nan, 1
    se = float(np.std(arr, ddof=1) / math.sqrt(n))
    ci = float(student_t.ppf(0.975, df=n - 1) * se)
    return mean, ci, n


def collect_method_summaries(
    result_root: Path,
    scenario: str,
    methods: Sequence[str],
    split: str = "final_test",
) -> Dict[str, Dict[str, Tuple[float, float, int]]]:
    summaries: Dict[str, Dict[str, Tuple[float, float, int]]] = {}
    csv_name = "final_test_metrics.csv" if split == "final_test" else "evaluation_metrics.csv"
    for method in methods:
        method_dir = result_root / scenario / method
        if not method_dir.exists():
            continue
        seed_rows = []
        for seed_dir in sorted(method_dir.glob("seed_*")):
            if not seed_dir.is_dir():
                continue
            if split == "validation" and (seed_dir / "selected_checkpoint.json").exists():
                sel = json.loads((seed_dir / "selected_checkpoint.json").read_text(encoding="utf-8"))
                row = sel.get("evaluation_row")
                if row:
                    seed_rows.append(row)
                    continue
            rows = _read_csv(seed_dir / csv_name)
            if rows:
                seed_rows.append(rows[-1])
        if not seed_rows:
            continue
        summaries[method] = {}
        for metric in METRICS:
            vals = [_finite(r.get(f"{metric}_mean")) for r in seed_rows]
            summaries[method][metric] = _seed_mean_ci(vals)
    return summaries


def plot_method_comparison_bars(
    summaries: Mapping[str, Mapping[str, Tuple[float, float, int]]],
    methods: Sequence[str],
    output_dir: Path,
    prefix: str = "nominal",
) -> None:
    configure_style()
    present = [m for m in methods if m in summaries]
    if not present:
        return

    summary_rows = []
    for m in present:
        row: Dict[str, Any] = {"method": m, "label": METHOD_LABELS.get(m, m).replace("\n", " ")}
        for metric, spec in METRICS.items():
            mean, ci, n = summaries[m][metric]
            row[f"{metric}_mean"] = mean * spec.scale if math.isfinite(mean) else ""
            row[f"{metric}_ci95"] = ci * spec.scale if math.isfinite(ci) else ""
            row[f"{metric}_n"] = n
        summary_rows.append(row)
    out_csv = output_dir / f"{prefix}_summary.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    plot_metrics = (
        ("completion_ratio", "fig_completion_ratio"),
        ("mean_aoi_s", "fig_mean_aoi"),
        ("mean_task_completion_time_s", "fig_completion_time"),
        ("mean_uav_energy_j", "fig_mean_uav_energy"),
        ("constraint_violation_rate", "fig_constraint_violation"),
        ("reward", "fig_reward"),
    )
    for metric_name, stem in plot_metrics:
        spec = METRICS[metric_name]
        vals = np.asarray([summaries[m][metric_name][0] * spec.scale for m in present])
        errs = np.asarray([summaries[m][metric_name][1] * spec.scale for m in present])
        if not np.any(np.isfinite(vals)):
            continue
        x = np.arange(len(present))
        fig, ax = plt.subplots(figsize=(max(8.5, 1.7 * len(present)), 5.8))
        plot_errs = np.where(np.isfinite(errs), errs, 0.0)
        bars = ax.bar(
            x,
            np.where(np.isfinite(vals), vals, 0.0),
            yerr=plot_errs if np.any(np.isfinite(errs)) else None,
            width=0.62,
            color=[COLORS.get(m, "#7F8C8D") for m in present],
            edgecolor="#333333",
            linewidth=1.2,
            hatch=[HATCHES.get(m, "") for m in present],
            error_kw={"ecolor": "#333333", "elinewidth": 1.6, "capsize": 5},
            zorder=3,
        )
        ax.set_ylabel(spec.ylabel, fontsize=14)
        ax.set_xticks(x, [METHOD_LABELS.get(m, m) for m in present], fontsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

        finite_v = vals[np.isfinite(vals)]
        ymin = min(0.0, float(np.min(finite_v - plot_errs[np.isfinite(vals)])) * 1.15)
        ymax = max(0.0, float(np.max(finite_v + plot_errs[np.isfinite(vals)])) * 1.18)
        if spec.bounded_pct and ymax >= 70.0:
            ymax = 108.0
        if abs(ymax - ymin) < 1e-9:
            ymax = ymin + 1.0
        ax.set_ylim(ymin, ymax)

        for bar, v, e in zip(bars, vals, plot_errs):
            if not math.isfinite(v):
                continue
            y_pos = (v + e + (ymax - ymin) * 0.02) if v >= 0 else (v - e - (ymax - ymin) * 0.05)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                spec.fmt.format(v),
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=11,
                fontweight="bold",
            )
        fig.tight_layout()
        fig.savefig(output_dir / f"{prefix}_{stem}.png", bbox_inches="tight")
        fig.savefig(output_dir / f"{prefix}_{stem}.pdf", bbox_inches="tight")
        plt.close(fig)


def plot_multi_method_convergence(
    result_root: Path,
    scenario: str,
    methods: Sequence[str],
    output_dir: Path,
) -> None:
    configure_style()
    metrics_to_plot = [
        ("reward", "Episode Reward", 1.0),
        ("completion_ratio", "On-Time Completion (%)", 100.0),
        ("mean_aoi_s", "Mean AoI (s)", 1.0),
        ("constraint_violation_rate", "Violation Rate (%)", 100.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
    any_plotted = False
    for method in methods:
        method_dir = result_root / scenario / method
        if not method_dir.exists():
            continue
        seed_csvs = sorted(method_dir.glob("seed_*/training_metrics.csv"))
        if not seed_csvs:
            continue
        seed_tables = [_read_csv(p) for p in seed_csvs]
        seed_tables = [t for t in seed_tables if t]
        if not seed_tables:
            continue
        min_len = min(len(t) for t in seed_tables)
        episodes = np.arange(1, min_len + 1)
        color = COLORS.get(method, "#333333")
        label = METHOD_LABELS.get(method, method).replace("\n", " ")
        any_plotted = True
        for ax, (key, ylabel, scale) in zip(axes.ravel(), metrics_to_plot):
            mat = np.asarray(
                [[_finite(t[i].get(key)) * scale for i in range(min_len)] for t in seed_tables],
                dtype=np.float64,
            )
            mean = np.nanmean(mat, axis=0)
            ax.plot(episodes, mean, color=color, linewidth=2.2, label=label)
            if mat.shape[0] > 1:
                std = np.nanstd(mat, axis=0, ddof=1)
                ax.fill_between(episodes, mean - std, mean + std, color=color, alpha=0.16)
            ax.set_xlabel("Episode", fontsize=11)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.spines[["top", "right"]].set_visible(False)
    if not any_plotted:
        plt.close(fig)
        return
    axes[0, 0].legend(fontsize=10.5)
    fig.suptitle(f"Training Curves — {scenario}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / f"{scenario}_convergence.png", bbox_inches="tight")
    fig.savefig(output_dir / f"{scenario}_convergence.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_matched_trajectory_comparison(
    result_root: Path,
    scenario: str,
    methods: Sequence[str],
    output_dir: Path,
    split: str = "final_test",
) -> None:
    configure_style()
    traces: Dict[str, Path] = {}
    for method in methods:
        method_dir = result_root / scenario / method
        if not method_dir.exists():
            continue
        seed_dirs = sorted(p for p in method_dir.glob("seed_*") if p.is_dir())
        if not seed_dirs:
            continue
        seed_dir = seed_dirs[0]
        if split == "final_test":
            npz_files = sorted((seed_dir / "trajectories" / "final_test").glob("*.npz"))
        else:
            sel_path = seed_dir / "selected_checkpoint.json"
            if sel_path.exists():
                ep = int(json.loads(sel_path.read_text(encoding="utf-8"))["training_episode"])
                npz_files = sorted((seed_dir / "trajectories" / f"episode_{ep:04d}").glob("*.npz"))
            else:
                npz_files = sorted((seed_dir / "trajectories").glob("episode_*/*.npz"))
        if npz_files:
            traces[method] = npz_files[0]

    present = [m for m in methods if m in traces]
    if not present:
        return

    fig, axes = plt.subplots(1, len(present), figsize=(6.2 * len(present), 6.2), sharex=True, sharey=True)
    if len(present) == 1:
        axes = [axes]

    for idx, (ax, method) in enumerate(zip(axes, present)):
        with np.load(traces[method], allow_pickle=False) as d:
            positions = np.asarray(d["uav_positions"], dtype=np.float64)
            devices = np.asarray(d["device_positions"], dtype=np.float64)
            stations = np.asarray(d["bs_positions"], dtype=np.float64)
            bs_types = np.asarray(d["bs_types"]).astype(str)
            width = float(np.asarray(d["area_width_m"]).reshape(()))
            height = float(np.asarray(d["area_height_m"]).reshape(()))
            bs_cov_r = (
                float(np.asarray(d["bs_coverage_radius_m"]).reshape(()))
                if "bs_coverage_radius_m" in d
                else 0.0
            )
            comp = float(np.asarray(d["completion_ratio"]).reshape(())) * 100.0
            aoi = float(np.asarray(d["mean_aoi_s"]).reshape(()))
            viol = float(np.asarray(d["constraint_violation_rate"]).reshape(())) * 100.0 if "constraint_violation_rate" in d else 0.0

        for uav in range(positions.shape[1]):
            c = UAV_COLORS[uav % len(UAV_COLORS)]
            xy = positions[:, uav, :2]
            ax.plot(xy[:, 0], xy[:, 1], color=c, linewidth=2.0, alpha=0.9)
            ax.scatter(xy[0, 0], xy[0, 1], marker="o", s=95, color=c, edgecolor="black", zorder=7)
            ax.scatter(xy[-1, 0], xy[-1, 1], marker="X", s=110, color=c, edgecolor="black", zorder=7)
        ax.scatter(devices[:, 0], devices[:, 1], marker="^", s=70, color="#F0C419", edgecolor="black", zorder=5)
        for xy, btype in zip(stations, bs_types):
            if bs_cov_r > 0.0:
                ax.add_patch(
                    Circle(
                        (xy[0], xy[1]),
                        bs_cov_r,
                        facecolor="#E15759",
                        alpha=0.07,
                        edgecolor="#E15759",
                        linestyle="--",
                        linewidth=1.2,
                        zorder=2,
                    )
                )
            ax.scatter(
                xy[0], xy[1],
                marker="s" if (btype == "MBS" or len(stations) == 1) else "D",
                s=115,
                color="#E15759" if (btype == "MBS" or len(stations) == 1) else "#7F8C8D",
                edgecolor="black",
                zorder=6,
            )
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlabel("X (m)", fontsize=12)
        if idx == 0:
            ax.set_ylabel("Y (m)", fontsize=12)
        label = METHOD_LABELS.get(method, method).replace("\n", " ")
        ax.set_title(
            f"({chr(97 + idx)}) {label}\nComp: {comp:.1f}% | AoI: {aoi:.1f}s | Viol: {viol:.1f}%",
            fontsize=12,
            fontweight="bold",
        )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#555", markeredgecolor="k", markersize=8, label="UAV Start"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#555", markeredgecolor="k", markersize=9, label="UAV End"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#F0C419", markeredgecolor="k", markersize=8, label="IoT Device"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#E15759", markeredgecolor="k", markersize=8, label="BS"),
        Line2D([0], [0], color="#E15759", linestyle="--", linewidth=1.4, label="BS Coverage"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=11, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output_dir / f"{scenario}_trajectory_comparison_{split}.png", bbox_inches="tight")
    fig.savefig(output_dir / f"{scenario}_trajectory_comparison_{split}.pdf", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paper & UAV trajectory plots.")
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenario", default="nominal")
    parser.add_argument(
        "--methods",
        default="random,nearest_greedy,ppo,d2sac,masked_diffusion",
    )
    parser.add_argument("--split", choices=("final_test", "validation"), default="final_test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = collect_method_summaries(args.result_root, args.scenario, methods, args.split)
    plot_method_comparison_bars(summaries, methods, args.output_dir, prefix=f"{args.scenario}_{args.split}")
    plot_multi_method_convergence(args.result_root, args.scenario, methods, args.output_dir)
    plot_matched_trajectory_comparison(args.result_root, args.scenario, methods, args.output_dir, args.split)
    print(f"Plots written to {args.output_dir}")


if __name__ == "__main__":
    main()
