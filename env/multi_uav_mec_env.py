from __future__ import annotations

import copy
import itertools
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TaskPacket:

    packet_id: int
    device_id: int
    generation_slot: int
    deadline_slot: int
    bits: float
    cycles_per_bit: float
    remaining_collection_bits: float
    remaining_uav_bits: float
    remaining_cycles: float
    collector_uav: int = -1
    bs_remaining_cycles: Dict[int, float] = field(default_factory=dict)
    completed: bool = False

    def clone(self) -> "TaskPacket":
        return TaskPacket(
            packet_id=self.packet_id,
            device_id=self.device_id,
            generation_slot=self.generation_slot,
            deadline_slot=self.deadline_slot,
            bits=self.bits,
            cycles_per_bit=self.cycles_per_bit,
            remaining_collection_bits=self.remaining_collection_bits,
            remaining_uav_bits=self.remaining_uav_bits,
            remaining_cycles=self.remaining_cycles,
            collector_uav=self.collector_uav,
            bs_remaining_cycles=dict(self.bs_remaining_cycles),
            completed=self.completed,
        )


@dataclass
class MultiUAVMECConfig:

    num_uavs: int = 3
    num_devices: int = 12
    num_base_stations: int = 1
    base_station_types: Tuple[str, ...] = ("SBS",)
    horizon_slots: int = 600
    slot_duration_s: float = 1.0

    area_width_m: float = 1000.0
    area_height_m: float = 1000.0
    fixed_altitude_m: float = 120.0
    move_speeds_mps: Tuple[float, ...] = (0.0, 4.0, 8.0, 12.0, 18.0, 24.0, 30.0)
    max_speed_mps: float = 30.0
    min_uav_separation_m: float = 40.0
    min_device_separation_m: float = 50.0
    min_device_bs_separation_m: float = 250.0
    path_rate_samples: int = 5

    packet_arrival_probability: float = 0.10
    force_initial_arrivals: bool = False
    packet_size_bits_range: Tuple[float, float] = (7.5e5, 1.5e6)
    cycles_per_bit_range: Tuple[float, float] = (500.0, 1500.0)
    task_deadline_slots: int = 30
    active_arrival_slots: Optional[int] = 570
    aoi_warmup_slots: int = 0
    terminal_arrival_cutoff_slots: int = 30
    uav_buffer_capacity_bits: float = 1.2e7
    bs_queue_capacity_bits: Tuple[float, ...] = (1.0e7,)
    uav_buffer_packet_capacity: int = 16
    bs_queue_packet_capacity: int = 21

    uav_cpu_hz: float = 5.0e8
    bs_cpu_hz: Tuple[float, ...] = (8.0e9,)
    cpu_energy_coefficient: float = 1.0e-27
    uav_energy_budget_j: float = 1.3043478260869565e5

    carrier_frequency_hz: float = 2.0e9
    noise_density_dbm_hz: float = -174.0
    uplink_bandwidth_hz: float = 1.0e6
    bs_carrier_frequency_hz: Tuple[float, ...] = (3.5e9,)
    uav_bs_bandwidth_hz: Tuple[float, ...] = (5.0e6,)
    bs_receiver_noise_figure_db: Tuple[float, ...] = (7.0,)
    bs_height_m: Tuple[float, ...] = (15.0,)
    uplink_rate_normalizer_bps: float = 20.0e6
    uav_bs_rate_normalizer_bps: float = 200.0e6
    device_transmit_power_w: float = 0.10
    uav_transmit_power_w: float = 1.0
    los_a: float = 9.61
    los_b: float = 0.16
    los_loss_db: float = 1.0
    nlos_loss_db: float = 20.0
    min_service_rate_bps: float = 1.0
    min_bs_available_compute_fraction: float = 0.0
    uav_receiver_noise_figure_db: float = 5.0
    uplink_rician_k_factor: float = 10.0
    uav_bs_rician_k_factor: float = 10.0
    rician_fading_power_clip: float = 10.0

    bs_load_min: float = 0.05
    bs_load_max: float = 0.95
    bs_load_mean: Tuple[float, ...] = (0.80,)
    bs_load_correlation: float = 0.85
    bs_load_noise_std: float = 0.05

    reward_mode: str = "direct"
    reward_aoi_weight: float = 0.2
    reward_completion_weight: float = 10.0
    reward_energy_weight: float = 0.0
    reward_drop_weight: float = 5.0
    reward_energy_excess_penalty: float = 0.0
    objective_aligned_reward: bool = False
    invalid_joint_action_penalty: float = 10.0
    infeasible_action_handling: str = "minimal_per_uav_projection"

    randomize_layout: bool = True
    bs_layout_mode: str = "type_anchored"
    seed: Optional[int] = None


class MultiUAVMECEnv:

    NORTH, SOUTH, EAST, WEST, HORIZONTAL_IDLE = range(5)
    WAIT, COLLECT, LOCAL, OFFLOAD = range(4)
    BS_TYPE_NAMES = ("MBS", "SBS")

    HORIZONTAL = 0
    SPEED = 1
    MODE = 2
    DEVICE = 3
    BASE_STATION = 4
    TOKENS_PER_UAV = 5

    POLICY_MOVEMENT = 0
    POLICY_SERVICE = 1
    POLICY_TOKENS_PER_UAV = 2

    def __init__(self, config: Optional[MultiUAVMECConfig] = None):
        self.config = config or MultiUAVMECConfig()
        self._validate_config()
        self.rng = np.random.default_rng(self.config.seed)

        self.num_uavs = self.config.num_uavs
        self.num_devices = self.config.num_devices
        self.num_base_stations = self.config.num_base_stations
        self.bs_types = tuple(
            str(value).upper() for value in self.config.base_station_types
        )
        type_counts = {name: 0 for name in self.BS_TYPE_NAMES}
        labels = []
        for bs_type in self.bs_types:
            type_counts[bs_type] += 1
            labels.append(f"{bs_type}_{type_counts[bs_type]}")
        self.bs_labels = tuple(labels)
        self.bs_type_one_hot = np.asarray(
            [
                [float(bs_type == name) for name in self.BS_TYPE_NAMES]
                for bs_type in self.bs_types
            ],
            dtype=np.float64,
        )
        self.none_device = self.num_devices
        self.none_base_station = self.num_base_stations
        self.factor_cardinalities = (
            5,
            len(self.config.move_speeds_mps),
            4,
            self.num_devices + 1,
            self.num_base_stations + 1,
        )
        self.action_shape = (self.num_uavs, self.TOKENS_PER_UAV)
        positive_speed_count = len(self.config.move_speeds_mps) - 1
        self.policy_factor_cardinalities = (
            1 + 4 * positive_speed_count,
            2 + self.num_devices + self.num_base_stations,
        )
        self.policy_action_shape = (
            self.num_uavs,
            self.POLICY_TOKENS_PER_UAV,
        )
        self.policy_denoising_order = tuple(
            (uav, factor)
            for uav in range(self.num_uavs)
            for factor in range(self.POLICY_TOKENS_PER_UAV)
        )
        self.policy_service_mode_lookup = np.asarray(
            [
                self._decode_service_token(token)[0]
                for token in range(self.policy_factor_cardinalities[self.POLICY_SERVICE])
            ],
            dtype=np.int32,
        )
        service_mode_counts = np.bincount(
            self.policy_service_mode_lookup,
            minlength=4,
        )
        self.policy_logit_biases = (
            np.zeros(
                self.policy_factor_cardinalities[self.POLICY_MOVEMENT],
                dtype=np.float32,
            ),
            -np.log(
                service_mode_counts[self.policy_service_mode_lookup].astype(
                    np.float32
                )
            ),
        )
        self.denoising_order = tuple(
            (uav, factor)
            for uav in range(self.num_uavs)
            for factor in range(self.TOKENS_PER_UAV)
        )

        self.bs_cpu_hz = self._profile(
            self.config.bs_cpu_hz,
            self.num_base_stations,
            "bs_cpu_hz",
        )
        self.bs_queue_capacity_bits = self._profile(
            self.config.bs_queue_capacity_bits,
            self.num_base_stations,
            "bs_queue_capacity_bits",
        )
        self.bs_carrier_frequency_hz = self._profile(
            self.config.bs_carrier_frequency_hz,
            self.num_base_stations,
            "bs_carrier_frequency_hz",
        )
        self.uav_bs_bandwidth_hz = self._profile(
            self.config.uav_bs_bandwidth_hz,
            self.num_base_stations,
            "uav_bs_bandwidth_hz",
        )
        self.bs_receiver_noise_figure_db = self._profile(
            self.config.bs_receiver_noise_figure_db,
            self.num_base_stations,
            "bs_receiver_noise_figure_db",
            allow_zero=True,
        )
        self.bs_height_m = self._profile(
            self.config.bs_height_m,
            self.num_base_stations,
            "bs_height_m",
        )
        self.bs_load_mean = np.clip(
            self._profile(
                self.config.bs_load_mean,
                self.num_base_stations,
                "bs_load_mean",
            ),
            self.config.bs_load_min,
            self.config.bs_load_max,
        )
        self._validate_bs_type_profiles()
        self.max_packet_bits = float(self.config.packet_size_bits_range[1])
        self.max_packet_cycles = (
            self.max_packet_bits * self.config.cycles_per_bit_range[1]
        )
        self.max_bs_cpu_hz = float(np.max(self.bs_cpu_hz))
        self.max_bs_queue_capacity_bits = float(
            np.max(self.bs_queue_capacity_bits)
        )
        self.active_arrival_slots = int(
            self.config.active_arrival_slots
            if self.config.active_arrival_slots is not None
            else max(
                self.config.horizon_slots
                - self.config.terminal_arrival_cutoff_slots,
                1,
            )
        )
        self.max_uav_queue_packets = int(self.config.uav_buffer_packet_capacity)
        self.max_bs_queue_packets = int(self.config.bs_queue_packet_capacity)
        self.hover_power_w = self._horizontal_propulsion_power(0.0)
        self.energy_normalizer_j = max(self.config.uav_energy_budget_j, 1.0)

        self.observation_layout: Dict[str, Tuple[slice, Tuple[int, ...]]] = {}
        self._physical_context_cache = OrderedDict()
        self._physical_context_cache_capacity = 1024
        self._policy_mask_cache = OrderedDict()
        self._policy_mask_cache_capacity = 32768
        self._build_observation_layout()
        self.reset()

    def _validate_config(self) -> None:
        cfg = self.config
        integer_positive = (
            cfg.num_uavs,
            cfg.num_devices,
            cfg.num_base_stations,
            cfg.horizon_slots,
            cfg.task_deadline_slots,
        )
        if any(int(value) <= 0 for value in integer_positive):
            raise ValueError(
                "UAV, device, BS, horizon, and deadline counts must be positive."
            )
        bs_types = tuple(str(value).upper() for value in cfg.base_station_types)
        if len(bs_types) != cfg.num_base_stations:
            raise ValueError(
                "base_station_types must contain one MBS/SBS label per BS."
            )
        unsupported_bs_types = set(bs_types) - set(self.BS_TYPE_NAMES)
        if unsupported_bs_types:
            raise ValueError(
                "Unsupported BS types: " + ", ".join(sorted(unsupported_bs_types))
            )
        if not 0.0 <= cfg.packet_arrival_probability <= 1.0:
            raise ValueError("packet_arrival_probability must be in [0, 1].")
        if not isinstance(cfg.force_initial_arrivals, bool):
            raise ValueError("force_initial_arrivals must be boolean.")
        if (
            not isinstance(cfg.terminal_arrival_cutoff_slots, int)
            or cfg.terminal_arrival_cutoff_slots < 0
        ):
            raise ValueError("terminal_arrival_cutoff_slots must be nonnegative.")
        if cfg.active_arrival_slots is not None and (
            not isinstance(cfg.active_arrival_slots, int)
            or not 1 <= cfg.active_arrival_slots <= cfg.horizon_slots
        ):
            raise ValueError(
                "active_arrival_slots must be an integer in [1, horizon_slots]."
            )
        if (
            not isinstance(cfg.aoi_warmup_slots, int)
            or cfg.aoi_warmup_slots < 0
            or cfg.aoi_warmup_slots >= cfg.horizon_slots
        ):
            raise ValueError(
                "aoi_warmup_slots must be a nonnegative integer below horizon_slots."
            )
        active_arrival_slots = (
            cfg.active_arrival_slots
            if cfg.active_arrival_slots is not None
            else max(cfg.horizon_slots - cfg.terminal_arrival_cutoff_slots, 1)
        )
        if cfg.aoi_warmup_slots >= active_arrival_slots:
            raise ValueError("aoi_warmup_slots must be below active_arrival_slots.")
        if cfg.area_width_m <= 0.0 or cfg.area_height_m <= 0.0:
            raise ValueError("The horizontal service area must be positive.")
        if cfg.slot_duration_s <= 0.0 or cfg.max_speed_mps <= 0.0:
            raise ValueError("slot duration and maximum speed must be positive.")
        if cfg.fixed_altitude_m <= 0.0:
            raise ValueError("fixed_altitude_m must be positive.")
        if (
            cfg.min_uav_separation_m < 0.0
            or cfg.min_device_separation_m < 0.0
            or cfg.min_device_bs_separation_m < 0.0
        ):
            raise ValueError("Node separation constraints cannot be negative.")
        if not isinstance(cfg.path_rate_samples, int) or cfg.path_rate_samples <= 0:
            raise ValueError("path_rate_samples must be a positive integer.")
        if not cfg.move_speeds_mps or cfg.move_speeds_mps[0] != 0.0:
            raise ValueError(
                "move_speeds_mps must start with the zero-speed value."
            )
        if any(value < 0.0 for value in cfg.move_speeds_mps):
            raise ValueError("horizontal speeds cannot be negative.")
        if any(
            right <= left
            for left, right in zip(cfg.move_speeds_mps[:-1], cfg.move_speeds_mps[1:])
        ):
            raise ValueError("horizontal speeds must be strictly increasing.")
        if cfg.move_speeds_mps[-1] > cfg.max_speed_mps + 1e-9:
            raise ValueError("horizontal speed choices cannot exceed max_speed_mps.")
        if (
            len(cfg.packet_size_bits_range) != 2
            or cfg.packet_size_bits_range[0] <= 0.0
            or cfg.packet_size_bits_range[0] > cfg.packet_size_bits_range[1]
        ):
            raise ValueError("packet_size_bits_range must be positive and ordered.")
        if (
            len(cfg.cycles_per_bit_range) != 2
            or cfg.cycles_per_bit_range[0] <= 0.0
            or cfg.cycles_per_bit_range[0] > cfg.cycles_per_bit_range[1]
        ):
            raise ValueError("cycles_per_bit_range must be positive and ordered.")
        if cfg.uav_buffer_capacity_bits < cfg.packet_size_bits_range[1]:
            raise ValueError("a UAV buffer must hold at least one maximum-size packet.")
        if (
            not isinstance(cfg.uav_buffer_packet_capacity, int)
            or cfg.uav_buffer_packet_capacity <= 0
            or not isinstance(cfg.bs_queue_packet_capacity, int)
            or cfg.bs_queue_packet_capacity <= 0
        ):
            raise ValueError("UAV and BS packet capacities must be positive integers.")
        positive_physical = (
            cfg.uav_cpu_hz,
            cfg.carrier_frequency_hz,
            cfg.uplink_bandwidth_hz,
            cfg.uplink_rate_normalizer_bps,
            cfg.uav_bs_rate_normalizer_bps,
            cfg.device_transmit_power_w,
            cfg.uav_transmit_power_w,
        )
        if any(value <= 0.0 for value in positive_physical):
            raise ValueError(
                "CPU, carrier, bandwidth, and transmit power must be positive."
            )
        for name in (
            "bs_carrier_frequency_hz",
            "uav_bs_bandwidth_hz",
            "bs_height_m",
        ):
            self._validate_profile_values(getattr(cfg, name), name)
        self._validate_profile_values(
            cfg.bs_receiver_noise_figure_db,
            "bs_receiver_noise_figure_db",
            allow_zero=True,
        )
        if cfg.cpu_energy_coefficient < 0.0:
            raise ValueError("Energy coefficients cannot be negative.")
        if cfg.uav_energy_budget_j <= 0.0:
            raise ValueError("uav_energy_budget_j must be positive.")
        if cfg.min_service_rate_bps < 0.0:
            raise ValueError("min_service_rate_bps cannot be negative.")
        if not 0.0 <= cfg.min_bs_available_compute_fraction <= 1.0:
            raise ValueError("min_bs_available_compute_fraction must be in [0, 1].")
        if cfg.uav_receiver_noise_figure_db < 0.0:
            raise ValueError("uav_receiver_noise_figure_db cannot be negative.")
        if (
            cfg.uplink_rician_k_factor < 0.0
            or cfg.uav_bs_rician_k_factor < 0.0
            or cfg.rician_fading_power_clip <= 0.0
        ):
            raise ValueError(
                "Rician K factors must be nonnegative and the power clip positive."
            )
        if not 0.0 <= cfg.bs_load_min < cfg.bs_load_max <= 1.0:
            raise ValueError("BS load bounds must satisfy 0 <= min < max <= 1.")
        if not 0.0 <= cfg.bs_load_correlation <= 1.0:
            raise ValueError("bs_load_correlation must be in [0, 1].")
        if cfg.bs_load_noise_std < 0.0:
            raise ValueError("bs_load_noise_std cannot be negative.")
        if any(not 0.0 <= value <= 1.0 for value in cfg.bs_load_mean):
            raise ValueError("bs_load_mean values must be in [0, 1].")
        reward_values = (
            cfg.reward_aoi_weight,
            cfg.reward_completion_weight,
            cfg.reward_energy_weight,
            cfg.reward_drop_weight,
            cfg.reward_energy_excess_penalty,
            cfg.invalid_joint_action_penalty,
        )
        if any(value < 0.0 for value in reward_values):
            raise ValueError("Reward weights and penalties cannot be negative.")
        if cfg.reward_mode not in ("direct", "legacy"):
            raise ValueError("reward_mode must be 'direct' or 'legacy'.")
        if not isinstance(cfg.objective_aligned_reward, bool):
            raise ValueError("objective_aligned_reward must be boolean.")
        if cfg.infeasible_action_handling != "minimal_per_uav_projection":
            raise ValueError(
                "infeasible_action_handling must be "
                "'minimal_per_uav_projection'."
            )
        if cfg.reward_mode == "legacy" and cfg.objective_aligned_reward:
            objective_weight_sum = (
                cfg.reward_aoi_weight
                + cfg.reward_completion_weight
            )
            if not np.isclose(objective_weight_sum, 1.0, atol=1e-9):
                raise ValueError(
                    "AoI and completion objective weights must sum to one."
                )
            if not np.isclose(cfg.reward_energy_weight, 0.0, atol=1e-12):
                raise ValueError(
                    "Energy is a CMDP constraint; reward_energy_weight must be zero."
                )
            if not np.isclose(cfg.reward_drop_weight, 0.0, atol=1e-12):
                raise ValueError(
                    "Drop penalties are excluded from the paper objective; "
                    "set reward_drop_weight to zero."
                )
        if cfg.bs_layout_mode not in ("type_anchored", "type_neutral"):
            raise ValueError(
                "bs_layout_mode must be 'type_anchored' or 'type_neutral'."
            )

    @staticmethod
    def _validate_profile_values(
        values: Sequence[float],
        name: str,
        allow_zero: bool = False,
    ) -> np.ndarray:
        profile = np.asarray(tuple(values), dtype=np.float64)
        invalid = profile < 0.0 if allow_zero else profile <= 0.0
        requirement = "nonnegative" if allow_zero else "positive"
        if (
            profile.ndim != 1
            or profile.size == 0
            or np.any(~np.isfinite(profile))
            or np.any(invalid)
        ):
            raise ValueError(f"{name} must contain finite {requirement} values.")
        return profile

    @classmethod
    def _profile(
        cls,
        values: Sequence[float],
        count: int,
        name: str,
        allow_zero: bool = False,
    ) -> np.ndarray:
        profile = cls._validate_profile_values(values, name, allow_zero)
        if profile.size == count:
            return profile
        if profile.size == 1:
            return np.repeat(profile, count)
        raise ValueError(
            f"{name} must contain either one shared value or {count} BS values."
        )

    def _validate_bs_type_profiles(self) -> None:

        for bs_type in self.BS_TYPE_NAMES:
            indices = np.flatnonzero(np.asarray(self.bs_types) == bs_type)
            if indices.size < 2:
                continue
            for name, profile in (
                ("bs_cpu_hz", self.bs_cpu_hz),
                ("bs_queue_capacity_bits", self.bs_queue_capacity_bits),
                ("bs_carrier_frequency_hz", self.bs_carrier_frequency_hz),
                ("uav_bs_bandwidth_hz", self.uav_bs_bandwidth_hz),
                (
                    "bs_receiver_noise_figure_db",
                    self.bs_receiver_noise_figure_db,
                ),
                ("bs_height_m", self.bs_height_m),
                ("bs_load_mean", self.bs_load_mean),
            ):
                values = profile[indices]
                if not np.allclose(values, values[0], rtol=0.0, atol=1e-12):
                    raise ValueError(
                        f"All {bs_type} stations must share the same {name}."
                    )

    def _add_observation_field(
        self, name: str, shape: Tuple[int, ...], cursor: int
    ) -> int:
        size = int(np.prod(shape))
        self.observation_layout[name] = (slice(cursor, cursor + size), shape)
        return cursor + size

    def _build_observation_layout(self) -> None:
        u, d, b = self.num_uavs, self.num_devices, self.num_base_stations
        cursor = 0
        fields = (
            ("remaining_fraction", (1,)),
            ("generated_fraction", (1,)),
            ("completion_ratio", (1,)),
            ("drop_ratio", (1,)),
            ("uav_positions", (u, 3)),
            ("uav_cumulative_energy", (u,)),
            ("uav_buffer_total", (u,)),
            ("uav_buffer_bits", (u, d)),
            ("uav_head_bits", (u, d)),
            ("uav_head_cycles", (u, d)),
            ("uav_head_slack", (u, d)),
            ("uav_packet_table", (u, self.max_uav_queue_packets, 5)),
            ("device_positions", (d, 2)),
            ("device_pending_total_bits", (d,)),
            ("device_pending_remaining_bits", (d,)),
            ("device_collection_progress", (d,)),
            ("device_collection_owner", (d, u + 1)),
            ("device_pending_slack", (d,)),
            ("device_aoi", (d,)),
            ("device_cycles_per_bit", (d,)),
            ("bs_positions", (b, 2)),
            ("bs_type_one_hot", (b, len(self.BS_TYPE_NAMES))),
            ("bs_queue_ratio", (b,)),
            ("bs_load", (b,)),
            ("bs_compute_available", (b,)),
            ("bs_cpu_capacity", (b,)),
            ("bs_queue_capacity", (b,)),
            ("bs_packet_table", (b, self.max_bs_queue_packets, 5)),
            ("uplink_fading_power", (u, d)),
            ("uav_bs_fading_power", (u, b)),
            ("uplink_rate", (u, d)),
            ("uav_bs_rate", (u, b)),
        )
        for name, shape in fields:
            cursor = self._add_observation_field(name, shape, cursor)
        self.observation_dim = cursor

    def reset(
        self,
        seed: Optional[int] = None,
        initial_uav_positions_xy: Optional[np.ndarray] = None,
    ) -> np.ndarray:

        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._physical_context_cache.clear()
        self._policy_mask_cache.clear()
        self.current_slot = 0
        self.packet_counter = 0
        self.generated_tasks = 0
        self.collected_tasks = 0
        self.completed_on_time = 0
        self.completed_late = 0
        self.dropped_deadline = 0
        self.dropped_deadline_pending = 0
        self.dropped_deadline_admitted = 0
        self.dropped_superseded = 0
        self.constraint_violations = 0
        self.projected_uav_actions = 0

        self.bs_positions = self._place_base_stations()
        self.device_positions = self._place_points(
            self.num_devices,
            self.config.min_device_separation_m,
            margin=50.0,
            exclusion_centers=self.bs_positions,
            exclusion_radius=self.config.min_device_bs_separation_m,
        )
        self.uav_positions = self._place_uavs()
        if initial_uav_positions_xy is not None:
            xy = np.asarray(initial_uav_positions_xy, dtype=np.float64)
            if xy.shape != (self.num_uavs, 2):
                raise ValueError(
                    "initial_uav_positions_xy must have shape (num_uavs, 2)."
                )
            if not np.all(np.isfinite(xy)):
                raise ValueError("Initial UAV positions must be finite.")
            if (
                np.any(xy[:, 0] < 0.0)
                or np.any(xy[:, 0] > self.config.area_width_m)
                or np.any(xy[:, 1] < 0.0)
                or np.any(xy[:, 1] > self.config.area_height_m)
            ):
                raise ValueError("Initial UAV positions must lie inside the area.")
            for first in range(self.num_uavs):
                for second in range(first + 1, self.num_uavs):
                    if (
                        np.linalg.norm(xy[first] - xy[second])
                        < self.config.min_uav_separation_m
                    ):
                        raise ValueError(
                            "Initial UAV positions violate the minimum separation."
                        )
            self.uav_positions = np.column_stack(
                [xy, np.full(self.num_uavs, self.config.fixed_altitude_m)]
            )
        self.device_cycles_per_bit = self.rng.uniform(
            *self.config.cycles_per_bit_range,
            size=self.num_devices,
        )

        self.device_pending: List[Optional[TaskPacket]] = [
            None for _ in range(self.num_devices)
        ]
        self.uav_buffers: List[List[TaskPacket]] = [[] for _ in range(self.num_uavs)]
        self.bs_queues: List[List[TaskPacket]] = [
            [] for _ in range(self.num_base_stations)
        ]
        self.device_aoi = np.ones(self.num_devices, dtype=np.float64)
        self.latest_processed_generation_slot = np.full(
            self.num_devices, -1, dtype=np.int64
        )
        self.completed_task_latencies_s: List[float] = []
        self.cumulative_uav_energy_j = np.zeros(self.num_uavs, dtype=np.float64)
        self.bs_load = np.clip(
            self.bs_load_mean
            + self.rng.normal(
                0.0,
                self.config.bs_load_noise_std,
                size=self.num_base_stations,
            ),
            self.config.bs_load_min,
            self.config.bs_load_max,
        )
        self.uplink_fading_power = self._sample_rician_fading_power(
            self.config.uplink_rician_k_factor,
            (self.num_uavs, self.num_devices),
        )
        self.uav_bs_fading_power = self._sample_rician_fading_power(
            self.config.uav_bs_rician_k_factor,
            (self.num_uavs, self.num_base_stations),
        )
        self._generate_arrivals(
            slot=0,
            force_all=self.config.force_initial_arrivals,
        )
        self._assert_task_conservation()
        observation = self._observation()
        if not self.is_feasible(observation, self.safe_joint_action()):
            raise RuntimeError("Reset produced no feasible hover/WAIT joint action.")
        return observation

    def _place_points(
        self,
        count: int,
        min_distance: float,
        margin: float,
        exclusion_centers: Optional[np.ndarray] = None,
        exclusion_radius: float = 0.0,
    ) -> np.ndarray:
        cfg = self.config
        has_exclusion = (
            exclusion_centers is not None
            and len(exclusion_centers) > 0
            and exclusion_radius > 0.0
        )

        def _outside_exclusion(pt: np.ndarray) -> bool:
            if not has_exclusion:
                return True
            dists = np.linalg.norm(exclusion_centers - pt[None, :], axis=1)
            return bool(np.all(dists >= exclusion_radius))

        if not cfg.randomize_layout:
            if has_exclusion:
                center = np.array(
                    [cfg.area_width_m / 2.0, cfg.area_height_m / 2.0],
                    dtype=np.float64,
                )
                max_r = min(cfg.area_width_m, cfg.area_height_m) / 2.0 - margin
                ring_r = min(max(exclusion_radius + 100.0, 0.78 * max_r), max_r)
                angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
                ring_pts = np.stack(
                    [
                        center[0] + ring_r * np.cos(angles),
                        center[1] + ring_r * np.sin(angles),
                    ],
                    axis=1,
                )
                ring_pts[:, 0] = np.clip(ring_pts[:, 0], margin, cfg.area_width_m - margin)
                ring_pts[:, 1] = np.clip(ring_pts[:, 1], margin, cfg.area_height_m - margin)
                if all(_outside_exclusion(p) for p in ring_pts):
                    return ring_pts
            available_width = cfg.area_width_m - 2.0 * margin
            available_height = cfg.area_height_m - 2.0 * margin
            candidates = []
            target_aspect = cfg.area_width_m / max(cfg.area_height_m, 1e-9)
            for columns in range(1, count + 1):
                rows = math.ceil(count / columns)
                x_spacing = (
                    math.inf if columns == 1 else available_width / (columns - 1)
                )
                y_spacing = math.inf if rows == 1 else available_height / (rows - 1)
                if x_spacing + 1e-9 < min_distance:
                    continue
                if y_spacing + 1e-9 < min_distance:
                    continue
                aspect = columns / max(rows, 1)
                candidates.append((abs(aspect - target_aspect), columns, rows))
            if not candidates:
                raise RuntimeError(
                    "The fixed layout cannot satisfy the requested node separation."
                )
            _, columns, rows = min(candidates)
            xs = (
                np.array([cfg.area_width_m / 2.0])
                if columns == 1
                else np.linspace(margin, cfg.area_width_m - margin, columns)
            )
            ys = (
                np.array([cfg.area_height_m / 2.0])
                if rows == 1
                else np.linspace(margin, cfg.area_height_m - margin, rows)
            )
            return np.asarray(
                [(x, y) for y in ys for x in xs][:count], dtype=np.float64
            )
        points: List[np.ndarray] = []
        for _ in range(count):
            for _ in range(5000):
                candidate = np.array(
                    [
                        self.rng.uniform(margin, cfg.area_width_m - margin),
                        self.rng.uniform(margin, cfg.area_height_m - margin),
                    ],
                    dtype=np.float64,
                )
                if _outside_exclusion(candidate) and all(
                    np.linalg.norm(candidate - point) >= min_distance
                    for point in points
                ):
                    points.append(candidate)
                    break
            else:
                raise RuntimeError(
                    "Could not place nodes with the requested separation and BS exclusion."
                )
        return np.asarray(points, dtype=np.float64)

    def _place_base_stations(self) -> np.ndarray:
        cfg = self.config
        count = self.num_base_stations
        if count == 1:
            positions = np.array(
                [[cfg.area_width_m / 2.0, cfg.area_height_m / 2.0]],
                dtype=np.float64,
            )
            if cfg.randomize_layout:
                positions += self.rng.uniform(-40.0, 40.0, size=(1, 2))
                positions[:, 0] = np.clip(positions[:, 0], 50.0, cfg.area_width_m - 50.0)
                positions[:, 1] = np.clip(positions[:, 1], 50.0, cfg.area_height_m - 50.0)
            return positions
        mbs_indices = np.flatnonzero(np.asarray(self.bs_types) == "MBS")
        sbs_indices = np.flatnonzero(np.asarray(self.bs_types) == "SBS")
        if count == 3 and mbs_indices.size == 1 and sbs_indices.size == 2:
            center = np.array(
                [cfg.area_width_m / 2.0, cfg.area_height_m / 2.0],
                dtype=np.float64,
            )
            radius = 0.30 * min(cfg.area_width_m, cfg.area_height_m)
            angle = self.rng.uniform(0.0, math.pi) if cfg.randomize_layout else 0.0
            offset = radius * np.array([math.cos(angle), math.sin(angle)])
            anchors = np.stack((center, center - offset, center + offset))
            if cfg.randomize_layout:
                anchors[0] += self.rng.uniform(-20.0, 20.0, 2)
                anchors[1:] += self.rng.uniform(
                    -40.0, 40.0, size=(sbs_indices.size, 2)
                )
            positions = np.empty((count, 2), dtype=np.float64)
            if cfg.bs_layout_mode == "type_anchored":
                assignment = np.concatenate((mbs_indices, sbs_indices))
            else:
                rng_state = copy.deepcopy(self.rng.bit_generator.state)
                assignment = self.rng.permutation(count)
                self.rng.bit_generator.state = rng_state
            positions[assignment] = anchors
            positions[:, 0] = np.clip(
                positions[:, 0], 50.0, cfg.area_width_m - 50.0
            )
            positions[:, 1] = np.clip(
                positions[:, 1], 50.0, cfg.area_height_m - 50.0
            )
            return positions

        columns = int(math.ceil(math.sqrt(count)))
        rows = int(math.ceil(count / columns))
        xs = np.linspace(120.0, cfg.area_width_m - 120.0, columns)
        ys = np.linspace(120.0, cfg.area_height_m - 120.0, rows)
        positions = np.asarray(
            [(x, y) for y in ys for x in xs][:count], dtype=np.float64
        )
        if cfg.randomize_layout:
            positions += self.rng.uniform(-40.0, 40.0, size=positions.shape)
            positions[:, 0] = np.clip(positions[:, 0], 50.0, cfg.area_width_m - 50.0)
            positions[:, 1] = np.clip(positions[:, 1], 50.0, cfg.area_height_m - 50.0)
        return positions

    def _place_uavs(self) -> np.ndarray:
        cfg = self.config
        margin = min(
            max(50.0, cfg.min_uav_separation_m),
            0.25 * min(cfg.area_width_m, cfg.area_height_m),
        )
        xy = self._place_points(
            self.num_uavs,
            cfg.min_uav_separation_m,
            margin=margin,
        )
        return np.column_stack(
            [xy, np.full(self.num_uavs, cfg.fixed_altitude_m)]
        ).astype(np.float64)

    def _generate_arrivals(self, slot: int, force_all: bool = False) -> None:
        for device in range(self.num_devices):
            if (
                not force_all
                and self.rng.random() >= self.config.packet_arrival_probability
            ):
                continue
            previous = self.device_pending[device]
            if previous is not None:
                self._remove_packet_references(previous)
                self.dropped_superseded += 1
            bits = float(self.rng.uniform(*self.config.packet_size_bits_range))
            cycles_per_bit = float(self.device_cycles_per_bit[device])
            packet = TaskPacket(
                packet_id=self.packet_counter,
                device_id=device,
                generation_slot=slot,
                deadline_slot=slot + self.config.task_deadline_slots - 1,
                bits=bits,
                cycles_per_bit=cycles_per_bit,
                remaining_collection_bits=bits,
                remaining_uav_bits=0.0,
                remaining_cycles=0.0,
            )
            self.packet_counter += 1
            self.generated_tasks += 1
            self.device_pending[device] = packet

    def _head_packet(self, uav: int, device: int) -> Optional[TaskPacket]:
        packets = [
            packet
            for packet in self.uav_buffers[uav]
            if packet.device_id == device
            and packet.remaining_collection_bits <= 1e-6
            and packet.remaining_uav_bits > 1e-6
            and not packet.completed
        ]
        if not packets:
            return None
        return min(
            packets,
            key=lambda packet: (
                packet.deadline_slot,
                packet.generation_slot,
                packet.packet_id,
            ),
        )

    def _buffer_bits(self, uav: int) -> float:
        return float(
            sum(
                max(packet.remaining_uav_bits, 0.0)
                for packet in self.uav_buffers[uav]
            )
        )

    def _bs_queue_bits(self, bs: int) -> float:
        return float(
            sum(
                max(packet.bs_remaining_cycles.get(bs, 0.0), 0.0)
                / packet.cycles_per_bit
                for packet in self.bs_queues[bs]
            )
        )

    def _remove_packet_references(self, packet: TaskPacket) -> None:
        device = packet.device_id
        if self.device_pending[device] is packet:
            self.device_pending[device] = None
        for queue in self.uav_buffers:
            queue[:] = [item for item in queue if item is not packet]
        for queue in self.bs_queues:
            queue[:] = [item for item in queue if item is not packet]

    def _active_packets(self) -> List[TaskPacket]:
        packets: Dict[int, TaskPacket] = {}
        for packet in self.device_pending:
            if packet is not None and not packet.completed:
                packets[packet.packet_id] = packet
        for queue in self.uav_buffers:
            for packet in queue:
                if not packet.completed:
                    packets[packet.packet_id] = packet
        for queue in self.bs_queues:
            for packet in queue:
                if not packet.completed:
                    packets[packet.packet_id] = packet
        return list(packets.values())

    @staticmethod
    def _task_finished(packet: TaskPacket) -> bool:
        return bool(
            packet.remaining_collection_bits <= 1e-6
            and packet.remaining_uav_bits <= 1e-6
            and sum(packet.bs_remaining_cycles.values()) <= 1e-6
        )

    def _packet_summary(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u, d = self.num_uavs, self.num_devices
        buffer_bits = np.zeros((u, d), dtype=np.float64)
        head_bits = np.zeros((u, d), dtype=np.float64)
        head_cycles = np.zeros((u, d), dtype=np.float64)
        head_slack = np.zeros((u, d), dtype=np.float64)
        for uav in range(u):
            for packet in self.uav_buffers[uav]:
                buffer_bits[uav, packet.device_id] += packet.remaining_uav_bits
            for device in range(d):
                head = self._head_packet(uav, device)
                if head is None:
                    continue
                head_bits[uav, device] = head.remaining_uav_bits
                head_cycles[uav, device] = head.remaining_cycles
                head_slack[uav, device] = max(
                    head.deadline_slot - self.current_slot + 1,
                    0,
                )
        return buffer_bits, head_bits, head_cycles, head_slack

    def _uav_packet_table(
        self,
        maximum_packets: int,
    ) -> np.ndarray:

        table = np.zeros((self.num_uavs, maximum_packets, 5), dtype=np.float64)
        device_scale = max(self.num_devices - 1, 1)
        for queue_index, queue in enumerate(self.uav_buffers):
            ordered = sorted(
                queue,
                key=lambda packet: (
                    packet.deadline_slot,
                    packet.generation_slot,
                    packet.packet_id,
                ),
            )
            if len(ordered) > maximum_packets:
                raise AssertionError("Queue exceeds its fixed observation table.")
            for row, packet in enumerate(ordered):
                table[queue_index, row] = (
                    1.0,
                    packet.device_id / device_scale,
                    packet.remaining_uav_bits / self.max_packet_bits,
                    packet.remaining_cycles / self.max_packet_cycles,
                    max(packet.deadline_slot - self.current_slot + 1, 0)
                    / self.config.task_deadline_slots,
                )
        return table

    def _bs_packet_table(self, maximum_packets: int) -> np.ndarray:

        table = np.zeros(
            (self.num_base_stations, maximum_packets, 5), dtype=np.float64
        )
        device_scale = max(self.num_devices - 1, 1)
        for bs, queue in enumerate(self.bs_queues):
            ordered = sorted(
                queue,
                key=lambda packet: (
                    packet.deadline_slot,
                    packet.generation_slot,
                    packet.packet_id,
                ),
            )
            if len(ordered) > maximum_packets:
                raise AssertionError("Queue exceeds its fixed observation table.")
            for row, packet in enumerate(ordered):
                cycles = max(packet.bs_remaining_cycles.get(bs, 0.0), 0.0)
                table[bs, row] = (
                    1.0,
                    packet.device_id / device_scale,
                    cycles / packet.cycles_per_bit / self.max_packet_bits,
                    cycles / self.max_packet_cycles,
                    max(packet.deadline_slot - self.current_slot + 1, 0)
                    / self.config.task_deadline_slots,
                )
        return table

    def _sample_rician_fading_power(
        self, k_factor: float, shape: Tuple[int, ...]
    ) -> np.ndarray:

        k_factor = float(k_factor)
        phase = self.rng.uniform(0.0, 2.0 * math.pi, size=shape)
        scatter = (
            self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)
        ) / math.sqrt(2.0)
        coefficient = (
            math.sqrt(k_factor / (k_factor + 1.0)) * np.exp(1j * phase)
            + math.sqrt(1.0 / (k_factor + 1.0)) * scatter
        )
        return np.clip(
            np.abs(coefficient) ** 2,
            0.0,
            self.config.rician_fading_power_clip,
        ).astype(np.float64)

    def _normalize_fading_power(self, values: np.ndarray) -> np.ndarray:
        return np.clip(
            np.asarray(values, dtype=np.float64)
            / self.config.rician_fading_power_clip,
            0.0,
            1.0,
        )

    @staticmethod
    def _normalize_rate(rate: np.ndarray, reference_rate_bps: float) -> np.ndarray:
        return np.clip(
            np.log1p(rate) / np.log1p(float(reference_rate_bps)),
            0.0,
            1.0,
        )

    def _observation(self) -> np.ndarray:
        cfg = self.config
        u, d, b = self.num_uavs, self.num_devices, self.num_base_stations
        buffer_bits, head_bits, head_cycles, head_slack = self._packet_summary()
        pending_total_bits = np.zeros(d, dtype=np.float64)
        pending_remaining_bits = np.zeros(d, dtype=np.float64)
        collection_progress = np.zeros(d, dtype=np.float64)
        collection_owner = np.zeros((d, u + 1), dtype=np.float64)
        collection_owner[:, -1] = 1.0
        pending_slack = np.zeros(d, dtype=np.float64)
        for device, packet in enumerate(self.device_pending):
            if packet is not None:
                pending_total_bits[device] = packet.bits
                pending_remaining_bits[device] = packet.remaining_collection_bits
                collection_progress[device] = (
                    1.0 - packet.remaining_collection_bits / packet.bits
                )
                if 0 <= packet.collector_uav < u:
                    collection_owner[device] = 0.0
                    collection_owner[device, packet.collector_uav] = 1.0
                pending_slack[device] = max(
                    packet.deadline_slot - self.current_slot + 1, 0
                )
        bs_queue_bits = np.asarray(
            [self._bs_queue_bits(bs) for bs in range(self.num_base_stations)]
        )
        uplink_rates = np.zeros((u, d), dtype=np.float64)
        uav_bs_rates = np.zeros((u, b), dtype=np.float64)
        for uav in range(u):
            for device in range(d):
                uplink_rates[uav, device] = self._uplink_rate(
                    self.uav_positions[uav],
                    self.device_positions[device],
                    self.uplink_fading_power[uav, device],
                )
            for bs in range(b):
                uav_bs_rates[uav, bs] = self._uav_bs_rate(
                    self.uav_positions[uav],
                    bs,
                    self.uav_bs_fading_power[uav, bs],
                )
        denominator = max(self.generated_tasks, 1)
        maximum_generated_tasks = max(
            self.num_devices * self.config.horizon_slots,
            1,
        )
        values = {
            "remaining_fraction": np.array(
                [max(cfg.horizon_slots - self.current_slot, 0) / cfg.horizon_slots]
            ),
            "generated_fraction": np.array(
                [self.generated_tasks / maximum_generated_tasks]
            ),
            "completion_ratio": np.array([self.completed_on_time / denominator]),
            "drop_ratio": np.array(
                [(self.dropped_deadline + self.dropped_superseded) / denominator]
            ),
            "uav_positions": np.column_stack(
                [
                    self.uav_positions[:, 0] / cfg.area_width_m,
                    self.uav_positions[:, 1] / cfg.area_height_m,
                    self.uav_positions[:, 2] / cfg.fixed_altitude_m,
                ]
            ),
            "uav_cumulative_energy": (
                self.cumulative_uav_energy_j / self.energy_normalizer_j
            ),
            "uav_buffer_total": np.sum(buffer_bits, axis=1)
            / cfg.uav_buffer_capacity_bits,
            "uav_buffer_bits": buffer_bits / cfg.uav_buffer_capacity_bits,
            "uav_head_bits": head_bits / self.max_packet_bits,
            "uav_head_cycles": head_cycles / self.max_packet_cycles,
            "uav_head_slack": head_slack / cfg.task_deadline_slots,
            "uav_packet_table": self._uav_packet_table(self.max_uav_queue_packets),
            "device_positions": np.column_stack(
                [
                    self.device_positions[:, 0] / cfg.area_width_m,
                    self.device_positions[:, 1] / cfg.area_height_m,
                ]
            ),
            "device_pending_total_bits": pending_total_bits / self.max_packet_bits,
            "device_pending_remaining_bits": (
                pending_remaining_bits / self.max_packet_bits
            ),
            "device_collection_progress": collection_progress,
            "device_collection_owner": collection_owner,
            "device_pending_slack": pending_slack / cfg.task_deadline_slots,
            "device_aoi": self.device_aoi / cfg.horizon_slots,
            "device_cycles_per_bit": (
                self.device_cycles_per_bit / cfg.cycles_per_bit_range[1]
            ),
            "bs_positions": np.column_stack(
                [
                    self.bs_positions[:, 0] / cfg.area_width_m,
                    self.bs_positions[:, 1] / cfg.area_height_m,
                ]
            ),
            "bs_type_one_hot": self.bs_type_one_hot,
            "bs_queue_ratio": bs_queue_bits / self.bs_queue_capacity_bits,
            "bs_load": self.bs_load,
            "bs_compute_available": 1.0 - self.bs_load,
            "bs_cpu_capacity": self.bs_cpu_hz / self.max_bs_cpu_hz,
            "bs_queue_capacity": (
                self.bs_queue_capacity_bits / self.max_bs_queue_capacity_bits
            ),
            "bs_packet_table": self._bs_packet_table(self.max_bs_queue_packets),
            "uplink_fading_power": self._normalize_fading_power(
                self.uplink_fading_power
            ),
            "uav_bs_fading_power": self._normalize_fading_power(
                self.uav_bs_fading_power
            ),
            "uplink_rate": self._normalize_rate(
                uplink_rates,
                cfg.uplink_rate_normalizer_bps,
            ),
            "uav_bs_rate": self._normalize_rate(
                uav_bs_rates,
                cfg.uav_bs_rate_normalizer_bps,
            ),
        }
        observation = np.empty(self.observation_dim, dtype=np.float32)
        for name, (target_slice, shape) in self.observation_layout.items():
            array = np.asarray(values[name], dtype=np.float32).reshape(shape)
            observation[target_slice] = array.reshape(-1)
        if not np.all(np.isfinite(observation)):
            raise FloatingPointError(
                "The environment produced a non-finite observation."
            )
        return observation

    def decode_observation(self, observation: np.ndarray) -> Dict[str, np.ndarray]:
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != (self.observation_dim,):
            raise ValueError(
                f"observation must have shape {(self.observation_dim,)}, got {observation.shape}."
            )
        return {
            name: observation[target_slice].reshape(shape).astype(np.float64)
            for name, (target_slice, shape) in self.observation_layout.items()
        }

    def _physical_context(self, observation: np.ndarray) -> Dict[str, np.ndarray]:
        observation = np.asarray(observation, dtype=np.float32)
        cache_key = observation.tobytes()
        cached = self._physical_context_cache.get(cache_key)
        if cached is not None:
            self._physical_context_cache.move_to_end(cache_key)
            return cached
        cfg = self.config
        fields = self.decode_observation(observation)
        fields["uav_positions"] = fields["uav_positions"] * np.array(
            [cfg.area_width_m, cfg.area_height_m, cfg.fixed_altitude_m]
        )
        fields["device_positions"] = fields["device_positions"] * np.array(
            [cfg.area_width_m, cfg.area_height_m]
        )
        fields["bs_positions"] = fields["bs_positions"] * np.array(
            [cfg.area_width_m, cfg.area_height_m]
        )
        fields["uav_buffer_total_bits"] = (
            fields["uav_buffer_total"] * cfg.uav_buffer_capacity_bits
        )
        fields["uav_head_bits_physical"] = (
            fields["uav_head_bits"] * self.max_packet_bits
        )
        fields["uav_head_cycles_physical"] = (
            fields["uav_head_cycles"] * self.max_packet_cycles
        )
        fields["uav_head_slack_slots"] = (
            fields["uav_head_slack"] * cfg.task_deadline_slots
        )
        fields["device_pending_total_bits_physical"] = (
            fields["device_pending_total_bits"] * self.max_packet_bits
        )
        fields["device_pending_remaining_bits_physical"] = (
            fields["device_pending_remaining_bits"] * self.max_packet_bits
        )
        fields["device_pending_slack_slots"] = (
            fields["device_pending_slack"] * cfg.task_deadline_slots
        )
        fields["device_cycles_per_bit_physical"] = (
            fields["device_cycles_per_bit"] * cfg.cycles_per_bit_range[1]
        )
        fields["remaining_slots"] = np.array(
            [
                int(
                    round(
                        float(fields["remaining_fraction"][0])
                        * cfg.horizon_slots
                    )
                )
            ],
            dtype=np.float64,
        )
        fields["bs_queue_bits"] = fields["bs_queue_ratio"] * self.bs_queue_capacity_bits
        fields["uav_packet_counts"] = np.sum(
            fields["uav_packet_table"][..., 0] >= 0.5, axis=1
        )
        fields["bs_packet_counts"] = np.sum(
            fields["bs_packet_table"][..., 0] >= 0.5, axis=1
        )
        fields["uplink_fading_power_physical"] = (
            fields["uplink_fading_power"] * cfg.rician_fading_power_clip
        )
        fields["uav_bs_fading_power_physical"] = (
            fields["uav_bs_fading_power"] * cfg.rician_fading_power_clip
        )
        self._physical_context_cache[cache_key] = fields
        self._physical_context_cache.move_to_end(cache_key)
        while (
            len(self._physical_context_cache)
            > self._physical_context_cache_capacity
        ):
            self._physical_context_cache.popitem(last=False)
        return fields

    def safe_joint_action(self) -> np.ndarray:
        action = np.zeros(self.action_shape, dtype=np.int32)
        action[:, self.HORIZONTAL] = self.HORIZONTAL_IDLE
        action[:, self.SPEED] = 0
        action[:, self.MODE] = self.WAIT
        action[:, self.DEVICE] = self.none_device
        action[:, self.BASE_STATION] = self.none_base_station
        return action

    def safe_policy_action(self) -> np.ndarray:

        return np.zeros(self.policy_action_shape, dtype=np.int32)

    def _decode_movement_token(self, token: int) -> Tuple[int, int]:
        token = int(token)
        cardinality = self.policy_factor_cardinalities[self.POLICY_MOVEMENT]
        if not 0 <= token < cardinality:
            raise ValueError("movement token is out of range.")
        if token == 0:
            return self.HORIZONTAL_IDLE, 0
        positive_speed_count = len(self.config.move_speeds_mps) - 1
        offset = token - 1
        horizontal = offset // positive_speed_count
        speed_index = offset % positive_speed_count + 1
        return int(horizontal), int(speed_index)

    def _encode_movement_token(self, horizontal: int, speed_index: int) -> int:
        horizontal = int(horizontal)
        speed_index = int(speed_index)
        if horizontal == self.HORIZONTAL_IDLE and speed_index == 0:
            return 0
        if not 0 <= horizontal < self.HORIZONTAL_IDLE:
            raise ValueError("moving action requires a cardinal direction.")
        if not 1 <= speed_index < len(self.config.move_speeds_mps):
            raise ValueError("moving action requires a positive speed.")
        positive_speed_count = len(self.config.move_speeds_mps) - 1
        return 1 + horizontal * positive_speed_count + speed_index - 1

    def _decode_service_token(self, token: int) -> Tuple[int, int, int]:
        token = int(token)
        cardinality = self.policy_factor_cardinalities[self.POLICY_SERVICE]
        if not 0 <= token < cardinality:
            raise ValueError("service token is out of range.")
        if token == 0:
            return self.WAIT, self.none_device, self.none_base_station
        offset = token - 1
        if offset < self.num_devices:
            return self.COLLECT, offset, self.none_base_station
        offset -= self.num_devices
        if offset == 0:
            return self.LOCAL, 0, self.none_base_station
        return self.OFFLOAD, 0, int(offset - 1)

    def _encode_service_token(self, mode: int, device: int, bs: int) -> int:
        mode = int(mode)
        device = int(device)
        bs = int(bs)
        if mode == self.WAIT:
            if device != self.none_device or bs != self.none_base_station:
                raise ValueError("WAIT cannot specify a device or BS.")
            return 0
        if mode == self.COLLECT:
            if not 0 <= device < self.num_devices:
                raise ValueError("COLLECT requires a valid device.")
            if bs != self.none_base_station:
                raise ValueError("COLLECT cannot specify a BS.")
            return 1 + device
        if mode == self.LOCAL:
            if bs != self.none_base_station:
                raise ValueError("LOCAL cannot specify a BS.")
            return 1 + self.num_devices
        if mode == self.OFFLOAD:
            if not 0 <= bs < self.num_base_stations:
                raise ValueError("OFFLOAD requires a valid BS.")
            return 2 + self.num_devices + bs
        raise ValueError("unknown service mode.")

    def encode_policy_action(self, joint_action: np.ndarray) -> np.ndarray:

        physical = np.asarray(joint_action, dtype=np.int32)
        if physical.shape != self.action_shape:
            raise ValueError(f"joint_action must have shape {self.action_shape}.")
        physical = self.canonicalize_joint_action(physical)
        if not self.is_structurally_feasible(physical):
            raise ValueError("joint_action violates the physical action grammar.")
        encoded = np.zeros(self.policy_action_shape, dtype=np.int32)
        for uav in range(self.num_uavs):
            encoded[uav, self.POLICY_MOVEMENT] = self._encode_movement_token(
                physical[uav, self.HORIZONTAL], physical[uav, self.SPEED]
            )
            encoded[uav, self.POLICY_SERVICE] = self._encode_service_token(
                physical[uav, self.MODE],
                physical[uav, self.DEVICE],
                physical[uav, self.BASE_STATION],
            )
        return encoded

    def decode_policy_action(self, policy_action: np.ndarray) -> np.ndarray:

        encoded = np.asarray(policy_action, dtype=np.int32)
        if encoded.shape != self.policy_action_shape:
            raise ValueError(
                f"policy_action must have shape {self.policy_action_shape}."
            )
        physical = self.safe_joint_action()
        for uav in range(self.num_uavs):
            horizontal, speed_index = self._decode_movement_token(
                encoded[uav, self.POLICY_MOVEMENT]
            )
            mode, device, bs = self._decode_service_token(
                encoded[uav, self.POLICY_SERVICE]
            )
            physical[uav] = (horizontal, speed_index, mode, device, bs)
        return physical

    def policy_action_modes(self, policy_actions: np.ndarray) -> np.ndarray:

        actions = np.asarray(policy_actions, dtype=np.int32)
        if actions.shape[-2:] != self.policy_action_shape:
            raise ValueError("policy_actions have an unexpected trailing shape.")
        service = actions[..., self.POLICY_SERVICE]
        if np.any(service < 0) or np.any(
            service >= self.policy_factor_cardinalities[self.POLICY_SERVICE]
        ):
            raise ValueError("policy service token is out of range.")
        return self.policy_service_mode_lookup[service]

    def valid_policy_token_mask(
        self,
        observation: np.ndarray,
        partial_policy_action: np.ndarray,
        uav_index: int,
        factor_index: int,
    ) -> np.ndarray:

        partial = np.asarray(partial_policy_action, dtype=np.int32)
        if partial.shape != self.policy_action_shape:
            raise ValueError(
                "partial_policy_action must have shape "
                f"{self.policy_action_shape}."
            )
        if not 0 <= uav_index < self.num_uavs:
            raise IndexError("uav_index is out of range.")
        if not 0 <= factor_index < self.POLICY_TOKENS_PER_UAV:
            raise IndexError("factor_index is out of range.")

        obs_f32 = np.asarray(observation, dtype=np.float32)
        obs_bytes = obs_f32.tobytes()
        factor_slice = partial[:, factor_index]
        cache_key = (
            obs_bytes,
            factor_slice.tobytes(),
            int(uav_index),
            int(factor_index),
        )
        cached = self._policy_mask_cache.get(cache_key)
        if cached is not None:
            self._policy_mask_cache.move_to_end(cache_key)
            return cached.copy()

        context = self._physical_context(obs_f32)
        cardinality = self.policy_factor_cardinalities[factor_index]
        mask = np.zeros(cardinality, dtype=bool)

        if factor_index == self.POLICY_MOVEMENT:
            mask = self._fast_valid_movement_mask(context, factor_slice, int(uav_index))
        else:
            mask = self._fast_valid_service_mask(context, factor_slice, int(uav_index))

        self._policy_mask_cache[cache_key] = mask.copy()
        self._policy_mask_cache.move_to_end(cache_key)
        while len(self._policy_mask_cache) > self._policy_mask_cache_capacity:
            self._policy_mask_cache.popitem(last=False)
        return mask

    def _get_context_channel_tables(
        self, context: Dict[str, Any]
    ) -> Tuple[np.ndarray, np.ndarray]:
        cached = context.get("_channel_snr_tables")
        if cached is not None:
            return cached
        cfg = self.config
        uav_pos = context["uav_positions"].astype(np.float64)
        dev_pos = context["device_positions"].astype(np.float64)
        bs_pos = context["bs_positions"].astype(np.float64)
        noise_density = 10.0 ** ((cfg.noise_density_dbm_hz - 30.0) / 10.0)

        dx_ud = uav_pos[:, None, 0] - dev_pos[None, :, 0]
        dy_ud = uav_pos[:, None, 1] - dev_pos[None, :, 1]
        dz_ud = np.abs(uav_pos[:, None, 2])
        horiz_ud = np.maximum(np.hypot(dx_ud, dy_ud), 1e-9)
        dist_ud = np.maximum(np.sqrt(dx_ud * dx_ud + dy_ud * dy_ud + dz_ud * dz_ud), 1.0)
        elev_ud = np.degrees(np.arctan2(dz_ud, horiz_ud))
        p_los_ud = 1.0 / (1.0 + cfg.los_a * np.exp(-cfg.los_b * (elev_ud - cfg.los_a)))
        pl_ud = (
            20.0 * np.log10(4.0 * math.pi * cfg.carrier_frequency_hz * dist_ud / 299_792_458.0)
            + p_los_ud * cfg.los_loss_db
            + (1.0 - p_los_ud) * cfg.nlos_loss_db
        )
        gain_ud = np.power(10.0, -pl_ud / 10.0) * np.maximum(
            context["uplink_fading_power_physical"].astype(np.float64), 0.0
        )
        nf_uav = 10.0 ** (float(cfg.uav_receiver_noise_figure_db) / 10.0)
        uplink_snr_hz = cfg.device_transmit_power_w * gain_ud / max(noise_density * nf_uav, 1e-30)

        dx_ub = uav_pos[:, None, 0] - bs_pos[None, :, 0]
        dy_ub = uav_pos[:, None, 1] - bs_pos[None, :, 1]
        dz_ub = np.abs(uav_pos[:, None, 2] - self.bs_height_m[None, :])
        horiz_ub = np.maximum(np.hypot(dx_ub, dy_ub), 1e-9)
        dist_ub = np.maximum(np.sqrt(dx_ub * dx_ub + dy_ub * dy_ub + dz_ub * dz_ub), 1.0)
        elev_ub = np.degrees(np.arctan2(dz_ub, horiz_ub))
        p_los_ub = 1.0 / (1.0 + cfg.los_a * np.exp(-cfg.los_b * (elev_ub - cfg.los_a)))
        pl_ub = (
            20.0 * np.log10(4.0 * math.pi * self.bs_carrier_frequency_hz[None, :] * dist_ub / 299_792_458.0)
            + p_los_ub * cfg.los_loss_db
            + (1.0 - p_los_ub) * cfg.nlos_loss_db
        )
        gain_ub = np.power(10.0, -pl_ub / 10.0) * np.maximum(
            context["uav_bs_fading_power_physical"].astype(np.float64), 0.0
        )
        nf_bs = np.power(10.0, self.bs_receiver_noise_figure_db / 10.0)[None, :]
        bs_snr_hz = cfg.uav_transmit_power_w * gain_ub / np.maximum(noise_density * nf_bs, 1e-30)

        tables = (uplink_snr_hz, bs_snr_hz)
        context["_channel_snr_tables"] = tables
        return tables

    def _fast_valid_service_mask(
        self,
        context: Dict[str, Any],
        service_prefix: np.ndarray,
        uav_index: int,
    ) -> np.ndarray:
        cfg = self.config
        card = self.policy_factor_cardinalities[self.POLICY_SERVICE]
        mask = np.zeros(card, dtype=bool)
        mask[0] = True

        service_time = cfg.slot_duration_s
        if service_time <= 1e-9:
            return mask

        uplink_snr_hz, bs_snr_hz = self._get_context_channel_tables(context)
        remaining_slots = int(round(float(context["remaining_slots"][0])))

        edf_devices = context.get("_edf_devices")
        if edf_devices is None:
            edf_devices = [
                self._edf_buffer_device_from_context(context, u)
                for u in range(self.num_uavs)
            ]
            context["_edf_devices"] = edf_devices
        proj_queues = [
            self._projected_bs_queue_state(context, bs)
            for bs in range(self.num_base_stations)
        ]

        other_collect: List[Tuple[int, int]] = []
        other_offload_by_bs: List[List[Tuple[int, int]]] = [
            [] for _ in range(self.num_base_stations)
        ]
        selected_devices = set()
        for other in range(self.num_uavs):
            if other == uav_index:
                continue
            tok = int(service_prefix[other])
            if tok <= 0:
                continue
            m, d, b = self._decode_service_token(tok)
            if m == self.COLLECT:
                other_collect.append((other, d))
                selected_devices.add(d)
            elif m == self.OFFLOAD:
                other_offload_by_bs[b].append((other, edf_devices[other]))

        pending_bits = context["device_pending_remaining_bits_physical"]
        pending_slack = context["device_pending_slack_slots"]
        buf_total = context["uav_buffer_total_bits"]
        pkt_counts = context["uav_packet_counts"]
        dev_owners = context.get("_device_owners")
        if dev_owners is None:
            dev_owners = np.argmax(context["device_collection_owner"], axis=1)
            context["_device_owners"] = dev_owners

        def check_offload_bs(bs: int, extra_uav_dev: Optional[Tuple[int, int]]) -> bool:
            group = list(other_offload_by_bs[bs])
            if extra_uav_dev is not None:
                group.append(extra_uav_dev)
            if not group:
                return True
            bw = self.uav_bs_bandwidth_hz[bs] / len(group)
            planned_bits = 0.0
            q_bits, q_tasks = proj_queues[bs]
            planned_tasks = set(q_tasks)
            head_bits = context["uav_head_bits_physical"]
            head_slack = context["uav_head_slack_slots"]
            for u, d in group:
                if not 0 <= d < self.num_devices:
                    return False
                rate = bw * math.log2(1.0 + max(float(bs_snr_hz[u, bs]) / bw, 0.0))
                bits = float(head_bits[u, d])
                transferred = min(bits, rate * service_time)
                if rate < cfg.min_service_rate_bps or transferred <= 1e-6:
                    return False
                planned_bits += transferred
                planned_tasks.add((d, int(round(float(head_slack[u, d])))))
            if planned_bits > (self.bs_queue_capacity_bits[bs] - q_bits) + 1e-6:
                return False
            if len(planned_tasks) > cfg.bs_queue_packet_capacity:
                return False
            return True

        def check_collect_group(extra_uav_dev: Optional[Tuple[int, int]]) -> bool:
            group = list(other_collect)
            if extra_uav_dev is not None:
                group.append(extra_uav_dev)
            if not group:
                return True
            bw = cfg.uplink_bandwidth_hz / len(group)
            for u, d in group:
                rate = bw * math.log2(1.0 + max(float(uplink_snr_hz[u, d]) / bw, 0.0))
                bits = float(pending_bits[d])
                free = cfg.uav_buffer_capacity_bits - float(buf_total[u])
                transferred = min(bits, rate * service_time, max(free, 0.0))
                if rate < cfg.min_service_rate_bps or transferred <= 1e-6:
                    return False
            return True

        other_offloads_ok = all(
            check_offload_bs(b, None) for b in range(self.num_base_stations)
        )
        other_collects_ok = check_collect_group(None)

        if remaining_slots >= 2 and other_offloads_ok:
            free_u = cfg.uav_buffer_capacity_bits - float(buf_total[uav_index])
            if free_u > 1e-6:
                full_bw = cfg.uplink_bandwidth_hz
                for device in range(self.num_devices):
                    if device in selected_devices:
                        continue
                    bits = float(pending_bits[device])
                    if bits <= 1e-6:
                        continue
                    owner = int(dev_owners[device])
                    if owner != self.num_uavs and owner != uav_index:
                        continue
                    if owner == self.num_uavs and pkt_counts[uav_index] >= cfg.uav_buffer_packet_capacity:
                        continue
                    if float(pending_slack[device]) < 2.0 - 1e-6:
                        continue
                    rate_full = full_bw * math.log2(
                        1.0 + max(float(uplink_snr_hz[uav_index, device]) / full_bw, 0.0)
                    )
                    if rate_full < cfg.min_service_rate_bps or min(bits, rate_full * service_time, free_u) <= 1e-6:
                        continue
                    if check_collect_group((uav_index, device)):
                        mask[1 + device] = True

        edf_dev = edf_devices[uav_index]
        if 0 <= edf_dev < self.num_devices:
            bits = float(context["uav_head_bits_physical"][uav_index, edf_dev])
            cycles = float(context["uav_head_cycles_physical"][uav_index, edf_dev])
            if bits > 1e-6 and cycles > 1e-6:
                bs_owners = self._head_task_bs_owners_from_context(context, uav_index, edf_dev)
                if len(bs_owners) <= 1:
                    if not bs_owners:
                        mask[1 + self.num_devices] = True
                    if remaining_slots >= 2 and other_collects_ok:
                        slack = float(context["uav_head_slack_slots"][uav_index, edf_dev])
                        if slack >= 2.0 - 1e-6:
                            task_key = (edf_dev, int(round(slack)))
                            for bs in range(self.num_base_stations):
                                if bs_owners and bs not in bs_owners:
                                    continue
                                if any(
                                    not check_offload_bs(ob, None)
                                    for ob in range(self.num_base_stations)
                                    if ob != bs
                                ):
                                    continue
                                full_bw = float(self.uav_bs_bandwidth_hz[bs])
                                rate_full = full_bw * math.log2(
                                    1.0 + max(float(bs_snr_hz[uav_index, bs]) / full_bw, 0.0)
                                )
                                if rate_full < cfg.min_service_rate_bps or min(bits, rate_full * service_time) <= 1e-6:
                                    continue
                                q_bits, q_tasks = proj_queues[bs]
                                if len(q_tasks | {task_key}) > cfg.bs_queue_packet_capacity:
                                    continue
                                if self.bs_queue_capacity_bits[bs] - q_bits <= 1e-6:
                                    continue
                                if check_offload_bs(bs, (uav_index, edf_dev)):
                                    mask[2 + self.num_devices + bs] = True
        return mask

    def _get_context_move_table(
        self, context: Dict[str, Any]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cached = context.get("_move_table")
        if cached is not None:
            return cached
        cfg = self.config
        card = self.policy_factor_cardinalities[self.POLICY_MOVEMENT]
        starts = context["uav_positions"][:, :2].astype(np.float64)
        if not hasattr(self, "_move_deltas_xy"):
            deltas = np.zeros((card, 2), dtype=np.float64)
            for tok in range(card):
                h, sp_idx = self._decode_movement_token(tok)
                dist = float(cfg.move_speeds_mps[sp_idx]) * cfg.slot_duration_s
                if h == self.NORTH:
                    deltas[tok, 1] = dist
                elif h == self.SOUTH:
                    deltas[tok, 1] = -dist
                elif h == self.EAST:
                    deltas[tok, 0] = dist
                elif h == self.WEST:
                    deltas[tok, 0] = -dist
            self._move_deltas_xy = deltas
        endpoints = starts[:, None, :] + self._move_deltas_xy[None, :, :]
        valid = (
            (endpoints[:, :, 0] >= 0.0)
            & (endpoints[:, :, 0] <= cfg.area_width_m)
            & (endpoints[:, :, 1] >= 0.0)
            & (endpoints[:, :, 1] <= cfg.area_height_m)
        )
        result = (starts, endpoints, valid)
        context["_move_table"] = result
        return result

    def _fast_valid_movement_mask(
        self,
        context: Dict[str, Any],
        movement_prefix: np.ndarray,
        uav_index: int,
    ) -> np.ndarray:
        starts, endpoints, valid = self._get_context_move_table(context)
        card = self.policy_factor_cardinalities[self.POLICY_MOVEMENT]
        cfg = self.config
        tolerance = max(1e-3, 1e-6 * cfg.min_uav_separation_m)
        min_separation = cfg.min_uav_separation_m - tolerance
        min_sep_sq = min_separation ** 2
        coordinate_margin = 2.0 * np.finfo(np.float32).eps * math.hypot(cfg.area_width_m, cfg.area_height_m)
        endpoint_sep_sq = (min_separation + coordinate_margin) ** 2

        def pair_ok(u1: int, t1: int, u2: int, t2: int) -> bool:
            p0x = starts[u1, 0] - starts[u2, 0]
            p0y = starts[u1, 1] - starts[u2, 1]
            dvx = (endpoints[u1, t1, 0] - starts[u1, 0]) - (endpoints[u2, t2, 0] - starts[u2, 0])
            dvy = (endpoints[u1, t1, 1] - starts[u1, 1]) - (endpoints[u2, t2, 1] - starts[u2, 1])
            start_sq = p0x * p0x + p0y * p0y
            end_x, end_y = p0x + dvx, p0y + dvy
            if end_x * end_x + end_y * end_y < min(start_sq, endpoint_sep_sq):
                return False
            dv2 = dvx * dvx + dvy * dvy
            if dv2 <= 1e-18:
                s = 0.0
            else:
                s = -(p0x * dvx + p0y * dvy) / dv2
                if s < 0.0:
                    s = 0.0
                elif s > 1.0:
                    s = 1.0
            dx = p0x + dvx * s
            dy = p0y + dvy * s
            return (dx * dx + dy * dy) >= min_sep_sq

        known_others = [
            u for u in range(self.num_uavs)
            if u != uav_index and int(movement_prefix[u]) >= 0
        ]
        unknown_others = [
            u for u in range(self.num_uavs)
            if u != uav_index and int(movement_prefix[u]) < 0
        ]
        for i_idx, u1 in enumerate(known_others):
            t1 = int(movement_prefix[u1])
            if not valid[u1, t1]:
                return np.zeros(card, dtype=bool)
            for u2 in known_others[i_idx + 1 :]:
                t2 = int(movement_prefix[u2])
                if not pair_ok(u1, t1, u2, t2):
                    return np.zeros(card, dtype=bool)

        hover_others_ok = True
        for i_idx, u1 in enumerate(unknown_others):
            if not valid[u1, 0]:
                hover_others_ok = False
                break
            for u2 in known_others:
                if not pair_ok(u1, 0, u2, int(movement_prefix[u2])):
                    hover_others_ok = False
                    break
            if not hover_others_ok:
                break
            for u2 in unknown_others[i_idx + 1 :]:
                if not pair_ok(u1, 0, u2, 0):
                    hover_others_ok = False
                    break
            if not hover_others_ok:
                break

        mask = np.zeros(card, dtype=bool)
        for cand in range(card):
            if not valid[uav_index, cand]:
                continue
            ok = True
            for u2 in known_others:
                if not pair_ok(uav_index, cand, u2, int(movement_prefix[u2])):
                    ok = False
                    break
            if not ok:
                continue
            if not unknown_others:
                mask[cand] = True
                continue
            if hover_others_ok and all(pair_ok(uav_index, cand, u2, 0) for u2 in unknown_others):
                mask[cand] = True
                continue
            assigned = [(uav_index, cand)] + [(u, int(movement_prefix[u])) for u in known_others]
            mask[cand] = self._movement_completion_exists(
                context, assigned, unknown_others, min_sep_sq, endpoint_sep_sq
            )
        return mask

    def _movement_pair_table(
        self, context: Dict[str, Any], u1: int, u2: int, min_sep_sq: float, endpoint_sep_sq: float
    ) -> np.ndarray:
        tables = context.setdefault("_move_pair_tables", {})
        table = tables.get((u1, u2))
        if table is None:
            starts, endpoints, _ = self._get_context_move_table(context)
            p0 = starts[u1] - starts[u2]
            dv = (endpoints[u1] - starts[u1])[:, None] - (endpoints[u2] - starts[u2])[None, :]
            dv2 = dv[..., 0] * dv[..., 0] + dv[..., 1] * dv[..., 1]
            moving = dv2 > 1e-18
            s = -(p0[0] * dv[..., 0] + p0[1] * dv[..., 1]) / np.where(moving, dv2, 1.0)
            s = np.where(moving, np.clip(s, 0.0, 1.0), 0.0)
            dx, dy = p0[0] + dv[..., 0] * s, p0[1] + dv[..., 1] * s
            table = (dx * dx + dy * dy) >= min_sep_sq
            start_sq = p0[0] * p0[0] + p0[1] * p0[1]
            end_x, end_y = p0[0] + dv[..., 0], p0[1] + dv[..., 1]
            table &= end_x * end_x + end_y * end_y >= min(start_sq, endpoint_sep_sq)
            tables[u1, u2], tables[u2, u1] = table, table.T
        return table

    def _movement_completion_exists(
        self,
        context: Dict[str, Any],
        assigned: List[Tuple[int, int]],
        unknown: List[int],
        min_sep_sq: float,
        endpoint_sep_sq: float,
    ) -> bool:
        valid = self._get_context_move_table(context)[2]
        domains = {}
        for u in unknown:
            domain = valid[u].copy()
            for other, token in assigned:
                domain &= self._movement_pair_table(context, u, other, min_sep_sq, endpoint_sep_sq)[:, token]
            if not domain.any():
                return False
            domains[u] = domain

        def components(domains: Dict[int, np.ndarray]) -> List[List[int]]:
            remaining, groups = set(domains), []
            while remaining:
                group = [remaining.pop()]
                for u in group:
                    linked = [v for v in remaining if not self._movement_pair_table(
                        context, u, v, min_sep_sq, endpoint_sep_sq)[np.ix_(domains[u], domains[v])].all()]
                    group += linked
                    remaining.difference_update(linked)
                groups.append(group)
            return groups

        def solve(domains: Dict[int, np.ndarray]) -> bool:
            for group in components(domains):
                if len(group) == 1:
                    continue
                u = min(group, key=lambda v: (int(domains[v].sum()), v))
                for token in np.flatnonzero(domains[u]):
                    reduced = {v: domains[v] & self._movement_pair_table(context, u, v, min_sep_sq, endpoint_sep_sq)[token]
                               for v in group if v != u}
                    if all(d.any() for d in reduced.values()) and solve(reduced):
                        break
                else:
                    return False
            return True

        return solve(domains)

    def _policy_prefix_has_feasible_movement_completion(
        self,
        observation: np.ndarray,
        partial_policy_action: np.ndarray,
    ) -> bool:

        context = self._physical_context(observation)
        partial = np.asarray(partial_policy_action, dtype=np.int32)
        safe_completion = self.safe_policy_action()
        known = partial >= 0
        safe_completion[known] = partial[known]
        safe_physical = self.decode_policy_action(safe_completion)
        if self.is_feasible(observation, safe_physical):
            return True
        cardinality = self.policy_factor_cardinalities[self.POLICY_MOVEMENT]
        domains = []
        for uav in range(self.num_uavs):
            token = int(partial[uav, self.POLICY_MOVEMENT])
            domains.append((token,) if token >= 0 else tuple(range(cardinality)))

        trajectories: List[List[Optional[Tuple[np.ndarray, float]]]] = []
        for uav in range(self.num_uavs):
            options: List[Optional[Tuple[np.ndarray, float]]] = []
            for token in range(cardinality):
                horizontal, speed = self._decode_movement_token(token)
                endpoint, movement_time, _, valid = self._movement_result(
                    context["uav_positions"][uav], horizontal, speed
                )
                options.append((endpoint, movement_time) if valid else None)
            trajectories.append(options)

        assigned = -np.ones(self.num_uavs, dtype=np.int32)
        order = sorted(range(self.num_uavs), key=lambda index: len(domains[index]))
        tolerance = max(1e-3, 1e-6 * self.config.min_uav_separation_m)

        def compatible(uav: int, token: int) -> bool:
            trajectory = trajectories[uav][token]
            if trajectory is None:
                return False
            endpoint, movement_time = trajectory
            for other, other_token in enumerate(assigned):
                if other_token < 0:
                    continue
                other_endpoint, other_time = trajectories[other][int(other_token)]
                separation = self._minimum_trajectory_separation(
                    context["uav_positions"][uav],
                    endpoint,
                    movement_time,
                    context["uav_positions"][other],
                    other_endpoint,
                    other_time,
                    self.config.slot_duration_s,
                )
                if separation < self.config.min_uav_separation_m - tolerance:
                    return False
            return True

        def search(depth: int) -> bool:
            if depth == len(order):
                semantic = self.safe_policy_action()
                known = partial >= 0
                semantic[known] = partial[known]
                semantic[:, self.POLICY_MOVEMENT] = assigned
                physical = self.decode_policy_action(semantic)
                physical = self._resolve_buffer_service_targets(
                    observation, physical
                )
                for index in range(self.num_uavs):
                    mode = int(physical[index, self.MODE])
                    if mode == self.WAIT:
                        continue
                    if not self._service_combination_feasible(
                        context,
                        physical,
                        index,
                        mode,
                        int(physical[index, self.DEVICE]),
                        int(physical[index, self.BASE_STATION]),
                    ):
                        return False
                return self._joint_communication_feasible(context, physical)
            uav = order[depth]
            for token in domains[uav]:
                if not compatible(uav, int(token)):
                    continue
                assigned[uav] = int(token)
                if search(depth + 1):
                    return True
                assigned[uav] = -1
            return False

        return search(0)

    def canonicalize_joint_action(self, joint_action: np.ndarray) -> np.ndarray:

        action = np.asarray(joint_action, dtype=np.int32)
        if action.shape != self.action_shape:
            raise ValueError(f"joint_action must have shape {self.action_shape}.")
        canonical = action.copy()
        for factor, cardinality in enumerate(self.factor_cardinalities):
            values = canonical[:, factor]
            if np.any(values < 0) or np.any(values >= cardinality):
                raise ValueError("joint_action contains an out-of-range token.")

        for uav in range(self.num_uavs):
            horizontal = int(canonical[uav, self.HORIZONTAL])
            speed = float(
                self.config.move_speeds_mps[int(canonical[uav, self.SPEED])]
            )
            if horizontal == self.HORIZONTAL_IDLE or speed <= 1e-9:
                canonical[uav, self.HORIZONTAL] = self.HORIZONTAL_IDLE
                canonical[uav, self.SPEED] = 0

            mode = int(canonical[uav, self.MODE])
            device = int(canonical[uav, self.DEVICE])
            bs = int(canonical[uav, self.BASE_STATION])
            missing_required_target = (
                mode == self.COLLECT and device == self.none_device
            ) or (mode == self.OFFLOAD and bs == self.none_base_station)
            if mode == self.WAIT or missing_required_target:
                canonical[uav, self.MODE] = self.WAIT
                canonical[uav, self.DEVICE] = self.none_device
                canonical[uav, self.BASE_STATION] = self.none_base_station
            elif mode == self.COLLECT:
                canonical[uav, self.BASE_STATION] = self.none_base_station
            elif mode == self.LOCAL:
                canonical[uav, self.DEVICE] = 0
                canonical[uav, self.BASE_STATION] = self.none_base_station
            elif mode == self.OFFLOAD:
                canonical[uav, self.DEVICE] = 0
        return canonical

    def _edf_buffer_device_from_context(
        self,
        context: Dict[str, np.ndarray],
        uav: int,
    ) -> int:

        bits = context["uav_head_bits_physical"][uav]
        cycles = context["uav_head_cycles_physical"][uav]
        eligible = np.flatnonzero((bits > 1e-6) & (cycles > 1e-6))
        if eligible.size == 0:
            return 0
        slack = context["uav_head_slack_slots"][uav, eligible]
        return int(eligible[np.lexsort((eligible, slack))[0]])

    def _resolve_buffer_service_targets(
        self,
        observation: np.ndarray,
        joint_action: np.ndarray,
    ) -> np.ndarray:

        resolved = self.canonicalize_joint_action(joint_action)
        context = self._physical_context(observation)
        for uav in range(self.num_uavs):
            if int(resolved[uav, self.MODE]) in (self.LOCAL, self.OFFLOAD):
                resolved[uav, self.DEVICE] = self._edf_buffer_device_from_context(
                    context, uav
                )
        return resolved

    def _head_task_bs_owners_from_context(
        self,
        context: Dict[str, np.ndarray],
        uav: int,
        device: int,
    ) -> set:

        task_slack = int(round(context["uav_head_slack_slots"][uav, device]))
        device_scale = max(self.num_devices - 1, 1)
        owners = set()
        for bs in range(self.num_base_stations):
            for row in context["bs_packet_table"][bs]:
                if row[0] < 0.5 or row[3] * self.max_packet_cycles <= 1e-6:
                    continue
                row_device = int(round(row[1] * device_scale))
                row_slack = int(round(row[4] * self.config.task_deadline_slots))
                if row_device == device and row_slack == task_slack:
                    owners.add(bs)
        return owners

    def _movement_options(
        self,
        partial_action: np.ndarray,
        uav: int,
        factor: int,
        value: int,
    ) -> Iterable[Tuple[int, int]]:
        trial = np.array(partial_action, dtype=np.int32, copy=True)
        trial[uav, factor] = value
        options: List[Sequence[int]] = []
        for movement_factor, cardinality in enumerate(self.factor_cardinalities[:2]):
            current = int(trial[uav, movement_factor])
            options.append((current,) if current >= 0 else tuple(range(cardinality)))
        for horizontal in options[0]:
            for speed in options[1]:
                yield int(horizontal), int(speed)

    def _movement_result(
        self,
        position: np.ndarray,
        horizontal: int,
        speed_index: int,
    ) -> Tuple[np.ndarray, float, float, bool]:
        cfg = self.config
        if not 0 <= horizontal < 5:
            return position.copy(), 0.0, 0.0, False
        if not 0 <= speed_index < len(cfg.move_speeds_mps):
            return position.copy(), 0.0, 0.0, False
        speed = float(cfg.move_speeds_mps[speed_index])
        if horizontal == self.HORIZONTAL_IDLE and speed > 1e-9:
            return position.copy(), 0.0, 0.0, False
        if horizontal != self.HORIZONTAL_IDLE and speed <= 1e-9:
            return position.copy(), 0.0, 0.0, False
        distance = speed * cfg.slot_duration_s
        delta = np.zeros(3, dtype=np.float64)
        if horizontal == self.NORTH:
            delta[1] = distance
        elif horizontal == self.SOUTH:
            delta[1] = -distance
        elif horizontal == self.EAST:
            delta[0] = distance
        elif horizontal == self.WEST:
            delta[0] = -distance
        endpoint = np.asarray(position, dtype=np.float64) + delta
        movement_time = cfg.slot_duration_s if speed > 1e-9 else 0.0
        service_time = cfg.slot_duration_s
        valid = (
            0.0 <= endpoint[0] <= cfg.area_width_m
            and 0.0 <= endpoint[1] <= cfg.area_height_m
            and speed <= cfg.max_speed_mps + 1e-9
        )
        return endpoint, movement_time, service_time, bool(valid)

    def _completed_endpoint(
        self,
        context: Dict[str, np.ndarray],
        partial_action: np.ndarray,
        uav: int,
    ) -> Optional[Tuple[np.ndarray, float, float]]:
        tokens = partial_action[uav, :2]
        if np.any(tokens < 0):
            return None
        endpoint, movement_time, service_time, valid = self._movement_result(
            context["uav_positions"][uav],
            int(tokens[0]),
            int(tokens[1]),
        )
        if not valid:
            return None
        return endpoint, movement_time, service_time

    @staticmethod
    def _minimum_trajectory_separation(
        start_a: np.ndarray,
        endpoint_a: np.ndarray,
        movement_time_a: float,
        start_b: np.ndarray,
        endpoint_b: np.ndarray,
        movement_time_b: float,
        slot_duration: float,
    ) -> float:

        start_a = np.asarray(start_a, dtype=np.float64)
        endpoint_a = np.asarray(endpoint_a, dtype=np.float64)
        start_b = np.asarray(start_b, dtype=np.float64)
        endpoint_b = np.asarray(endpoint_b, dtype=np.float64)

        def position(start, endpoint, movement_time, time):
            if movement_time <= 1e-12 or time >= movement_time:
                return endpoint
            return start + (endpoint - start) * (time / movement_time)

        knots = sorted(
            {
                0.0,
                float(np.clip(movement_time_a, 0.0, slot_duration)),
                float(np.clip(movement_time_b, 0.0, slot_duration)),
                float(slot_duration),
            }
        )
        minimum = math.inf
        for left, right in zip(knots[:-1], knots[1:]):
            if right - left <= 1e-12:
                continue
            midpoint = 0.5 * (left + right)
            velocity_a = (
                (endpoint_a - start_a) / movement_time_a
                if movement_time_a > 1e-12 and midpoint < movement_time_a
                else np.zeros(3, dtype=np.float64)
            )
            velocity_b = (
                (endpoint_b - start_b) / movement_time_b
                if movement_time_b > 1e-12 and midpoint < movement_time_b
                else np.zeros(3, dtype=np.float64)
            )
            relative_position = position(
                start_a, endpoint_a, movement_time_a, left
            ) - position(start_b, endpoint_b, movement_time_b, left)
            relative_velocity = velocity_a - velocity_b
            speed_squared = float(np.dot(relative_velocity, relative_velocity))
            if speed_squared <= 1e-18:
                offset = 0.0
            else:
                offset = float(
                    np.clip(
                        -np.dot(relative_position, relative_velocity) / speed_squared,
                        0.0,
                        right - left,
                    )
                )
            minimum = min(
                minimum,
                float(np.linalg.norm(relative_position + relative_velocity * offset)),
            )
        return minimum

    def _movement_prefix_feasible(
        self,
        context: Dict[str, np.ndarray],
        partial_action: np.ndarray,
        uav: int,
        factor: int,
        value: int,
    ) -> bool:
        for horizontal, speed in self._movement_options(
            partial_action,
            uav,
            factor,
            value,
        ):
            endpoint, movement_time, _, valid = self._movement_result(
                context["uav_positions"][uav],
                horizontal,
                speed,
            )
            if not valid:
                continue
            return True
        return False

    def _joint_trajectory_feasible(
        self,
        context: Dict[str, np.ndarray],
        action: np.ndarray,
    ) -> bool:
        trajectories = []
        for uav in range(self.num_uavs):
            endpoint, movement_time, _, valid = self._movement_result(
                context["uav_positions"][uav],
                int(action[uav, self.HORIZONTAL]),
                int(action[uav, self.SPEED]),
            )
            if not valid:
                return False
            trajectories.append((endpoint, movement_time))
        for first in range(self.num_uavs):
            for second in range(first + 1, self.num_uavs):
                separation = self._minimum_trajectory_separation(
                    context["uav_positions"][first],
                    trajectories[first][0],
                    trajectories[first][1],
                    context["uav_positions"][second],
                    trajectories[second][0],
                    trajectories[second][1],
                    self.config.slot_duration_s,
                )
                tolerance = max(
                    1e-3,
                    1e-6 * self.config.min_uav_separation_m,
                )
                if separation < self.config.min_uav_separation_m - tolerance:
                    return False
        return True

    def _allocated_link_bandwidths(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:

        action = np.asarray(action, dtype=np.int32)
        uplink = np.zeros(self.num_uavs, dtype=np.float64)
        backhaul = np.zeros(self.num_uavs, dtype=np.float64)
        modes = action[:, self.MODE]
        collecting = np.flatnonzero(modes == self.COLLECT)
        if collecting.size:
            uplink[collecting] = self.config.uplink_bandwidth_hz / collecting.size
        for bs in range(self.num_base_stations):
            connected = np.flatnonzero(
                (modes == self.OFFLOAD)
                & (action[:, self.BASE_STATION] == bs)
            )
            if connected.size:
                backhaul[connected] = (
                    self.uav_bs_bandwidth_hz[bs] / connected.size
                )
        return uplink, backhaul

    def _joint_communication_feasible(
        self,
        context: Dict[str, np.ndarray],
        action: np.ndarray,
    ) -> bool:

        uplink_bandwidths, backhaul_bandwidths = self._allocated_link_bandwidths(
            action
        )
        planned_bs_bits = np.zeros(self.num_base_stations, dtype=np.float64)
        projected_queues = [
            self._projected_bs_queue_state(context, bs)
            for bs in range(self.num_base_stations)
        ]
        planned_bs_tasks = [set(tasks) for _, tasks in projected_queues]
        for uav in range(self.num_uavs):
            mode = int(action[uav, self.MODE])
            if mode not in (self.COLLECT, self.OFFLOAD):
                continue
            endpoint, movement_time, service_time, valid = self._movement_result(
                context["uav_positions"][uav],
                int(action[uav, self.HORIZONTAL]),
                int(action[uav, self.SPEED]),
            )
            if not valid or service_time <= 1e-9:
                return False
            device = int(action[uav, self.DEVICE])
            if mode == self.COLLECT:
                bits = context["device_pending_remaining_bits_physical"][device]
                rate = self._path_average_uplink_rate(
                    context["uav_positions"][uav],
                    endpoint,
                    movement_time,
                    context["device_positions"][device],
                    context["uplink_fading_power_physical"][uav, device],
                    uplink_bandwidths[uav],
                )
                free = (
                    self.config.uav_buffer_capacity_bits
                    - context["uav_buffer_total_bits"][uav]
                )
                transferred = min(bits, rate * service_time, max(free, 0.0))
            else:
                bs = int(action[uav, self.BASE_STATION])
                bits = context["uav_head_bits_physical"][uav, device]
                rate = self._path_average_uav_bs_rate(
                    context["uav_positions"][uav],
                    endpoint,
                    movement_time,
                    bs,
                    context["uav_bs_fading_power_physical"][uav, bs],
                    backhaul_bandwidths[uav],
                    bs_position=context["bs_positions"][bs],
                )
                transferred = min(bits, rate * service_time)
                planned_bs_bits[bs] += transferred
                planned_bs_tasks[bs].add(
                    (device, int(round(context["uav_head_slack_slots"][uav, device])))
                )
            if rate < self.config.min_service_rate_bps or transferred <= 1e-6:
                return False
        for bs, planned in enumerate(planned_bs_bits):
            if planned <= 1e-6:
                continue
            free = (
                self.bs_queue_capacity_bits[bs]
                - projected_queues[bs][0]
            )
            if planned > free + 1e-6:
                return False
            if len(planned_bs_tasks[bs]) > self.config.bs_queue_packet_capacity:
                return False
        return True

    def _selected_collection_devices(
        self, partial_action: np.ndarray, exclude_uav: int
    ) -> set:
        selected = set()
        for uav in range(self.num_uavs):
            if uav == exclude_uav:
                continue
            mode = int(partial_action[uav, self.MODE])
            device = int(partial_action[uav, self.DEVICE])
            if mode == self.COLLECT and 0 <= device < self.num_devices:
                selected.add(device)
        return selected

    def _projected_bs_queue_bits(
        self,
        context: Dict[str, np.ndarray],
        bs: int,
    ) -> float:

        return self._projected_bs_queue_state(context, bs)[0]

    def _projected_bs_queue_state(
        self,
        context: Dict[str, Any],
        bs: int,
    ) -> Tuple[float, set]:
        cache = context.get("_projected_bs_queue_states")
        if cache is None:
            cache = {}
            context["_projected_bs_queue_states"] = cache
        if bs in cache:
            return cache[bs]
        """Project EDF backlog and task identities using observation data only."""

        compute_budget = (
            self.bs_cpu_hz[bs]
            * context["bs_compute_available"][bs]
            * self.config.slot_duration_s
        )
        remaining_bits = 0.0
        remaining_tasks = set()
        for row in context["bs_packet_table"][bs]:
            if row[0] < 0.5:
                continue
            bits = float(row[2] * self.max_packet_bits)
            cycles = float(row[3] * self.max_packet_cycles)
            task_key = (
                int(round(row[1] * max(self.num_devices - 1, 1))),
                int(round(row[4] * self.config.task_deadline_slots)),
            )
            rounding_margin = 32.0 * np.finfo(np.float32).eps * (
                abs(compute_budget) + abs(cycles) + 1.0
            )
            if cycles > compute_budget - rounding_margin:
                remaining_tasks.add(task_key)
            if compute_budget >= cycles - 1e-6:
                compute_budget = max(compute_budget - cycles, 0.0)
            else:
                cycles_per_bit = cycles / max(bits, 1e-12)
                remaining_bits += max(cycles - compute_budget, 0.0) / max(
                    cycles_per_bit, 1e-12
                )
                compute_budget = 0.0
        result = (remaining_bits, remaining_tasks)
        cache[bs] = result
        return result

    def _service_combination_feasible(
        self,
        context: Dict[str, np.ndarray],
        partial_action: np.ndarray,
        uav: int,
        mode: int,
        device: int,
        bs: int,
    ) -> bool:
        cfg = self.config
        if mode == self.WAIT:
            return device == self.none_device and bs == self.none_base_station
        if not 0 <= device < self.num_devices:
            return False
        movement = self._completed_endpoint(context, partial_action, uav)
        if movement is None:
            return False
        endpoint, movement_time, service_time = movement
        startpoint = context["uav_positions"][uav]
        if service_time <= 1e-9:
            return False
        remaining_slots = int(round(float(context["remaining_slots"][0])))
        if mode == self.COLLECT:
            if bs != self.none_base_station:
                return False
            if remaining_slots < 2:
                return False
            if device in self._selected_collection_devices(
                partial_action, exclude_uav=uav
            ):
                return False
            bits = context["device_pending_remaining_bits_physical"][device]
            owner = int(np.argmax(context["device_collection_owner"][device]))
            if owner != self.num_uavs and owner != uav:
                return False
            if (
                owner == self.num_uavs
                and context["uav_packet_counts"][uav]
                >= cfg.uav_buffer_packet_capacity
            ):
                return False
            if context["device_pending_slack_slots"][device] < 2.0 - 1e-6:
                return False
            free = cfg.uav_buffer_capacity_bits - context["uav_buffer_total_bits"][uav]
            if bits <= 1e-6 or free <= 1e-6:
                return False
            rate = self._path_average_uplink_rate(
                startpoint,
                endpoint,
                movement_time,
                context["device_positions"][device],
                context["uplink_fading_power_physical"][uav, device],
            )
            return (
                rate >= cfg.min_service_rate_bps
                and min(bits, rate * service_time, free) > 1e-6
            )
        bits = context["uav_head_bits_physical"][uav, device]
        cycles = context["uav_head_cycles_physical"][uav, device]
        if bits <= 1e-6 or cycles <= 1e-6:
            return False
        bs_owners = self._head_task_bs_owners_from_context(context, uav, device)
        if len(bs_owners) > 1:
            return False
        if mode == self.LOCAL:
            return bs == self.none_base_station and not bs_owners
        if mode != self.OFFLOAD or not 0 <= bs < self.num_base_stations:
            return False
        if bs_owners and bs not in bs_owners:
            return False
        if remaining_slots < 2:
            return False
        if context["uav_head_slack_slots"][uav, device] < 2.0 - 1e-6:
            return False
        rate = self._path_average_uav_bs_rate(
            startpoint,
            endpoint,
            movement_time,
            bs,
            context["uav_bs_fading_power_physical"][uav, bs],
            bs_position=context["bs_positions"][bs],
        )
        if rate < cfg.min_service_rate_bps or min(bits, rate * service_time) <= 1e-6:
            return False
        projected_queue_bits, queued_tasks = self._projected_bs_queue_state(context, bs)
        task_key = (device, int(round(context["uav_head_slack_slots"][uav, device])))
        if len(queued_tasks | {task_key}) > cfg.bs_queue_packet_capacity:
            return False
        free = self.bs_queue_capacity_bits[bs] - projected_queue_bits
        return free > 1e-6

    def _service_prefix_feasible(
        self,
        context: Dict[str, np.ndarray],
        partial_action: np.ndarray,
        uav: int,
        factor: int,
        value: int,
    ) -> bool:
        trial = np.array(partial_action, dtype=np.int32, copy=True)
        trial[uav, factor] = value
        domains: List[Sequence[int]] = []
        for service_factor, cardinality in zip(
            (self.MODE, self.DEVICE, self.BASE_STATION),
            self.factor_cardinalities[self.MODE :],
        ):
            current = int(trial[uav, service_factor])
            domains.append((current,) if current >= 0 else tuple(range(cardinality)))
        for mode in domains[0]:
            for device in domains[1]:
                for bs in domains[2]:
                    if self._service_combination_feasible(
                        context,
                        trial,
                        uav,
                        int(mode),
                        int(device),
                        int(bs),
                    ):
                        return True
        return False

    def valid_token_mask(
        self,
        observation: np.ndarray,
        partial_joint_action: np.ndarray,
        uav_index: int,
        factor_index: int,
    ) -> np.ndarray:

        partial = np.asarray(partial_joint_action, dtype=np.int32)
        if partial.shape != self.action_shape:
            raise ValueError(
                f"partial_joint_action must have shape {self.action_shape}."
            )
        if not 0 <= uav_index < self.num_uavs:
            raise IndexError("uav_index is out of range.")
        if not 0 <= factor_index < self.TOKENS_PER_UAV:
            raise IndexError("factor_index is out of range.")
        context = self._physical_context(observation)
        cardinality = self.factor_cardinalities[factor_index]
        mask = np.zeros(cardinality, dtype=bool)
        for value in range(cardinality):
            if factor_index <= self.SPEED:
                mask[value] = self._movement_prefix_feasible(
                    context,
                    partial,
                    uav_index,
                    factor_index,
                    value,
                )
            else:
                mask[value] = self._service_prefix_feasible(
                    context,
                    partial,
                    uav_index,
                    factor_index,
                    value,
                )
            if (
                mask[value]
                and (uav_index, factor_index) == self.denoising_order[-1]
            ):
                complete = partial.copy()
                complete[uav_index, factor_index] = value
                if np.all(complete >= 0):
                    mask[value] = self._joint_trajectory_feasible(
                        context, complete
                    ) and self._joint_communication_feasible(context, complete)
        return mask

    def valid_structural_token_mask(
        self,
        partial_joint_action: np.ndarray,
        uav_index: int,
        factor_index: int,
    ) -> np.ndarray:

        partial = np.asarray(partial_joint_action, dtype=np.int32)
        if partial.shape != self.action_shape:
            raise ValueError(
                f"partial_joint_action must have shape {self.action_shape}."
            )
        if not 0 <= uav_index < self.num_uavs:
            raise IndexError("uav_index is out of range.")
        if not 0 <= factor_index < self.TOKENS_PER_UAV:
            raise IndexError("factor_index is out of range.")

        cardinality = self.factor_cardinalities[factor_index]
        mask = np.ones(cardinality, dtype=bool)
        if factor_index == self.SPEED:
            horizontal = int(partial[uav_index, self.HORIZONTAL])
            mask[:] = False
            for value, horizontal_speed in enumerate(self.config.move_speeds_mps):
                direction_consistent = (
                    horizontal == self.HORIZONTAL_IDLE
                    and horizontal_speed <= 1e-9
                ) or (
                    horizontal != self.HORIZONTAL_IDLE
                    and horizontal_speed > 1e-9
                )
                mask[value] = (
                    direction_consistent
                    and horizontal_speed <= self.config.max_speed_mps + 1e-9
                )
        elif factor_index == self.DEVICE:
            mode = int(partial[uav_index, self.MODE])
            mask[:] = False
            if mode == self.WAIT:
                mask[self.none_device] = True
            elif mode in (self.COLLECT, self.LOCAL, self.OFFLOAD):
                mask[: self.num_devices] = True
        elif factor_index == self.BASE_STATION:
            mode = int(partial[uav_index, self.MODE])
            mask[:] = False
            if mode in (self.WAIT, self.COLLECT, self.LOCAL):
                mask[self.none_base_station] = True
            elif mode == self.OFFLOAD:
                mask[: self.num_base_stations] = True
        return mask

    def is_structurally_feasible(self, joint_action: np.ndarray) -> bool:

        action = np.asarray(joint_action, dtype=np.int32)
        if action.shape != self.action_shape:
            return False
        partial = -np.ones(self.action_shape, dtype=np.int32)
        for uav, factor in self.denoising_order:
            value = int(action[uav, factor])
            mask = self.valid_structural_token_mask(partial, uav, factor)
            if value < 0 or value >= mask.size or not mask[value]:
                return False
            partial[uav, factor] = value
        return True

    def is_joint_action_feasible(
        self,
        observation: np.ndarray,
        joint_action: np.ndarray,
        return_reasons: bool = False,
    ):

        action = np.asarray(joint_action, dtype=np.int32)
        reasons: List[str] = []
        if action.shape != self.action_shape:
            reasons.append(f"shape must be {self.action_shape}")
            return (False, reasons) if return_reasons else False
        if not self.is_structurally_feasible(action):
            reasons.append("joint action violates static compound-action grammar")
            return (False, reasons) if return_reasons else False
        action = self._resolve_buffer_service_targets(observation, action)
        context = self._physical_context(observation)
        for uav in range(self.num_uavs):
            mode = int(action[uav, self.MODE])
            device = int(action[uav, self.DEVICE])
            bs = int(action[uav, self.BASE_STATION])
            if not self._service_combination_feasible(
                context, action, uav, mode, device, bs
            ):
                reasons.append(f"infeasible movement/service choice for uav={uav}")
                return (False, reasons) if return_reasons else False
        if not self._joint_trajectory_feasible(context, action):
            reasons.append("continuous UAV trajectories violate the safety distance")
            return (False, reasons) if return_reasons else False
        if not self._joint_communication_feasible(context, action):
            reasons.append("shared OFDMA bandwidth is insufficient for the selected links")
            return (False, reasons) if return_reasons else False
        return (True, reasons) if return_reasons else True

    def is_feasible(
        self,
        observation: np.ndarray,
        joint_action: np.ndarray,
        return_reasons: bool = False,
    ):

        return self.is_joint_action_feasible(
            observation, joint_action, return_reasons=return_reasons
        )

    def sample_random_action(
        self,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:

        generator = rng or self.rng
        policy_action = self.safe_policy_action()
        movement_cardinality = self.policy_factor_cardinalities[
            self.POLICY_MOVEMENT
        ]
        for uav in range(self.num_uavs):
            policy_action[uav, self.POLICY_MOVEMENT] = int(
                generator.integers(movement_cardinality)
            )
            mode = int(generator.integers(4))
            if mode == self.WAIT:
                service_token = 0
            elif mode == self.COLLECT:
                service_token = 1 + int(generator.integers(self.num_devices))
            elif mode == self.LOCAL:
                service_token = 1 + self.num_devices
            else:
                service_token = (
                    2
                    + self.num_devices
                    + int(generator.integers(self.num_base_stations))
                )
            policy_action[uav, self.POLICY_SERVICE] = service_token
        return self.decode_policy_action(policy_action)

    def sample_random_feasible(
        self,
        observation: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        generator = rng or self.rng
        for _ in range(64):
            partial = -np.ones(self.action_shape, dtype=np.int32)
            dead_end = False
            for uav, factor in self.denoising_order:
                mask = self.valid_token_mask(observation, partial, uav, factor)
                valid = np.flatnonzero(mask)
                if valid.size == 0:
                    dead_end = True
                    break
                partial[uav, factor] = int(generator.choice(valid))
            if not dead_end and self.is_feasible(observation, partial):
                return partial
        safe = self.safe_joint_action()
        if not self.is_feasible(observation, safe):
            raise RuntimeError("No feasible random or safe joint action was found.")
        return safe

    def _project_to_feasible_joint_action(
        self,
        observation: np.ndarray,
        joint_action: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:

        action = self._resolve_buffer_service_targets(observation, joint_action)
        feasible, reasons = self.is_feasible(
            observation,
            action,
            return_reasons=True,
        )
        if feasible:
            return action, np.empty(0, dtype=np.int32), reasons

        safe = self.safe_joint_action()
        offset = self.current_slot % self.num_uavs
        replacement_order = tuple(
            (offset + index) % self.num_uavs for index in range(self.num_uavs)
        )
        for replacement_count in range(1, self.num_uavs + 1):
            for replaced in itertools.combinations(
                replacement_order, replacement_count
            ):
                projected = action.copy()
                projected[list(replaced)] = safe[list(replaced)]
                if self.is_feasible(observation, projected):
                    return (
                        projected,
                        np.asarray(sorted(replaced), dtype=np.int32),
                        reasons,
                    )
        raise RuntimeError(
            "The environment entered a state without a feasible safe WAIT action."
        )

    def step(self, joint_action: np.ndarray):

        if self.current_slot >= self.config.horizon_slots:
            raise RuntimeError(
                "step() called after the episode terminated; call reset()."
            )
        cfg = self.config
        self._assert_single_bs_workload()
        slot_start_bs_owners = {
            packet.packet_id: {
                bs for bs, cycles in packet.bs_remaining_cycles.items()
                if cycles > 1e-6
            }
            for packet in self._active_packets()
        }
        latest_processed_before = self.latest_processed_generation_slot.copy()
        observation = self._observation()
        submitted_action = self._resolve_buffer_service_targets(
            observation, joint_action
        )
        projection_started = time.perf_counter()
        action, projected_uavs, reasons = self._project_to_feasible_joint_action(
            observation, submitted_action
        )
        projection_time_s = time.perf_counter() - projection_started
        invalid = projected_uavs.size > 0
        feasible = not invalid
        invalid_action_fraction = float(projected_uavs.size / self.num_uavs)
        if invalid:
            self.constraint_violations += 1
            self.projected_uav_actions += int(projected_uavs.size)

        completions_before = self.completed_on_time
        dropped_deadline_before = self.dropped_deadline
        drops_before = self.dropped_deadline + self.dropped_superseded
        endpoints = np.zeros_like(self.uav_positions)
        movement_times = np.zeros(self.num_uavs, dtype=np.float64)
        service_times = np.zeros(self.num_uavs, dtype=np.float64)
        propulsion_energy = np.zeros(self.num_uavs, dtype=np.float64)
        local_energy = np.zeros(self.num_uavs, dtype=np.float64)
        communication_energy = np.zeros(self.num_uavs, dtype=np.float64)
        collected_data_bits = np.zeros(self.num_uavs, dtype=np.float64)
        offloaded_data_bits = np.zeros(self.num_uavs, dtype=np.float64)
        uplink_bandwidths, uav_bs_bandwidths = self._allocated_link_bandwidths(action)

        for uav in range(self.num_uavs):
            endpoint, movement_time, service_time, valid = self._movement_result(
                self.uav_positions[uav],
                int(action[uav, self.HORIZONTAL]),
                int(action[uav, self.SPEED]),
            )
            if not valid:
                bounded = np.clip(endpoint[:2], 0.0, [cfg.area_width_m, cfg.area_height_m])
                if not 0.0 < np.abs(endpoint[:2] - bounded).max() <= 1e-3:
                    raise AssertionError(
                        "Validated movement became invalid during execution."
                    )
                endpoint[:2] = bounded
            endpoints[uav] = endpoint
            movement_times[uav] = movement_time
            service_times[uav] = service_time
            propulsion_energy[uav] = self._propulsion_energy(
                self.uav_positions[uav],
                endpoint,
                movement_time,
            )

        self._process_bs_queues()

        for uav in range(self.num_uavs):
            mode = int(action[uav, self.MODE])
            device = int(action[uav, self.DEVICE])
            bs = int(action[uav, self.BASE_STATION])
            if mode == self.WAIT:
                continue
            if mode == self.COLLECT:
                packet = self.device_pending[device]
                if packet is None:
                    raise AssertionError("Validated collection has no pending packet.")
                if packet.collector_uav not in (-1, uav):
                    raise AssertionError("A partial collection changed its assigned UAV.")
                if packet.collector_uav < 0:
                    if len(self.uav_buffers[uav]) >= cfg.uav_buffer_packet_capacity:
                        raise AssertionError("Validated collection exceeds UAV packet capacity.")
                    packet.collector_uav = uav
                    self.uav_buffers[uav].append(packet)
                rate = self._path_average_uplink_rate(
                    self.uav_positions[uav],
                    endpoints[uav],
                    movement_times[uav],
                    self.device_positions[device],
                    self.uplink_fading_power[uav, device],
                    uplink_bandwidths[uav],
                )
                free = cfg.uav_buffer_capacity_bits - self._buffer_bits(uav)
                transferred = min(
                    packet.remaining_collection_bits,
                    rate * service_times[uav],
                    max(free, 0.0),
                )
                if transferred <= 1e-6:
                    raise AssertionError("Validated collection transferred no data.")
                packet.remaining_collection_bits -= transferred
                packet.remaining_uav_bits += transferred
                packet.remaining_cycles += transferred * packet.cycles_per_bit
                collected_data_bits[uav] = transferred
                if packet.remaining_collection_bits <= 1e-6:
                    packet.remaining_collection_bits = 0.0
                    self.device_pending[device] = None
                    self.collected_tasks += 1
                continue
            packet = self._head_packet(uav, device)
            if packet is None:
                raise AssertionError(
                    "Validated processing action has no buffered packet."
                )
            if mode == self.LOCAL:
                if slot_start_bs_owners.get(packet.packet_id):
                    raise AssertionError("A task cannot compute at UAV and BS in one slot.")
                processed_cycles = min(
                    packet.remaining_cycles,
                    cfg.uav_cpu_hz * service_times[uav],
                )
                local_energy[uav] = (
                    cfg.cpu_energy_coefficient
                    * processed_cycles
                    * cfg.uav_cpu_hz**2
                )
                packet.remaining_cycles -= processed_cycles
                packet.remaining_uav_bits -= processed_cycles / packet.cycles_per_bit
                if packet.remaining_uav_bits <= 1e-6:
                    self.uav_buffers[uav].remove(packet)
                    packet.remaining_uav_bits = 0.0
                    packet.remaining_cycles = 0.0
                if self._task_finished(packet):
                    self._mark_completed(packet)
            elif mode == self.OFFLOAD:
                owners = slot_start_bs_owners.get(packet.packet_id, set())
                if owners and bs not in owners:
                    raise AssertionError("A task cannot have work at different BSs in one slot.")
                rate = self._path_average_uav_bs_rate(
                    self.uav_positions[uav],
                    endpoints[uav],
                    movement_times[uav],
                    bs,
                    self.uav_bs_fading_power[uav, bs],
                    uav_bs_bandwidths[uav],
                )
                transferred = min(
                    packet.remaining_uav_bits,
                    rate * service_times[uav],
                    max(
                        self.bs_queue_capacity_bits[bs]
                        - self._bs_queue_bits(bs),
                        0.0,
                    ),
                )
                if transferred <= 1e-6:
                    raise AssertionError("Validated offload transferred no data.")
                transmission_time = transferred / max(rate, 1e-12)
                communication_energy[uav] = cfg.uav_transmit_power_w * transmission_time
                packet.remaining_uav_bits -= transferred
                transferred_cycles = transferred * packet.cycles_per_bit
                packet.remaining_cycles -= transferred_cycles
                packet.bs_remaining_cycles[bs] = (
                    packet.bs_remaining_cycles.get(bs, 0.0) + transferred_cycles
                )
                if packet not in self.bs_queues[bs]:
                    if len(self.bs_queues[bs]) >= cfg.bs_queue_packet_capacity:
                        raise AssertionError("Validated offload exceeds BS packet capacity.")
                    self.bs_queues[bs].append(packet)
                offloaded_data_bits[uav] = transferred
                if packet.remaining_uav_bits <= 1e-6:
                    packet.remaining_uav_bits = 0.0
                    packet.remaining_cycles = 0.0
                    self.uav_buffers[uav].remove(packet)
            else:
                raise AssertionError("Unknown service mode.")

        self.uav_positions = endpoints
        for device in range(self.num_devices):
            latest_generation = self.latest_processed_generation_slot[device]
            if latest_generation > latest_processed_before[device]:
                self.device_aoi[device] = (
                    self.current_slot - latest_generation + 1
                )
            else:
                self.device_aoi[device] += 1.0

        self._expire_packets()
        slot_energy = propulsion_energy + local_energy + communication_energy
        self.cumulative_uav_energy_j += slot_energy
        completed_this_slot = self.completed_on_time - completions_before

        self.current_slot += 1
        done = self.current_slot >= cfg.horizon_slots
        if not done:
            self._update_exogenous_state()
            if self.current_slot < self.active_arrival_slots:
                self._generate_arrivals(self.current_slot)

        dropped_deadline_this_slot = self.dropped_deadline - dropped_deadline_before
        dropped_this_slot = (
            self.dropped_deadline + self.dropped_superseded - drops_before
        )
        mean_aoi = float(np.mean(self.device_aoi))
        mean_aoi_s = mean_aoi * cfg.slot_duration_s
        normalized_aoi = mean_aoi / cfg.horizon_slots
        processed_slot = self.current_slot - 1
        if cfg.reward_mode == "direct":
            reward_completion_dense = cfg.reward_completion_weight * float(
                completed_this_slot
            )
            reward_completion_correction = 0.0
            reward_completion = reward_completion_dense
            reward_aoi = -cfg.reward_aoi_weight * float(mean_aoi_s)
            reward_drop = -cfg.reward_drop_weight * float(
                dropped_deadline_this_slot
            )
            over_budget_uavs = int(
                np.sum(self.cumulative_uav_energy_j > cfg.uav_energy_budget_j)
            )
            reward_energy = (
                -cfg.reward_energy_weight * float(np.sum(slot_energy) / 1000.0)
                - cfg.reward_energy_excess_penalty * float(over_budget_uavs)
            )
            reward_violation = (
                -cfg.invalid_joint_action_penalty * float(projected_uavs.size)
                if invalid
                else 0.0
            )
        elif cfg.objective_aligned_reward:
            expected_generated = self.num_devices * (
                (1.0 if cfg.force_initial_arrivals else 0.0)
                + cfg.packet_arrival_probability
                * (
                    self.active_arrival_slots
                    - (1 if cfg.force_initial_arrivals else 0)
                )
            )
            expected_generated = max(float(expected_generated), 1.0)
            reward_completion_dense = cfg.reward_completion_weight * (
                completed_this_slot / expected_generated
            )
            reward_completion_correction = 0.0
            if done:
                exact_completion_ratio = self.completed_on_time / max(
                    self.generated_tasks, 1
                )
                dense_completion_ratio = (
                    self.completed_on_time / expected_generated
                )
                reward_completion_correction = cfg.reward_completion_weight * (
                    exact_completion_ratio - dense_completion_ratio
                )
            reward_completion = (
                reward_completion_dense + reward_completion_correction
            )
            reward_aoi = -cfg.reward_aoi_weight * (
                normalized_aoi / cfg.horizon_slots
            )
            reward_energy = 0.0
            reward_drop = 0.0
            reward_violation = (
                -(
                    cfg.invalid_joint_action_penalty
                    * invalid_action_fraction
                    / cfg.horizon_slots
                )
                if invalid
                else 0.0
            )
        else:
            normalized_energy = float(
                np.sum(slot_energy)
                / max(
                    self.num_uavs * self.hover_power_w * cfg.slot_duration_s,
                    1e-9,
                )
            )
            reward_completion_dense = cfg.reward_completion_weight * (
                completed_this_slot / max(self.num_uavs, 1)
            )
            reward_completion_correction = 0.0
            reward_completion = reward_completion_dense
            reward_aoi = (
                -cfg.reward_aoi_weight * normalized_aoi
                if processed_slot < self.active_arrival_slots
                else 0.0
            )
            reward_energy = -cfg.reward_energy_weight * normalized_energy
            reward_drop = -cfg.reward_drop_weight * (
                dropped_this_slot / max(self.num_devices, 1)
            )
            reward_violation = (
                -cfg.invalid_joint_action_penalty * invalid_action_fraction
                if invalid
                else 0.0
            )
        paper_objective_reward = (
            reward_completion
            + reward_aoi
            + reward_energy
            + reward_drop
        )
        reward = paper_objective_reward + reward_violation

        self._assert_task_conservation()
        next_observation = self._observation()
        denominator = max(self.generated_tasks, 1)
        admitted_denominator = max(self.collected_tasks, 1)
        unfinished_admitted = sum(
            packet.remaining_collection_bits <= 1e-6
            for packet in self._active_packets()
        )
        completed_latencies = np.asarray(
            self.completed_task_latencies_s, dtype=np.float64
        )
        mean_completion_time = (
            float(np.mean(completed_latencies))
            if completed_latencies.size
            else float("nan")
        )
        p95_completion_time = (
            float(np.percentile(completed_latencies, 95))
            if completed_latencies.size
            else float("nan")
        )
        info = {
            "slot": self.current_slot - 1,
            "arrival_phase": bool(
                processed_slot < self.active_arrival_slots
            ),
            "aoi_scored": bool(
                cfg.reward_mode == "direct"
                or cfg.objective_aligned_reward
                or (
                    cfg.aoi_warmup_slots
                    <= processed_slot
                    < self.active_arrival_slots
                )
            ),
            "joint_action_feasible": feasible,
            "executed_joint_action_feasible": True,
            "submitted_joint_action": submitted_action.copy(),
            "executed_joint_action": action.copy(),
            "projected_uav_indices": projected_uavs.copy(),
            "projected_uav_action_count": int(projected_uavs.size),
            "projected_uav_action_fraction": invalid_action_fraction,
            "action_projection_time_s": float(projection_time_s),
            "constraint_violation_reasons": reasons,
            "device_aoi": self.device_aoi.copy(),
            "device_aoi_s": self.device_aoi.copy() * cfg.slot_duration_s,
            "latest_processed_generation_slot": (
                self.latest_processed_generation_slot.copy()
            ),
            "mean_aoi": mean_aoi,
            "mean_aoi_s": mean_aoi_s,
            "p95_aoi": float(np.percentile(self.device_aoi, 95)),
            "p95_aoi_s": float(
                np.percentile(self.device_aoi, 95) * cfg.slot_duration_s
            ),
            "mean_task_completion_time_s": mean_completion_time,
            "p95_task_completion_time_s": p95_completion_time,
            "generated_tasks": self.generated_tasks,
            "collected_tasks": self.collected_tasks,
            "collection_ratio": self.collected_tasks / denominator,
            "completed_on_time": self.completed_on_time,
            "completed_late": self.completed_late,
            "completion_ratio": self.completed_on_time / denominator,
            "offered_completion_ratio": self.completed_on_time / denominator,
            "admitted_completion_ratio": (
                self.completed_on_time / admitted_denominator
            ),
            "unfinished_admitted_tasks": unfinished_admitted,
            "unfinished_admitted_ratio": (
                unfinished_admitted / admitted_denominator
            ),
            "dropped_deadline": self.dropped_deadline,
            "dropped_deadline_pending": self.dropped_deadline_pending,
            "dropped_deadline_admitted": self.dropped_deadline_admitted,
            "dropped_superseded": self.dropped_superseded,
            "drop_ratio": (self.dropped_deadline + self.dropped_superseded)
            / denominator,
            "deadline_drop_ratio": self.dropped_deadline / denominator,
            "supersession_ratio": self.dropped_superseded / denominator,
            "admitted_deadline_drop_ratio": (
                self.dropped_deadline_admitted / admitted_denominator
            ),
            "uav_buffer_occupancy": np.asarray(
                [self._buffer_bits(uav) for uav in range(self.num_uavs)]
            )
            / cfg.uav_buffer_capacity_bits,
            "bs_queue_occupancy": np.asarray(
                [self._bs_queue_bits(bs) for bs in range(self.num_base_stations)]
            )
            / self.bs_queue_capacity_bits,
            "bs_load": self.bs_load.copy(),
            "bs_types": self.bs_types,
            "bs_labels": self.bs_labels,
            "bs_height_m": self.bs_height_m.copy(),
            "bs_carrier_frequency_hz": self.bs_carrier_frequency_hz.copy(),
            "bs_uav_bandwidth_pool_hz": self.uav_bs_bandwidth_hz.copy(),
            "bs_receiver_noise_figure_db": (
                self.bs_receiver_noise_figure_db.copy()
            ),
            "bs_cpu_hz": self.bs_cpu_hz.copy(),
            "bs_queue_capacity_bits": self.bs_queue_capacity_bits.copy(),
            "bs_load_mean": self.bs_load_mean.copy(),
            "horizontal_speed_mps": np.asarray(
                [cfg.move_speeds_mps[int(index)] for index in action[:, self.SPEED]],
                dtype=np.float64,
            ),
            "movement_distance_m": np.asarray(
                [cfg.move_speeds_mps[int(index)] for index in action[:, self.SPEED]],
                dtype=np.float64,
            )
            * cfg.slot_duration_s,
            "propulsion_energy_j": propulsion_energy,
            "local_computing_energy_j": local_energy,
            "uav_bs_communication_energy_j": communication_energy,
            "collected_data_bits": collected_data_bits,
            "offloaded_data_bits": offloaded_data_bits,
            "uplink_allocated_bandwidth_hz": uplink_bandwidths,
            "uav_bs_allocated_bandwidth_hz": uav_bs_bandwidths,
            "total_uav_energy_j": slot_energy,
            "cumulative_uav_energy_j": self.cumulative_uav_energy_j.copy(),
            "uav_energy_budget_j": float(cfg.uav_energy_budget_j),
            "uav_energy_budget_utilization": (
                self.cumulative_uav_energy_j / cfg.uav_energy_budget_j
            ),
            "reward_completion": reward_completion,
            "reward_completion_dense": reward_completion_dense,
            "reward_completion_terminal_correction": (
                reward_completion_correction
            ),
            "reward_aoi": reward_aoi,
            "reward_energy": reward_energy,
            "reward_drop": reward_drop,
            "reward_violation": reward_violation,
            "paper_objective_reward": paper_objective_reward,
            "projection_penalty": reward_violation,
            "active_tasks": self._active_task_count(),
            "task_conservation_error": self._task_conservation_error(),
        }
        return next_observation, float(reward), bool(done), info

    def _process_bs_queues(self) -> None:
        cfg = self.config
        for bs in range(self.num_base_stations):
            capacity = (
                self.bs_cpu_hz[bs] * (1.0 - self.bs_load[bs]) * cfg.slot_duration_s
            )
            queue = self.bs_queues[bs]
            queue.sort(
                key=lambda packet: (
                    packet.deadline_slot,
                    packet.generation_slot,
                    packet.packet_id,
                )
            )
            while queue and capacity > 1e-6:
                packet = queue[0]
                remaining = packet.bs_remaining_cycles.get(bs, 0.0)
                if remaining <= 1e-6:
                    queue.pop(0)
                    continue
                consumed = min(remaining, capacity)
                remaining -= consumed
                capacity -= consumed
                if remaining <= 1e-6:
                    queue.pop(0)
                    packet.bs_remaining_cycles.pop(bs, None)
                    if self._task_finished(packet):
                        self._mark_completed(packet)
                else:
                    packet.bs_remaining_cycles[bs] = remaining
                    break

    def _mark_completed(self, packet: TaskPacket) -> None:
        if packet.completed:
            return
        packet.completed = True
        device = packet.device_id
        self.latest_processed_generation_slot[device] = max(
            int(self.latest_processed_generation_slot[device]),
            packet.generation_slot,
        )
        self._remove_packet_references(packet)
        completion_time_s = (
            self.current_slot - packet.generation_slot + 1
        ) * self.config.slot_duration_s
        self.completed_task_latencies_s.append(float(completion_time_s))
        if self.current_slot <= packet.deadline_slot:
            self.completed_on_time += 1
        else:
            self.completed_late += 1

    def _expire_packets(self) -> None:
        deadline = self.current_slot
        expired = [
            packet
            for packet in self._active_packets()
            if packet.deadline_slot <= deadline
        ]
        for packet in expired:
            collection_incomplete = packet.remaining_collection_bits > 1e-6
            self._remove_packet_references(packet)
            self.dropped_deadline += 1
            if collection_incomplete:
                self.dropped_deadline_pending += 1
            else:
                self.dropped_deadline_admitted += 1

    def _update_exogenous_state(self) -> None:
        cfg = self.config
        load_noise = self.rng.normal(
            0.0,
            cfg.bs_load_noise_std,
            size=self.num_base_stations,
        )
        self.bs_load = np.clip(
            cfg.bs_load_correlation * self.bs_load
            + (1.0 - cfg.bs_load_correlation) * self.bs_load_mean
            + load_noise,
            cfg.bs_load_min,
            cfg.bs_load_max,
        )
        self.uplink_fading_power = self._sample_rician_fading_power(
            cfg.uplink_rician_k_factor,
            (self.num_uavs, self.num_devices),
        )
        self.uav_bs_fading_power = self._sample_rician_fading_power(
            cfg.uav_bs_rician_k_factor,
            (self.num_uavs, self.num_base_stations),
        )

    def _active_task_count(self) -> int:
        return len(self._active_packets())

    def _task_conservation_error(self) -> int:
        accounted = (
            self.completed_on_time
            + self.completed_late
            + self.dropped_deadline
            + self.dropped_superseded
            + self._active_task_count()
        )
        return int(self.generated_tasks - accounted)

    def _assert_task_conservation(self) -> None:
        self._assert_single_bs_workload()
        error = self._task_conservation_error()
        if error != 0:
            raise AssertionError(f"Task conservation violated by {error} packets.")

    def _assert_single_bs_workload(self) -> None:

        for packet in self._active_packets():
            owners = [
                bs for bs, cycles in packet.bs_remaining_cycles.items()
                if cycles > 1e-6
            ]
            if len(owners) > 1:
                raise AssertionError(
                    f"Task {packet.packet_id} has residual computation at multiple BSs."
                )

    def _path_loss_db(
        self,
        transmitter: np.ndarray,
        receiver: np.ndarray,
        carrier_frequency_hz: Optional[float] = None,
    ) -> float:
        cfg = self.config
        transmitter = np.asarray(transmitter, dtype=np.float64)
        receiver = np.asarray(receiver, dtype=np.float64)
        distance = max(float(np.linalg.norm(transmitter - receiver)), 1.0)
        horizontal = max(float(np.linalg.norm(transmitter[:2] - receiver[:2])), 1e-9)
        elevation = math.degrees(
            math.atan2(abs(transmitter[2] - receiver[2]), horizontal)
        )
        p_los = 1.0 / (1.0 + cfg.los_a * math.exp(-cfg.los_b * (elevation - cfg.los_a)))
        carrier = (
            cfg.carrier_frequency_hz
            if carrier_frequency_hz is None
            else float(carrier_frequency_hz)
        )
        free_space = 20.0 * math.log10(
            4.0 * math.pi * carrier * distance / 299_792_458.0
        )
        excess = p_los * cfg.los_loss_db + (1.0 - p_los) * cfg.nlos_loss_db
        return free_space + excess

    def _link_rate(
        self,
        transmitter: np.ndarray,
        receiver: np.ndarray,
        fading_power: float,
        bandwidth_hz: float,
        transmit_power_w: float,
        carrier_frequency_hz: Optional[float] = None,
        receiver_noise_figure_db: float = 0.0,
    ) -> float:
        path_loss = self._path_loss_db(
            transmitter,
            receiver,
            carrier_frequency_hz,
        )
        gain = 10.0 ** (-path_loss / 10.0) * max(float(fading_power), 0.0)
        noise_density = 10.0 ** ((self.config.noise_density_dbm_hz - 30.0) / 10.0)
        noise_factor = 10.0 ** (float(receiver_noise_figure_db) / 10.0)
        noise_power = noise_density * bandwidth_hz * noise_factor
        snr = transmit_power_w * gain / max(noise_power, 1e-30)
        return float(bandwidth_hz * math.log2(1.0 + max(snr, 0.0)))

    def _uplink_rate(
        self,
        uav_position: np.ndarray,
        device_position: np.ndarray,
        fading_power: float,
        bandwidth_hz: Optional[float] = None,
    ) -> float:
        device_3d = np.array([device_position[0], device_position[1], 0.0])
        return self._link_rate(
            device_3d,
            uav_position,
            fading_power,
            self.config.uplink_bandwidth_hz
            if bandwidth_hz is None
            else float(bandwidth_hz),
            self.config.device_transmit_power_w,
            receiver_noise_figure_db=self.config.uav_receiver_noise_figure_db,
        )

    def _uav_bs_rate(
        self,
        uav_position: np.ndarray,
        bs: int,
        fading_power: float,
        bandwidth_hz: Optional[float] = None,
        bs_position: Optional[np.ndarray] = None,
    ) -> float:
        if not 0 <= int(bs) < self.num_base_stations:
            raise IndexError("BS index is outside the configured profile.")
        bs = int(bs)
        if bs_position is None:
            bs_position = self.bs_positions[bs]
        bs_3d = np.array([bs_position[0], bs_position[1], self.bs_height_m[bs]])
        return self._link_rate(
            uav_position,
            bs_3d,
            fading_power,
            self.uav_bs_bandwidth_hz[bs]
            if bandwidth_hz is None
            else float(bandwidth_hz),
            self.config.uav_transmit_power_w,
            self.bs_carrier_frequency_hz[bs],
            self.bs_receiver_noise_figure_db[bs],
        )

    def _trajectory_rate_positions(
        self,
        start: np.ndarray,
        endpoint: np.ndarray,
        movement_time: float,
    ) -> np.ndarray:

        count = self.config.path_rate_samples
        times = (
            (np.arange(count, dtype=np.float64) + 0.5)
            * self.config.slot_duration_s
            / count
        )
        if movement_time <= 1e-12:
            fractions = np.ones(count, dtype=np.float64)
        else:
            fractions = np.minimum(times / movement_time, 1.0)
        start = np.asarray(start, dtype=np.float64)
        endpoint = np.asarray(endpoint, dtype=np.float64)
        return start[None, :] + fractions[:, None] * (endpoint - start)[None, :]

    def _path_average_uplink_rate(
        self,
        start: np.ndarray,
        endpoint: np.ndarray,
        movement_time: float,
        device_position: np.ndarray,
        fading_power: float,
        bandwidth_hz: Optional[float] = None,
    ) -> float:

        return self._uplink_rate(start, device_position, fading_power, bandwidth_hz)

    def _path_average_uav_bs_rate(
        self,
        start: np.ndarray,
        endpoint: np.ndarray,
        movement_time: float,
        bs: int,
        fading_power: float,
        bandwidth_hz: Optional[float] = None,
        bs_position: Optional[np.ndarray] = None,
    ) -> float:

        return self._uav_bs_rate(
            start, bs, fading_power, bandwidth_hz, bs_position=bs_position
        )

    @staticmethod
    def _horizontal_propulsion_power(horizontal_speed_mps: float) -> float:
        d0 = 0.6
        rho = 1.225
        solidity = 0.05
        rotor_area = 0.503
        tip_speed = 120.0
        induced_velocity = 4.3
        omega = 300.0
        radius = 0.4
        drag = 0.012
        correction = 0.1
        weight = 20.0
        p0 = (drag / 8.0) * rho * solidity * rotor_area * omega**3 * radius**3
        p1 = (1.0 + correction) * weight**1.5 / math.sqrt(2.0 * rho * rotor_area)
        speed = max(float(horizontal_speed_mps), 0.0)
        return float(
            p0 * (1.0 + 3.0 * speed**2 / tip_speed**2)
            + 0.5 * d0 * rho * solidity * rotor_area * speed**3
            + p1
            * math.sqrt(
                math.sqrt(1.0 + speed**4 / (4.0 * induced_velocity**4))
                - speed**2 / (2.0 * induced_velocity**2)
            )
        )

    def _propulsion_energy(
        self,
        start: np.ndarray,
        endpoint: np.ndarray,
        movement_time: float,
    ) -> float:
        delta = np.asarray(endpoint) - np.asarray(start)
        horizontal_distance = float(np.linalg.norm(delta[:2]))
        if movement_time <= 1e-12:
            movement_energy = 0.0
        else:
            horizontal_speed = horizontal_distance / movement_time
            movement_energy = (
                self._horizontal_propulsion_power(horizontal_speed) * movement_time
            )
        hover_time = max(self.config.slot_duration_s - movement_time, 0.0)
        hover_energy = self.hover_power_w * hover_time
        return float(movement_energy + hover_energy)


__all__ = ["MultiUAVMECConfig", "MultiUAVMECEnv", "TaskPacket"]
