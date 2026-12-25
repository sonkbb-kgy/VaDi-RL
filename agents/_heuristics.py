from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np

from env import MultiUAVMECEnv, TaskPacket


def _movement_options(env: MultiUAVMECEnv) -> Iterable[Tuple[int, int]]:
    yield env.HORIZONTAL_IDLE, 0
    for horizontal in (env.NORTH, env.SOUTH, env.EAST, env.WEST):
        for speed_index, speed in enumerate(env.config.move_speeds_mps):
            if speed > 1e-9:
                yield horizontal, speed_index


def _fifo_packets(env: MultiUAVMECEnv, uav: int) -> List[TaskPacket]:

    return sorted(
        (
            packet
            for packet in env.uav_buffers[uav]
            if packet.remaining_collection_bits <= 1e-6
            and packet.remaining_uav_bits > 1e-6
            and not packet.completed
        ),
        key=lambda packet: (packet.generation_slot, packet.packet_id),
    )


def _reposition_options(
    env: MultiUAVMECEnv,
    uav: int,
    target: np.ndarray,
) -> List[Tuple[float, int, int, np.ndarray, float]]:

    options = []
    for horizontal, speed_index in _movement_options(env):
        endpoint, movement_time, _, valid = env._movement_result(
            env.uav_positions[uav], horizontal, speed_index
        )
        if valid:
            options.append(
                (
                    float(np.linalg.norm(endpoint - target)),
                    horizontal,
                    speed_index,
                    endpoint,
                    movement_time,
                )
            )
    return sorted(options, key=lambda item: (item[0], item[2], item[1]))
