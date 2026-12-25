import numpy as np

from env import MultiUAVMECEnv
from ._heuristics import _fifo_packets, _reposition_options


FIXED_SPEEDS = (0.0, 10.0)


def choose_nearest_greedy_action(env: MultiUAVMECEnv) -> np.ndarray:
    joint = env.safe_joint_action()
    claimed: set[int] = set()
    for uav, position in enumerate(env.uav_positions[:, :2]):
        packets = _fifo_packets(env, uav)
        if packets:
            mode, device = env.OFFLOAD, packets[0].device_id
            bs = int(np.argmin(np.linalg.norm(env.bs_positions - position, axis=1)))
            target = env.bs_positions[bs]
        else:
            pending = [
                device for device, packet in enumerate(env.device_pending)
                if packet is not None and device not in claimed
            ]
            device = min(
                pending, key=lambda d: (np.linalg.norm(env.device_positions[d] - position), d),
                default=env.none_device,
            )
            bs = env.none_base_station
            if device == env.none_device:
                mode = env.WAIT
                target = np.array([env.config.area_width_m, env.config.area_height_m]) / 2
            else:
                mode = env.COLLECT
                target = env.device_positions[device]
                claimed.add(device)
        _, direction, speed, _, _ = _reposition_options(
            env, uav, np.array([*target, env.config.fixed_altitude_m]),
        )[0]
        joint[uav] = (direction, speed, mode, device, bs)
    return joint
