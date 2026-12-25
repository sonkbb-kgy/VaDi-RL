import argparse
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch

from run_experiment import MultiUAVMECEnv, build_agent, build_env_config, run_episode
from utils import write_csv, write_json


ROOT = Path(__file__).resolve().parent
SIZES = MappingProxyType({
    "scale_3_12": (3, 12),
    "scale_3_24": (3, 24),
    "scale_3_36": (3, 36),
    "scale_6_12": (6, 12),
    "scale_9_12": (9, 12),
})
TRAIN_SEEDS = tuple(range(20260861, 20260866))
TEST_SEEDS = tuple(range(20264031, 20264061))
METHOD = "masked_diffusion"
UAV_FIELDS = {
    "uav_positions", "uav_cumulative_energy", "uav_buffer_total",
    "uav_bs_fading_power", "uav_bs_rate",
}
DEVICE_FIELDS = {
    "device_positions", "device_pending_total_bits", "device_pending_remaining_bits",
    "device_collection_progress", "device_pending_slack", "device_aoi",
    "device_cycles_per_bit",
}
PAIR_FIELDS = {
    "uav_buffer_bits", "uav_head_bits", "uav_head_cycles", "uav_head_slack",
    "uplink_fading_power", "uplink_rate",
}


class FrozenPolicyView:

    def __init__(self, policy, source, target):
        self.policy = policy
        self.source = source
        self.target = target
        self.config = policy.config
        self.groups = np.arange(target.num_uavs).reshape(-1, source.num_uavs)
        self.devices_seen = np.zeros(target.num_devices, dtype=bool)
        self.policy.oracle = self

    @property
    def diagnostics(self):
        return self.policy.diagnostics

    def select_devices(self, fields):
        if self.target.num_devices == self.source.num_devices:
            return np.arange(self.source.num_devices)
        in_buffer = (fields["uav_head_slack"][self.group] > 0).any(axis=0)
        assigned = (fields["device_collection_owner"][:, self.group] > 0).any(axis=1)
        pending = fields["device_pending_remaining_bits"] > 0
        positions = fields["uav_positions"][self.group, :2]
        distance = np.square(
            positions[:, None, :] - fields["device_positions"][None, :, :]
        ).sum(axis=-1).min(axis=0)
        by_priority = np.lexsort((
            np.arange(self.target.num_devices), distance, -fields["device_aoi"],
            ~pending, ~(in_buffer | assigned),
        ))
        return np.sort(by_priority[: self.source.num_devices])

    def packet_view(self, table):
        if self.target.num_devices == self.source.num_devices:
            return table
        remap = np.full(self.target.num_devices, -1, dtype=np.int32)
        remap[self.devices] = np.arange(self.source.num_devices)
        result = np.zeros_like(table)
        for index, queue in enumerate(table):
            present = queue[queue[:, 0] > 0.5]
            device_ids = np.rint(present[:, 1] * (self.target.num_devices - 1)).astype(int)
            local_ids = remap[device_ids]
            keep = local_ids >= 0
            rows = present[keep]
            rows[:, 1] = local_ids[keep] / (self.source.num_devices - 1)
            result[index, :len(rows)] = rows
        return result

    def observation_view(self, fields):
        values = dict(fields)
        for name in UAV_FIELDS:
            values[name] = fields[name][self.group]
        for name in DEVICE_FIELDS:
            values[name] = fields[name][self.devices]
        for name in PAIR_FIELDS:
            values[name] = fields[name][np.ix_(self.group, self.devices)]
        owners = fields["device_collection_owner"][np.ix_(self.devices, self.group)]
        values["device_collection_owner"] = np.column_stack((owners, 1 - owners.sum(axis=1)))
        values["uav_packet_table"] = self.packet_view(fields["uav_packet_table"][self.group])
        values["bs_packet_table"] = self.packet_view(fields["bs_packet_table"])
        local = np.empty(self.source.observation_dim, dtype=np.float32)
        for name, (target, shape) in self.source.observation_layout.items():
            if values[name].shape != shape:
                raise ValueError(f"Invalid shape for {name}: {values[name].shape} != {shape}")
            local[target] = values[name].reshape(-1)
        return local

    def map_tokens(self, tokens):
        mapped = tokens.copy()
        service = tokens[:, self.source.POLICY_SERVICE]
        mapped[:, self.target.POLICY_SERVICE] = np.where(
            service < 0, -1, self.service_tokens[service]
        )
        return mapped

    def valid_policy_token_mask(self, observation, partial, uav, factor):
        full = self.joint_tokens.copy()
        full[self.group] = self.map_tokens(partial)
        mask = self.target.valid_policy_token_mask(self.observation, full, int(self.group[uav]), factor)
        return mask[self.service_tokens] if factor == self.target.POLICY_SERVICE else mask

    def decode_policy_action(self, encoded):
        full = self.joint_tokens.copy()
        full[self.group] = self.map_tokens(encoded)
        return self.target.decode_policy_action(full)

    def choose_action(self, observation, evaluation=False):
        if not evaluation:
            raise ValueError("The frozen view only supports evaluation.")
        self.observation = observation
        self.joint_tokens = self.target.safe_policy_action()
        fields = self.target.decode_observation(observation)
        offset = self.target.current_slot % len(self.groups)
        for group in np.roll(self.groups, -offset, axis=0):
            self.group = group
            self.devices = self.select_devices(fields)
            self.devices_seen[self.devices] = True
            self.service_tokens = np.concatenate((
                [0], 1 + self.devices,
                np.arange(1 + self.target.num_devices, self.target.policy_factor_cardinalities[1]),
            ))
            action = self.policy.choose_action(self.observation_view(fields), evaluation=True)
            self.joint_tokens = self.target.encode_policy_action(action)
        return action


def main():
    parser = argparse.ArgumentParser(description="Scalability evaluation of trained VaDi-RL policies.")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs" / "protocol.json")
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "scalability")
    parser.add_argument("--scenario", choices=SIZES, required=True)
    parser.add_argument("--train-seed", type=int, choices=TRAIN_SEEDS, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args()

    protocol = json.loads(args.protocol.resolve().read_text(encoding="utf-8"))
    uavs, devices = SIZES[args.scenario]
    protocol["scenarios"][args.scenario] = {"num_uavs": uavs, "num_devices": devices}
    horizon = int(protocol["training"]["horizon_slots"])
    tests = [int(s) for s in protocol["final_test"]["seeds"]]
    out = args.output_root.resolve() / args.scenario / f"seed_{args.train_seed}"
    out.mkdir(parents=True, exist_ok=True)
    source_dir = args.checkpoint_root.resolve() / f"seed_{args.train_seed}"
    checkpoint = source_dir / "checkpoints" / "best.pt"
    selection = json.loads((source_dir / "selected_checkpoint.json").read_text(encoding="utf-8"))
    device = "cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = MultiUAVMECEnv(build_env_config(protocol, "nominal", horizon, args.train_seed, method=METHOD))
    policy, _ = build_agent(source, protocol, METHOD, args.train_seed, device)
    policy.load(checkpoint)
    with checkpoint.open("rb") as model:
        digest = hashlib.file_digest(model, "sha256").hexdigest()
    write_json(out / "manifest.json", {
        "method": METHOD, "scenario": args.scenario, "num_uavs": uavs,
        "num_devices": devices, "training_seed": args.train_seed, "horizon_slots": horizon,
        "evaluation_seeds": list(tests), "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
        "source_size": [3, 12], "selected_training_episode": selection["training_episode"],
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "adapter": args.scenario != "scale_3_12",
    })

    rows = []
    for index, seed in enumerate(tests, 1):
        env = MultiUAVMECEnv(build_env_config(protocol, args.scenario, horizon, seed, method=METHOD))
        agent = policy if SIZES[args.scenario] == (3, 12) else FrozenPolicyView(policy, source, env)
        print(f"[TEST {index}/{len(tests)}] {args.scenario}/seed_{args.train_seed} evaluation_seed={seed}", flush=True)
        row = run_episode(
            env, seed, METHOD, agent, training=False, train_frequency=1,
            trace_path=out / "trajectories" / f"final_test_seed_{seed}.npz",
        )
        row["evaluation_seed"] = seed
        row["device_view_coverage_ratio"] = 1.0 if agent is policy else float(agent.devices_seen.mean())
        if row["projected_uav_action_rate"] != 0.0:
            raise RuntimeError(f"The target environment projected an action for test seed {seed}.")
        rows.append(row)
    write_csv(out / "final_test_episode_metrics.csv", rows)
    print(f"[DONE] {args.scenario}/seed_{args.train_seed} {len(rows)} test rollouts", flush=True)


if __name__ == "__main__":
    main()
