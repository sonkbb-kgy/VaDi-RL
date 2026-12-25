from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiffusionConfig:
    critic_learning_rate: float = 3.0e-4
    policy_learning_rate: float = 1.0e-4
    gamma: float = 0.997
    n_step: int = 20
    replay_capacity: int = 100_000
    batch_size: int = 64
    learning_starts: int = 500
    prioritized_replay_alpha: float = 0.99
    prioritized_replay_beta_start: float = 0.4
    prioritized_replay_beta_end: float = 1.0
    prioritized_replay_beta_steps: int = 5_000
    prioritized_replay_epsilon: float = 1.0e-6

    hidden_units: int = 256
    token_embedding_dim: int = 24
    uav_embedding_dim: int = 16
    time_embedding_dim: int = 16
    attention_heads: int = 4
    transformer_layers: int = 3
    diffusion_steps: int = 4
    elbo_schedule_weighting: bool = True
    on_policy_diffusion_learning: bool = True
    use_dynamic_feasibility_mask: bool = True
    diffusion_sampling_temperature: float = 1.0

    candidate_count: int = 8
    evaluation_candidate_count: int = 8
    target_candidate_count: int = 4
    policy_candidate_count: int = 8
    policy_batch_size: int = 32
    policy_update_interval: int = 8
    policy_learning_starts: int = 500
    old_policy_update_interval: int = 250
    target_update_tau: float = 0.005
    gradient_clip_norm: float = 10.0
    huber_beta: float = 1.0
    reward_scale: float = 0.01

    adaptive_pmd_temperature: bool = True
    pmd_temperature: float = 0.35
    pmd_target_kl: float = 1.0
    pmd_min_temperature: float = 0.05
    pmd_max_temperature: float = 10.0
    pmd_temperature_search_steps: int = 24
    policy_max_old_kl: float = 0.1
    enforce_policy_old_kl_rollback: bool = True
    policy_objective_tolerance: float = 1.0e-4
    replay_anchor_weight: float = 4.0
    replay_active_uav_weight: float = 4.0

    exploration_epsilon_start: float = 1.0
    exploration_epsilon_end: float = 0.1
    exploration_decay_steps: int = 12_000
    include_replay_action_in_pmd: bool = True
    use_double_q: bool = True
    seed: int = 20260861
    device: str = "auto"


class _SumTree:

    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        size = 1
        while size < self.capacity:
            size <<= 1
        self.tree_capacity = size
        self.tree = np.zeros(2 * size, dtype=np.float64)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def update(self, index: int, value: float) -> None:
        pos = int(index) + self.tree_capacity
        v = max(float(value), 0.0)
        delta = v - self.tree[pos]
        self.tree[pos] = v
        pos >>= 1
        while pos >= 1:
            self.tree[pos] += delta
            pos >>= 1

    def update_batch(self, indices: np.ndarray, values: np.ndarray) -> None:
        for idx, val in zip(indices.tolist(), values.tolist()):
            self.update(idx, val)

    def sample(self, targets: np.ndarray, valid_size: int) -> Tuple[np.ndarray, np.ndarray]:
        nodes = np.ones(len(targets), dtype=np.int64)
        rem = np.asarray(targets, dtype=np.float64).copy()
        tree = self.tree
        cap = self.tree_capacity
        while nodes[0] < cap:
            left = nodes << 1
            left_vals = tree[left]
            go_right = rem > left_vals
            rem = np.where(go_right, rem - left_vals, rem)
            nodes = np.where(go_right, left + 1, left)
        indices = np.clip(nodes - cap, 0, max(valid_size - 1, 0))
        leaf_vals = tree[indices + cap]
        return indices.astype(np.int64), leaf_vals


class JointReplayBuffer:

    def __init__(
        self,
        capacity: int,
        observation_dim: int,
        action_shape: Tuple[int, int],
        rng: np.random.Generator,
        alpha: float = 0.99,
    ) -> None:
        self.capacity = int(capacity)
        self.observation_dim = int(observation_dim)
        self.action_shape = tuple(int(v) for v in action_shape)
        self.num_uavs = self.action_shape[0]
        self.rng = rng
        self.alpha = float(alpha)
        self.position = 0
        self.size = 0

        self.states = np.zeros((self.capacity, self.observation_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity,) + self.action_shape, dtype=np.int64)
        self.objective_rewards = np.zeros(self.capacity, dtype=np.float32)
        self.projection_penalties = np.zeros(self.capacity, dtype=np.float32)
        self.energy_costs = np.zeros((self.capacity, self.num_uavs), dtype=np.float32)
        self.next_states = np.zeros_like(self.states)
        self.dones = np.zeros(self.capacity, dtype=np.float32)
        self.discounts = np.ones(self.capacity, dtype=np.float32)
        self.feasible = np.zeros(self.capacity, dtype=bool)
        self.priorities = np.ones(self.capacity, dtype=np.float32)
        self._max_priority = 1.0
        self._sum_tree = _SumTree(self.capacity)

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        objective_reward: float,
        projection_penalty: float,
        energy_cost: np.ndarray,
        next_state: np.ndarray,
        done: bool,
        discount: float,
        feasible: bool,
    ) -> None:
        idx = self.position
        self.states[idx] = state
        self.actions[idx] = action
        self.objective_rewards[idx] = float(objective_reward)
        self.projection_penalties[idx] = float(projection_penalty)
        self.energy_costs[idx] = energy_cost
        self.next_states[idx] = next_state
        self.dones[idx] = float(done)
        self.discounts[idx] = float(discount)
        self.feasible[idx] = bool(feasible)
        self.priorities[idx] = self._max_priority
        if self.alpha > 0.0:
            self._sum_tree.update(idx, max(self._max_priority, 1.0e-12) ** self.alpha)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, alpha: float, beta: float) -> Dict[str, np.ndarray]:
        batch_size = int(batch_size)
        if alpha > 0.0:
            total = self._sum_tree.total
            if total > 0.0 and math.isfinite(total):
                segment = total / batch_size
                offsets = self.rng.random(batch_size) * segment
                targets = np.arange(batch_size, dtype=np.float64) * segment + offsets
                indices, leaf_vals = self._sum_tree.sample(targets, self.size)
                probs = np.maximum(leaf_vals / total, 1.0e-12)
                weights = np.power(self.size * probs, -beta).astype(np.float32)
                weights /= max(float(np.max(weights)), 1.0e-12)
            else:
                indices = self.rng.choice(self.size, size=batch_size, replace=True)
                weights = np.ones(batch_size, dtype=np.float32)
        else:
            indices = self.rng.choice(self.size, size=batch_size, replace=False)
            weights = np.ones(batch_size, dtype=np.float32)
        return {
            "states": self.states[indices],
            "actions": self.actions[indices],
            "objective_rewards": self.objective_rewards[indices],
            "projection_penalties": self.projection_penalties[indices],
            "energy_costs": self.energy_costs[indices],
            "next_states": self.next_states[indices],
            "dones": self.dones[indices],
            "discounts": self.discounts[indices],
            "feasible": self.feasible[indices],
            "indices": indices.astype(np.int64),
            "importance_weights": weights,
        }

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        unique_idx, inverse = np.unique(indices, return_inverse=True)
        updated = np.full(unique_idx.shape, 1.0e-12, dtype=np.float32)
        np.maximum.at(updated, inverse.ravel(), priorities.ravel())
        self.priorities[unique_idx] = updated
        self._max_priority = max(self._max_priority, float(np.max(updated)))
        if self.alpha > 0.0:
            powered = np.power(np.maximum(updated.astype(np.float64), 1.0e-12), self.alpha)
            self._sum_tree.update_batch(unique_idx, powered)


class JointTokenTransformerBlock(nn.Module):

    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=heads,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(hidden)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.ReLU(),
            nn.Linear(hidden * 2, hidden),
        )
        self.feed_forward_norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(x, x, x, need_weights=False)
        latent = self.attention_norm(x + attended)
        return self.feed_forward_norm(latent + self.feed_forward(latent))


class StateConditionedDiscreteDiffusionPolicy(nn.Module):

    def __init__(
        self,
        observation_dim: int,
        num_uavs: int,
        factor_cardinalities: Sequence[int],
        factor_logit_biases: Sequence[np.ndarray],
        config: DiffusionConfig,
    ) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.num_uavs = int(num_uavs)
        self.factor_cardinalities = tuple(int(v) for v in factor_cardinalities)
        self.num_factors = len(self.factor_cardinalities)
        hidden = int(config.hidden_units)

        self.state_encoder = nn.Sequential(
            nn.Linear(self.observation_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.token_embeddings = nn.ModuleList(
            [
                nn.Embedding(card + 1, config.token_embedding_dim)
                for card in self.factor_cardinalities
            ]
        )
        self.uav_embedding = nn.Embedding(self.num_uavs, config.uav_embedding_dim)
        self.factor_embedding = nn.Embedding(self.num_factors, config.uav_embedding_dim)
        self.time_embedding = nn.Embedding(
            config.diffusion_steps + 1, config.time_embedding_dim
        )
        local_in_dim = (
            hidden
            + 2 * config.uav_embedding_dim
            + config.time_embedding_dim
            + config.token_embedding_dim
        )
        self.local_projection = nn.Sequential(
            nn.Linear(local_in_dim, hidden),
            nn.ReLU(),
        )
        self.transformer_blocks = nn.ModuleList(
            [
                JointTokenTransformerBlock(hidden, config.attention_heads)
                for _ in range(config.transformer_layers)
            ]
        )
        self.output_heads = nn.ModuleList()
        for factor, card in enumerate(self.factor_cardinalities):
            head = nn.Linear(hidden, card)
            nn.init.normal_(head.weight, mean=0.0, std=1.0e-3)
            with torch.no_grad():
                head.bias.copy_(
                    torch.as_tensor(factor_logit_biases[factor], dtype=torch.float32)
                )
            self.output_heads.append(head)

        uav_ids = torch.arange(self.num_uavs, dtype=torch.long).view(1, self.num_uavs, 1)
        factor_ids = torch.arange(self.num_factors, dtype=torch.long).view(
            1, 1, self.num_factors
        )
        self.register_buffer("uav_ids", uav_ids.expand(1, self.num_uavs, self.num_factors).clone())
        self.register_buffer(
            "factor_ids", factor_ids.expand(1, self.num_uavs, self.num_factors).clone()
        )

    def forward(
        self,
        states: torch.Tensor,
        noisy_actions: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        batch_size = states.shape[0]
        state_latent = self.state_encoder(states)
        state_latent = state_latent[:, None, None, :].expand(
            batch_size, self.num_uavs, self.num_factors, -1
        )
        token_latent = torch.stack(
            [
                emb(noisy_actions[:, :, factor])
                for factor, emb in enumerate(self.token_embeddings)
            ],
            dim=2,
        )
        uav_latent = self.uav_embedding(self.uav_ids).expand(batch_size, -1, -1, -1)
        factor_latent = self.factor_embedding(self.factor_ids).expand(
            batch_size, -1, -1, -1
        )
        time_latent = self.time_embedding(timesteps)[:, None, None, :].expand(
            batch_size, self.num_uavs, self.num_factors, -1
        )
        latent = self.local_projection(
            torch.cat(
                (state_latent, uav_latent, factor_latent, time_latent, token_latent),
                dim=-1,
            )
        )
        latent = latent.reshape(batch_size, self.num_uavs * self.num_factors, -1)
        for block in self.transformer_blocks:
            latent = block(latent)
        latent = latent.reshape(batch_size, self.num_uavs, self.num_factors, -1)
        return tuple(
            head(latent[:, :, factor, :])
            for factor, head in enumerate(self.output_heads)
        )


class CentralizedJointActionCritic(nn.Module):

    def __init__(
        self,
        observation_dim: int,
        num_uavs: int,
        factor_cardinalities: Sequence[int],
        config: DiffusionConfig,
    ) -> None:
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.num_uavs = int(num_uavs)
        self.factor_cardinalities = tuple(int(v) for v in factor_cardinalities)
        self.num_factors = len(self.factor_cardinalities)
        hidden = int(config.hidden_units)

        self.state_encoder = nn.Sequential(
            nn.Linear(self.observation_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.token_embeddings = nn.ModuleList(
            [
                nn.Embedding(card, config.token_embedding_dim)
                for card in self.factor_cardinalities
            ]
        )
        self.uav_embedding = nn.Embedding(self.num_uavs, config.uav_embedding_dim)
        self.factor_embedding = nn.Embedding(self.num_factors, config.uav_embedding_dim)
        local_in_dim = hidden + 2 * config.uav_embedding_dim + config.token_embedding_dim
        self.local_projection = nn.Sequential(
            nn.Linear(local_in_dim, hidden),
            nn.ReLU(),
        )
        self.transformer_blocks = nn.ModuleList(
            [
                JointTokenTransformerBlock(hidden, config.attention_heads)
                for _ in range(config.transformer_layers)
            ]
        )
        self.joint_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

        uav_ids = torch.arange(self.num_uavs, dtype=torch.long).view(1, self.num_uavs, 1)
        factor_ids = torch.arange(self.num_factors, dtype=torch.long).view(
            1, 1, self.num_factors
        )
        self.register_buffer("uav_ids", uav_ids.expand(1, self.num_uavs, self.num_factors).clone())
        self.register_buffer(
            "factor_ids", factor_ids.expand(1, self.num_uavs, self.num_factors).clone()
        )

    def forward(
        self, states: torch.Tensor, joint_actions: torch.Tensor
    ) -> torch.Tensor:
        batch_size = states.shape[0]
        state_latent = self.state_encoder(states)
        token_latent = torch.stack(
            [
                emb(joint_actions[:, :, factor])
                for factor, emb in enumerate(self.token_embeddings)
            ],
            dim=2,
        )
        uav_latent = self.uav_embedding(self.uav_ids).expand(batch_size, -1, -1, -1)
        factor_latent = self.factor_embedding(self.factor_ids).expand(
            batch_size, -1, -1, -1
        )
        token_state = state_latent[:, None, None, :].expand(
            batch_size, self.num_uavs, self.num_factors, -1
        )
        local = self.local_projection(
            torch.cat((token_state, uav_latent, factor_latent, token_latent), dim=-1)
        )
        local = local.reshape(batch_size, self.num_uavs * self.num_factors, -1)
        for block in self.transformer_blocks:
            local = block(local)
        joint_latent = torch.cat(
            (state_latent, local.mean(dim=1), local.amax(dim=1)), dim=-1
        )
        return self.joint_head(joint_latent).squeeze(-1)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


class DiffusionAgent:

    on_policy: bool = False
    uses_replay_warmup: bool = True

    def __init__(
        self, feasibility_oracle: Any, config: Optional[DiffusionConfig] = None
    ) -> None:
        self.oracle = feasibility_oracle
        self.config = config or DiffusionConfig()
        self.device = resolve_device(self.config.device)

        self.observation_dim = int(self.oracle.observation_dim)
        self.num_uavs = int(self.oracle.num_uavs)
        self.factor_cardinalities = tuple(
            int(v) for v in self.oracle.policy_factor_cardinalities
        )
        self.factor_logit_biases = tuple(
            np.asarray(v, dtype=np.float32) for v in self.oracle.policy_logit_biases
        )
        self.num_factors = len(self.factor_cardinalities)
        self.action_shape = (self.num_uavs, self.num_factors)
        self.mask_tokens = np.asarray(self.factor_cardinalities, dtype=np.int64)

        self.rng = np.random.default_rng(self.config.seed)
        torch.manual_seed(self.config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.config.seed)

        self.policy = StateConditionedDiscreteDiffusionPolicy(
            self.observation_dim,
            self.num_uavs,
            self.factor_cardinalities,
            self.factor_logit_biases,
            self.config,
        ).to(self.device)
        self.old_policy = copy.deepcopy(self.policy).to(self.device)
        self.old_policy.eval()
        for p in self.old_policy.parameters():
            p.requires_grad_(False)

        self.online_critic = CentralizedJointActionCritic(
            self.observation_dim,
            self.num_uavs,
            self.factor_cardinalities,
            self.config,
        ).to(self.device)
        self.online_critic_2 = CentralizedJointActionCritic(
            self.observation_dim,
            self.num_uavs,
            self.factor_cardinalities,
            self.config,
        ).to(self.device)
        self.target_critic = copy.deepcopy(self.online_critic).to(self.device)
        self.target_critic_2 = copy.deepcopy(self.online_critic_2).to(self.device)
        for net in (self.target_critic, self.target_critic_2):
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)

        critic_params = list(self.online_critic.parameters())
        if self.config.use_double_q:
            critic_params += list(self.online_critic_2.parameters())
        self.critic_optimizer = torch.optim.Adam(
            critic_params, lr=self.config.critic_learning_rate
        )
        self.policy_optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=self.config.policy_learning_rate
        )

        self.replay = JointReplayBuffer(
            self.config.replay_capacity,
            self.observation_dim,
            self.action_shape,
            self.rng,
            alpha=self.config.prioritized_replay_alpha,
        )
        self._n_step_queue = []
        self.current_energy_dual = np.zeros(self.num_uavs, dtype=np.float32)

        self.environment_steps = 0
        self.learning_steps = 0
        self.candidate_proposals = 0
        self.policy_update_rollbacks = 0
        self.exploration_actions = 0
        self.feasibility_mask_queries = 0
        self.feasibility_mask_total_tokens = 0
        self.feasibility_mask_pruned_tokens = 0
        self.last_action_diagnostics: Dict[str, Any] = {"source": "uninitialized"}

    def trainable_parameter_count(self) -> int:
        nets = [self.policy, self.online_critic]
        if self.config.use_double_q:
            nets.append(self.online_critic_2)
        return sum(p.numel() for net in nets for p in net.parameters() if p.requires_grad)

    @property
    def exploration_epsilon(self) -> float:
        post_warmup = max(self.environment_steps - self.config.learning_starts, 0)
        progress = min(post_warmup / max(self.config.exploration_decay_steps, 1), 1.0)
        return float(
            self.config.exploration_epsilon_start
            + progress
            * (self.config.exploration_epsilon_end - self.config.exploration_epsilon_start)
        )

    @property
    def prioritized_replay_beta(self) -> float:
        progress = min(
            self.learning_steps / max(self.config.prioritized_replay_beta_steps, 1),
            1.0,
        )
        return float(
            self.config.prioritized_replay_beta_start
            + progress
            * (
                self.config.prioritized_replay_beta_end
                - self.config.prioritized_replay_beta_start
            )
        )

    @property
    def diagnostics(self) -> Dict[str, float]:
        post_warmup = max(self.environment_steps - self.config.learning_starts, 0)
        return {
            "environment_steps": float(self.environment_steps),
            "learning_steps": float(self.learning_steps),
            "candidate_proposals": float(self.candidate_proposals),
            "policy_rollback_count": float(self.policy_update_rollbacks),
            "exploration_epsilon": self.exploration_epsilon,
            "post_warmup_exploration_fraction": float(
                self.exploration_actions / max(post_warmup, 1)
            ),
            "exploration_actions": float(self.exploration_actions),
            "feasibility_mask_queries": float(self.feasibility_mask_queries),
            "feasibility_mask_pruning_rate": float(
                self.feasibility_mask_pruned_tokens
                / max(self.feasibility_mask_total_tokens, 1)
            ),
            "feasibility_mask_total_tokens": float(self.feasibility_mask_total_tokens),
            "feasibility_mask_pruned_tokens": float(self.feasibility_mask_pruned_tokens),
        }

    def set_energy_dual(self, energy_dual: np.ndarray) -> None:
        self.current_energy_dual = np.asarray(energy_dual, dtype=np.float32).copy()

    @staticmethod
    def _softmax(values: np.ndarray, temperature: float) -> np.ndarray:
        scaled = np.asarray(values, dtype=np.float64) / max(float(temperature), 1e-8)
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=60.0, neginf=-60.0)
        scaled -= np.max(scaled)
        probs = np.exp(np.clip(scaled, -60.0, 60.0))
        total = float(np.sum(probs))
        if not math.isfinite(total) or total <= 0.0:
            return np.full(scaled.shape, 1.0 / max(scaled.size, 1))
        return probs / total

    def _pmd_temperature_for_values(self, values: np.ndarray) -> float:
        if not self.config.adaptive_pmd_temperature or values.size <= 1:
            return float(self.config.pmd_temperature)
        values = np.asarray(values, dtype=np.float64)
        std = float(np.std(values))
        if std < 1e-8:
            return float(self.config.pmd_max_temperature)
        standardized = (values - float(np.mean(values))) / std
        target = min(float(self.config.pmd_target_kl), float(math.log(values.size)))

        def kl_stat(temp: float) -> float:
            p = self._softmax(standardized, temp)
            return float(np.sum(p * np.log(np.maximum(p * values.size, 1e-12))))

        low = float(self.config.pmd_min_temperature)
        high = float(self.config.pmd_max_temperature)
        if kl_stat(low) <= target:
            return low
        if kl_stat(high) >= target:
            return high
        for _ in range(self.config.pmd_temperature_search_steps):
            mid = 0.5 * (low + high)
            if kl_stat(mid) > target:
                low = mid
            else:
                high = mid
        return high

    def _deterministic_generator(
        self, observation: np.ndarray, namespace: bytes
    ) -> np.random.Generator:
        digest = hashlib.blake2b(
            namespace
            + observation.astype(np.float32, copy=False).tobytes()
            + int(self.config.seed).to_bytes(8, "little", signed=True),
            digest_size=8,
        ).digest()
        return np.random.default_rng(int.from_bytes(digest, "little", signed=False))

    def _reverse_token_probabilities(
        self,
        logits: np.ndarray,
        observation: np.ndarray,
        partial_action: np.ndarray,
        uav: int,
        factor: int,
    ) -> np.ndarray:
        probs = self._softmax(logits, self.config.diffusion_sampling_temperature)
        if not self.config.use_dynamic_feasibility_mask:
            return probs
        partial = np.asarray(partial_action, dtype=np.int32).copy()
        for f, mask_tok in enumerate(self.mask_tokens):
            partial[:, f][partial[:, f] == mask_tok] = -1
        valid = np.asarray(
            self.oracle.valid_policy_token_mask(observation, partial, uav, factor),
            dtype=bool,
        )
        self.feasibility_mask_queries += 1
        self.feasibility_mask_total_tokens += int(valid.size)
        self.feasibility_mask_pruned_tokens += int(valid.size - np.count_nonzero(valid))
        masked = probs * valid
        normalizer = float(np.sum(masked))
        if normalizer <= 0.0 or not math.isfinite(normalizer):
            valid_f = valid.astype(np.float64)
            return valid_f / max(float(np.sum(valid_f)), 1.0)
        return masked / normalizer

    @torch.inference_mode()
    def _sample_joint_candidates_batch(
        self,
        states: np.ndarray,
        count: int,
        policy_model: StateConditionedDiscreteDiffusionPolicy,
        generator: Optional[np.random.Generator] = None,
        track_diagnostics: bool = True,
        return_training_pairs: bool = False,
        use_vectorized_unmasked: bool = True,
    ) -> Any:
        states = np.asarray(states, dtype=np.float32)
        batch_size = len(states)
        count = max(int(count), 1)
        gen = self.rng if generator is None else generator
        repeated_states = np.repeat(states, count, axis=0)
        rows = len(repeated_states)

        noisy = np.broadcast_to(
            self.mask_tokens[None, None, :], (rows,) + self.action_shape
        ).copy()

        training_timesteps = None
        training_noisy = None
        if return_training_pairs:
            training_timesteps = gen.integers(
                1, self.config.diffusion_steps + 1, size=rows, dtype=np.int64
            )
            training_noisy = np.empty_like(noisy)

        states_t = torch.from_numpy(repeated_states).to(self.device)
        was_training = policy_model.training
        policy_model.eval()
        try:
            for timestep in range(self.config.diffusion_steps, 0, -1):
                if return_training_pairs:
                    sel = np.flatnonzero(training_timesteps == timestep)
                    if sel.size:
                        training_noisy[sel] = noisy[sel]

                noisy_t = torch.from_numpy(noisy).to(self.device)
                times_t = torch.full((rows,), timestep, dtype=torch.long, device=self.device)
                logits_by_factor = tuple(
                    t.cpu().numpy() for t in policy_model(states_t, noisy_t, times_t)
                )
                unmask_prob = 1.0 / float(timestep)

                if not self.config.use_dynamic_feasibility_mask and use_vectorized_unmasked:
                    for factor, card in enumerate(self.factor_cardinalities):
                        is_masked = noisy[:, :, factor] == self.mask_tokens[factor]
                        if timestep > 1:
                            to_unmask = is_masked & (gen.random((rows, self.num_uavs)) < unmask_prob)
                        else:
                            to_unmask = is_masked
                        positions = np.argwhere(to_unmask)
                        if positions.size == 0:
                            continue
                        sub_logits = logits_by_factor[factor][positions[:, 0], positions[:, 1], :card]
                        sub_logits = sub_logits / max(float(self.config.diffusion_sampling_temperature), 1e-8)
                        sub_logits -= np.max(sub_logits, axis=-1, keepdims=True)
                        probs = np.exp(np.clip(sub_logits, -60.0, 60.0))
                        probs /= np.sum(probs, axis=-1, keepdims=True)
                        cdf = np.cumsum(probs, axis=-1)
                        u = gen.random(len(positions))[:, None]
                        sampled = np.clip((u > cdf).sum(axis=-1), 0, card - 1)
                        noisy[positions[:, 0], positions[:, 1], factor] = sampled
                else:
                    for factor, card in enumerate(self.factor_cardinalities):
                        masked_pos = np.argwhere(
                            noisy[:, :, factor] == self.mask_tokens[factor]
                        )
                        for row, uav in masked_pos:
                            if timestep > 1 and gen.random() >= unmask_prob:
                                continue
                            probs = self._reverse_token_probabilities(
                                logits_by_factor[factor][row, uav, :card],
                                repeated_states[row],
                                noisy[row],
                                int(uav),
                                factor,
                            )
                            noisy[row, uav, factor] = int(gen.choice(card, p=probs))
        finally:
            if was_training:
                policy_model.train()

        if track_diagnostics:
            self.candidate_proposals += rows

        candidates = noisy.reshape((batch_size, count) + self.action_shape)
        if not return_training_pairs:
            return candidates
        supervised = training_noisy == self.mask_tokens[None, None, :]
        return (
            candidates,
            training_noisy.reshape((batch_size, count) + self.action_shape),
            supervised.reshape((batch_size, count) + self.action_shape),
            training_timesteps.reshape(batch_size, count),
        )

    @torch.inference_mode()
    def _conservative_critic_values(
        self,
        critic_1: CentralizedJointActionCritic,
        critic_2: CentralizedJointActionCritic,
        states: np.ndarray,
        actions: np.ndarray,
    ) -> np.ndarray:
        s_t = torch.from_numpy(np.asarray(states, dtype=np.float32)).to(self.device)
        a_t = torch.from_numpy(np.asarray(actions, dtype=np.int64)).to(self.device)
        q1 = critic_1(s_t, a_t)
        if not self.config.use_double_q:
            return q1.cpu().numpy().astype(np.float32)
        q2 = critic_2(s_t, a_t)
        return torch.minimum(q1, q2).cpu().numpy().astype(np.float32)

    def sample_warmup_action(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        encoded = self._sample_joint_candidates_batch(obs[None, :], 1, self.policy)[0, 0]
        self.environment_steps += 1
        return self.oracle.decode_policy_action(encoded.astype(np.int32))

    def choose_action(
        self, observation: np.ndarray, evaluation: bool = False
    ) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        explore = bool(not evaluation and self.rng.random() < self.exploration_epsilon)
        count = (
            int(self.config.evaluation_candidate_count)
            if evaluation
            else int(self.config.candidate_count)
        )
        if explore:
            candidates = self._sample_joint_candidates_batch(
                obs[None, :], count, self.policy
            )[0]
            action = candidates[int(self.rng.integers(len(candidates)))].copy()
            self.exploration_actions += 1
            self.last_action_diagnostics = {"source": "exploration"}
        else:
            gen = (
                self._deterministic_generator(obs, namespace=b"diffusion-evaluation")
                if evaluation
                else None
            )
            candidates = self._sample_joint_candidates_batch(
                obs[None, :],
                count,
                self.policy,
                generator=gen,
                track_diagnostics=not evaluation,
                use_vectorized_unmasked=not evaluation,
            )[0]
            states = np.repeat(obs[None, :], len(candidates), axis=0)
            q_values = self._conservative_critic_values(
                self.online_critic, self.online_critic_2, states, candidates
            )
            selected = int(np.argmax(q_values))
            action = candidates[selected].copy()
            self.last_action_diagnostics = {
                "source": "diffusion",
                "selected_q": float(q_values[selected]),
            }

        if not evaluation:
            self.environment_steps += 1
        return self.oracle.decode_policy_action(action.astype(np.int32))

    def store_transition(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        feasible: bool = True,
        objective_reward: Optional[float] = None,
        projection_penalty: float = 0.0,
        energy_cost: Optional[np.ndarray] = None,
    ) -> None:
        del reward
        encoded_action = self.oracle.encode_policy_action(action).astype(np.int64)
        obj_r = float(0.0 if objective_reward is None else objective_reward)
        e_cost = (
            np.zeros(self.num_uavs, dtype=np.float32)
            if energy_cost is None
            else np.asarray(energy_cost, dtype=np.float32)
        )
        self._n_step_queue.append(
            (
                np.asarray(state, dtype=np.float32).copy(),
                encoded_action.copy(),
                obj_r,
                float(projection_penalty),
                e_cost.copy(),
                np.asarray(next_state, dtype=np.float32).copy(),
                bool(done),
                bool(feasible),
            )
        )
        if done:
            while self._n_step_queue:
                self._emit_n_step_transition()
        elif len(self._n_step_queue) >= self.config.n_step:
            self._emit_n_step_transition()

    def _emit_n_step_transition(self) -> None:
        if not self._n_step_queue:
            return
        obj_r = 0.0
        proj_p = 0.0
        e_cost = np.zeros(self.num_uavs, dtype=np.float32)
        steps = 0
        final_next_state = self._n_step_queue[0][5]
        final_done = False
        for item in self._n_step_queue[: self.config.n_step]:
            disc = self.config.gamma ** steps
            obj_r += disc * item[2]
            proj_p += disc * item[3]
            e_cost += disc * item[4]
            steps += 1
            final_next_state = item[5]
            final_done = item[6]
            if final_done:
                break
        first = self._n_step_queue.pop(0)
        self.replay.add(
            state=first[0],
            action=first[1],
            objective_reward=obj_r,
            projection_penalty=proj_p,
            energy_cost=e_cost,
            next_state=final_next_state,
            done=final_done,
            discount=self.config.gamma ** steps,
            feasible=first[7],
        )

    def _double_q_targets(self, batch: Dict[str, np.ndarray]) -> np.ndarray:
        batch_size = len(batch["next_states"])
        candidates = self._sample_joint_candidates_batch(
            batch["next_states"], self.config.target_candidate_count, self.policy
        )
        count = candidates.shape[1]
        flat_states = np.repeat(batch["next_states"], count, axis=0)
        flat_actions = candidates.reshape((-1,) + self.action_shape)
        sel_q = self._conservative_critic_values(
            self.online_critic, self.online_critic_2, flat_states, flat_actions
        ).reshape(batch_size, count)
        selected = np.argmax(sel_q, axis=1)
        selected_actions = candidates[np.arange(batch_size), selected]
        target_q = self._conservative_critic_values(
            self.target_critic,
            self.target_critic_2,
            batch["next_states"],
            selected_actions,
        )
        return (
            batch["rewards"]
            + batch["discounts"] * (1.0 - batch["dones"]) * target_q
        ).astype(np.float32)

    def _train_critic(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        targets: np.ndarray,
        importance_weights: np.ndarray,
    ) -> Tuple[Dict[str, float], np.ndarray]:
        self.online_critic.train()
        self.online_critic_2.train()

        s_t = torch.from_numpy(states).to(self.device)
        a_t = torch.from_numpy(actions).to(self.device)
        y_t = torch.from_numpy(targets).to(self.device)
        w_t = torch.from_numpy(importance_weights).to(self.device)
        w_sum = torch.clamp(w_t.sum(), min=1.0e-8)

        pred_1 = self.online_critic(s_t, a_t)
        loss_1 = (
            w_t * F.smooth_l1_loss(pred_1, y_t, beta=self.config.huber_beta, reduction="none")
        ).sum() / w_sum

        if self.config.use_double_q:
            pred_2 = self.online_critic_2(s_t, a_t)
            loss_2 = (
                w_t * F.smooth_l1_loss(pred_2, y_t, beta=self.config.huber_beta, reduction="none")
            ).sum() / w_sum
            loss = loss_1 + loss_2
            params = list(self.online_critic.parameters()) + list(
                self.online_critic_2.parameters()
            )
        else:
            pred_2 = None
            loss_2 = None
            loss = loss_1
            params = list(self.online_critic.parameters())

        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, self.config.gradient_clip_norm)
        self.critic_optimizer.step()

        err_1 = (y_t - pred_1).detach().cpu().numpy()
        if self.config.use_double_q and pred_2 is not None and loss_2 is not None:
            err_2 = (y_t - pred_2).detach().cpu().numpy()
            priority_errors = np.where(np.abs(err_1) >= np.abs(err_2), err_1, err_2)
            reported_loss = 0.5 * (float(loss_1.item()) + float(loss_2.item()))
            disagreement = float(torch.mean(torch.abs(pred_1 - pred_2)).item())
            loss_2_val = float(loss_2.item())
        else:
            priority_errors = err_1
            reported_loss = float(loss_1.item())
            disagreement = float("nan")
            loss_2_val = float("nan")

        return (
            {
                "critic_loss": reported_loss,
                "critic_loss_q1": float(loss_1.item()),
                "critic_loss_q2": loss_2_val,
                "critic_q_disagreement": disagreement,
            },
            priority_errors,
        )

    def _corrupt_actions(
        self, clean_actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(clean_actions)
        timesteps = self.rng.integers(
            1, self.config.diffusion_steps + 1, size=n, dtype=np.int64
        )
        probs = timesteps.astype(np.float64) / self.config.diffusion_steps
        supervised = self.rng.random(clean_actions.shape) < probs[:, None, None]
        noisy = clean_actions.copy()
        for factor, mask_tok in enumerate(self.mask_tokens):
            noisy[:, :, factor][supervised[:, :, factor]] = int(mask_tok)
        return noisy, supervised, timesteps

    def _weighted_denoising_loss(
        self,
        model: StateConditionedDiscreteDiffusionPolicy,
        states_t: torch.Tensor,
        noisy_t: torch.Tensor,
        times_t: torch.Tensor,
        clean_t: torch.Tensor,
        supervised_t: torch.Tensor,
        weights_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        logits = model(states_t, noisy_t, times_t)
        per_uav_loss = torch.zeros_like(weights_t)
        supervised_count = torch.zeros_like(weights_t)
        for factor, factor_logits in enumerate(logits):
            b, u, c = factor_logits.shape
            ce = F.cross_entropy(
                factor_logits.reshape(b * u, c),
                clean_t[:, :, factor].reshape(b * u),
                reduction="none",
            ).reshape(b, u)
            f_mask = supervised_t[:, :, factor]
            per_uav_loss = per_uav_loss + ce * f_mask
            supervised_count = supervised_count + f_mask

        if self.config.elbo_schedule_weighting:
            schedule_w = 1.0 / torch.clamp(times_t.float(), min=1.0)
            per_uav_loss = per_uav_loss * schedule_w[:, None]
        else:
            per_uav_loss = per_uav_loss / torch.clamp(supervised_count, min=1.0)

        active_w = weights_t * (supervised_count > 0.0).float()
        loss = (active_w * per_uav_loss).sum() / torch.clamp(active_w.sum(), min=1.0e-8)
        return loss, logits

    @staticmethod
    def _weighted_forward_kl(
        ref_logits: Tuple[torch.Tensor, ...],
        cur_logits: Tuple[torch.Tensor, ...],
        supervised_t: torch.Tensor,
        weights_t: torch.Tensor,
    ) -> torch.Tensor:
        total = torch.tensor(0.0, device=weights_t.device)
        norm = torch.tensor(0.0, device=weights_t.device)
        for factor, (ref, cur) in enumerate(zip(ref_logits, cur_logits)):
            ref_lp = F.log_softmax(ref, dim=-1)
            ref_p = ref_lp.exp()
            cur_lp = F.log_softmax(cur, dim=-1)
            kl = (ref_p * (ref_lp - cur_lp)).sum(dim=-1)
            fw = weights_t * supervised_t[:, :, factor]
            total = total + (fw * kl).sum()
            norm = norm + fw.sum()
        return total / torch.clamp(norm, min=1.0e-8)

    def _policy_update(
        self, states: np.ndarray, replay_actions: np.ndarray
    ) -> Dict[str, float]:
        batch_size = len(states)
        replay_support = int(self.config.include_replay_action_in_pmd)
        generated_count = max(self.config.policy_candidate_count - replay_support, 1)

        if self.config.on_policy_diffusion_learning:
            (
                generated,
                gen_noisy,
                gen_sup,
                gen_times,
            ) = self._sample_joint_candidates_batch(
                states,
                generated_count,
                self.old_policy,
                return_training_pairs=True,
            )
        else:
            generated = self._sample_joint_candidates_batch(
                states, generated_count, self.old_policy
            )
            gen_noisy = gen_sup = gen_times = None

        parts = []
        if replay_support:
            parts.append(replay_actions[:, None, :, :])
        parts.append(generated)
        candidates = np.concatenate(parts, axis=1)
        cand_count = candidates.shape[1]

        flat_states = np.repeat(states, cand_count, axis=0)
        flat_actions = candidates.reshape((-1,) + self.action_shape)
        target_q = self._conservative_critic_values(
            self.target_critic, self.target_critic_2, flat_states, flat_actions
        ).reshape(batch_size, cand_count)

        pmd_temps = np.asarray(
            [self._pmd_temperature_for_values(row) for row in target_q], dtype=np.float64
        )
        pmd_weights_list = []
        for row, temp in zip(target_q, pmd_temps):
            std = float(np.std(row))
            norm_row = (row - float(np.mean(row))) / std if std >= 1e-8 else np.zeros_like(row)
            pmd_weights_list.append(self._softmax(norm_row, temp) * cand_count)
        pmd_weights = np.stack(pmd_weights_list).astype(np.float32)

        uav_weights = np.repeat(pmd_weights.reshape(-1, 1), self.num_uavs, axis=1)
        replay_active_fraction = 0.0
        if replay_support and self.config.replay_anchor_weight > 1.0:
            candidate_weights = uav_weights.reshape(batch_size, cand_count, self.num_uavs)
            candidate_weights[:, 0, :] *= float(self.config.replay_anchor_weight)
            uav_weights = candidate_weights.reshape(-1, self.num_uavs)
        if replay_support and self.config.replay_active_uav_weight > 1.0:
            candidate_weights = uav_weights.reshape(batch_size, cand_count, self.num_uavs)
            active_uavs = (
                self.oracle.policy_action_modes(replay_actions) != self.oracle.WAIT
            )
            candidate_weights[:, 0, :] *= np.where(
                active_uavs,
                float(self.config.replay_active_uav_weight),
                1.0,
            )
            uav_weights = candidate_weights.reshape(-1, self.num_uavs)
            replay_active_fraction = float(np.mean(active_uavs))
        uav_weights /= max(float(np.mean(uav_weights)), 1.0e-8)

        noisy, supervised, timesteps = self._corrupt_actions(flat_actions)
        if gen_noisy is not None:
            gen_indices = (
                np.arange(batch_size, dtype=np.int64)[:, None] * cand_count
                + replay_support
                + np.arange(generated_count, dtype=np.int64)[None, :]
            ).reshape(-1)
            noisy[gen_indices] = gen_noisy.reshape((-1,) + self.action_shape)
            supervised[gen_indices] = gen_sup.reshape((-1,) + self.action_shape)
            timesteps[gen_indices] = gen_times.reshape(-1)

        states_t = torch.from_numpy(flat_states).to(self.device)
        noisy_t = torch.from_numpy(noisy).to(self.device)
        times_t = torch.from_numpy(timesteps).to(self.device)
        clean_t = torch.from_numpy(flat_actions).to(self.device)
        sup_t = torch.from_numpy(supervised.astype(np.float32)).to(self.device)
        w_t = torch.from_numpy(uav_weights).to(self.device)

        with torch.no_grad():
            self.policy.eval()
            obj_before, logits_before = self._weighted_denoising_loss(
                self.policy, states_t, noisy_t, times_t, clean_t, sup_t, w_t
            )
            _, old_logits = self._weighted_denoising_loss(
                self.old_policy, states_t, noisy_t, times_t, clean_t, sup_t, w_t
            )
            kl_before = self._weighted_forward_kl(old_logits, logits_before, sup_t, w_t)

        policy_snap = copy.deepcopy(self.policy.state_dict())
        opt_snap = copy.deepcopy(self.policy_optimizer.state_dict())

        self.policy.train()
        obj, _ = self._weighted_denoising_loss(
            self.policy, states_t, noisy_t, times_t, clean_t, sup_t, w_t
        )
        self.policy_optimizer.zero_grad(set_to_none=True)
        obj.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.gradient_clip_norm)
        self.policy_optimizer.step()

        with torch.no_grad():
            self.policy.eval()
            obj_after, logits_after = self._weighted_denoising_loss(
                self.policy, states_t, noisy_t, times_t, clean_t, sup_t, w_t
            )
            kl_after = self._weighted_forward_kl(old_logits, logits_after, sup_t, w_t)

        ob = float(obj_before.item())
        oa = float(obj_after.item())
        kb = max(float(kl_before.item()), 0.0)
        ka = max(float(kl_after.item()), 0.0)
        finite = all(math.isfinite(v) for v in (ob, oa, kb, ka))
        obj_safe = oa <= ob + self.config.policy_objective_tolerance
        kl_safe = (
            not self.config.enforce_policy_old_kl_rollback
            or ka <= self.config.policy_max_old_kl
        )
        accepted = bool(finite and obj_safe and kl_safe)
        if not accepted:
            self.policy.load_state_dict(policy_snap)
            self.policy_optimizer.load_state_dict(opt_snap)
            self.policy_update_rollbacks += 1

        pmd_probs = pmd_weights / cand_count
        entropy = -np.sum(pmd_probs * np.log(np.maximum(pmd_probs, 1e-12)), axis=1)
        ess = 1.0 / np.sum(np.square(pmd_probs), axis=1)
        emp_kl = np.sum(
            pmd_probs * np.log(np.maximum(pmd_probs * cand_count, 1e-12)), axis=1
        )
        return {
            "policy_loss": oa if accepted else ob,
            "policy_objective_before": ob,
            "policy_objective_after": oa,
            "policy_old_kl_before": kb,
            "policy_old_kl_after": ka,
            "policy_update_accepted": float(accepted),
            "policy_rollback": float(not accepted),
            "policy_rollback_count": float(self.policy_update_rollbacks),
            "pmd_entropy": float(np.mean(entropy)),
            "pmd_effective_sample_size": float(np.mean(ess)),
            "pmd_empirical_kl": float(np.mean(emp_kl)),
            "pmd_temperature_mean": float(np.mean(pmd_temps)),
            "replay_active_fraction": replay_active_fraction,
        }

    def _soft_update_targets(self) -> None:
        tau = float(self.config.target_update_tau)
        with torch.no_grad():
            for target_net, online_net in (
                (self.target_critic, self.online_critic),
                (self.target_critic_2, self.online_critic_2),
            ):
                for tp, op in zip(target_net.parameters(), online_net.parameters()):
                    tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)

    def learn(self) -> Optional[Dict[str, float]]:
        if len(self.replay) < self.config.learning_starts:
            return None
        beta = self.prioritized_replay_beta
        batch = self.replay.sample(
            self.config.batch_size,
            alpha=self.config.prioritized_replay_alpha,
            beta=beta,
        )
        batch["rewards"] = (
            float(self.config.reward_scale)
            * (
                batch["objective_rewards"]
                + batch["projection_penalties"]
                - np.sum(batch["energy_costs"] * self.current_energy_dual[None, :], axis=1)
            )
        ).astype(np.float32)

        targets = self._double_q_targets(batch)
        critic_metrics, td_errors = self._train_critic(
            batch["states"],
            batch["actions"],
            targets,
            batch["importance_weights"],
        )
        if self.config.prioritized_replay_alpha > 0.0:
            self.replay.update_priorities(
                batch["indices"],
                np.abs(td_errors) + self.config.prioritized_replay_epsilon,
            )

        self.learning_steps += 1
        step = self.learning_steps
        metrics: Dict[str, float] = {
            **critic_metrics,
            "mean_abs_td_error": float(np.mean(np.abs(td_errors))),
            "policy_loss": float("nan"),
            "learning_steps": float(step),
            "replay_feasible_fraction": float(np.mean(batch["feasible"])),
        }

        if (
            step >= self.config.policy_learning_starts
            and step % self.config.policy_update_interval == 0
        ):
            p_count = min(self.config.policy_batch_size, len(batch["states"]))
            p_idx = self.rng.choice(len(batch["states"]), size=p_count, replace=False)
            metrics.update(
                self._policy_update(batch["states"][p_idx], batch["actions"][p_idx])
            )

        self._soft_update_targets()
        if step % self.config.old_policy_update_interval == 0:
            self.old_policy.load_state_dict(self.policy.state_dict())
        return metrics

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "policy": self.policy.state_dict(),
            "old_policy": self.old_policy.state_dict(),
            "online_critic": self.online_critic.state_dict(),
            "online_critic_2": self.online_critic_2.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "target_critic_2": self.target_critic_2.state_dict(),
            "environment_steps": self.environment_steps,
            "learning_steps": self.learning_steps,
        }
        torch.save(payload, path)
        return path

    def load(self, path: str | Path) -> Path:
        path = Path(path)
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(payload["policy"])
        self.old_policy.load_state_dict(payload["old_policy"])
        self.online_critic.load_state_dict(payload["online_critic"])
        self.online_critic_2.load_state_dict(payload["online_critic_2"])
        self.target_critic.load_state_dict(payload["target_critic"])
        self.target_critic_2.load_state_dict(payload["target_critic_2"])
        self.environment_steps = int(payload.get("environment_steps", 0))
        self.learning_steps = int(payload.get("learning_steps", 0))
        self.policy.eval()
        self.online_critic.eval()
        self.online_critic_2.eval()
        return path
