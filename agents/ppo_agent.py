from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .diffusion_agent import resolve_device


@dataclass
class PPOConfig:
    policy_learning_rate: float = 3.0e-4
    value_learning_rate: float = 1.0e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    target_kl: Optional[float] = 0.03
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    rollout_steps: int = 600
    update_epochs: int = 10
    minibatch_size: int = 64
    hidden_units: int = 128
    max_gradient_norm: Optional[float] = 0.5
    reward_scale: float = 0.01
    stochastic_evaluation: bool = True
    normalize_advantage: bool = True
    use_dynamic_feasibility_mask: bool = False
    seed: int = 20260861
    device: str = "auto"


class MultiDiscretePolicy(nn.Module):

    def __init__(
        self,
        observation_dim: int,
        num_uavs: int,
        factor_cardinalities: Sequence[int],
        factor_logit_biases: Sequence[np.ndarray],
        hidden_units: int,
    ) -> None:
        super().__init__()
        self.num_uavs = int(num_uavs)
        self.factor_cardinalities = tuple(int(v) for v in factor_cardinalities)
        self.num_factors = len(self.factor_cardinalities)

        self.encoder = nn.Sequential(
            nn.Linear(observation_dim, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList()
        for factor, card in enumerate(self.factor_cardinalities):
            head = nn.Linear(hidden_units, self.num_uavs * card)
            nn.init.normal_(head.weight, mean=0.0, std=1.0e-3)
            bias_vec = np.tile(
                np.asarray(factor_logit_biases[factor], dtype=np.float32),
                self.num_uavs,
            )
            with torch.no_grad():
                head.bias.copy_(torch.from_numpy(bias_vec))
            self.heads.append(head)

    def forward(self, states: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        latent = self.encoder(states)
        batch = states.shape[0]
        return tuple(
            head(latent).view(batch, self.num_uavs, card)
            for head, card in zip(self.heads, self.factor_cardinalities)
        )


class CentralizedValueNetwork(nn.Module):
    def __init__(self, observation_dim: int, hidden_units: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(observation_dim, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, 1),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states).squeeze(-1)


class PPOAgent:

    on_policy: bool = True
    uses_replay_warmup: bool = False

    def __init__(
        self, feasibility_oracle: Any, config: Optional[PPOConfig] = None
    ) -> None:
        self.oracle = feasibility_oracle
        self.config = config or PPOConfig()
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

        self.rng = np.random.default_rng(self.config.seed)
        self.evaluation_rng = np.random.default_rng(self.config.seed + 1)
        torch.manual_seed(self.config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.config.seed)

        self.policy = MultiDiscretePolicy(
            self.observation_dim,
            self.num_uavs,
            self.factor_cardinalities,
            self.factor_logit_biases,
            self.config.hidden_units,
        ).to(self.device)
        self.value_network = CentralizedValueNetwork(
            self.observation_dim, self.config.hidden_units
        ).to(self.device)

        self.policy_optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=self.config.policy_learning_rate
        )
        self.value_optimizer = torch.optim.Adam(
            self.value_network.parameters(), lr=self.config.value_learning_rate
        )

        self._rollout: List[Dict[str, Any]] = []
        self._pending: Optional[Dict[str, Any]] = None
        self.current_energy_dual = np.zeros(self.num_uavs, dtype=np.float32)

        self.environment_steps = 0
        self.learning_steps = 0
        self.feasibility_mask_queries = 0
        self.feasibility_mask_total_tokens = 0
        self.feasibility_mask_pruned_tokens = 0
        self.last_action_diagnostics: Dict[str, Any] = {"source": "not_applicable"}

    def trainable_parameter_count(self) -> int:
        return sum(
            p.numel()
            for net in (self.policy, self.value_network)
            for p in net.parameters()
            if p.requires_grad
        )

    @property
    def diagnostics(self) -> Dict[str, float]:
        return {
            "environment_steps": float(self.environment_steps),
            "learning_steps": float(self.learning_steps),
            "feasibility_mask_queries": float(self.feasibility_mask_queries),
            "feasibility_mask_pruning_rate": float(
                self.feasibility_mask_pruned_tokens / max(self.feasibility_mask_total_tokens, 1)
            ),
            "feasibility_mask_total_tokens": float(self.feasibility_mask_total_tokens),
            "feasibility_mask_pruned_tokens": float(self.feasibility_mask_pruned_tokens),
        }

    def _masked_probabilities(
        self, logits: np.ndarray, observation: np.ndarray, partial: np.ndarray, uav: int, factor: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        valid = np.asarray(
            self.oracle.valid_policy_token_mask(observation, partial, uav, factor), dtype=bool
        )
        if not valid.any():
            raise RuntimeError("Empty feasibility mask.")
        self.feasibility_mask_queries += 1
        self.feasibility_mask_total_tokens += int(valid.size)
        self.feasibility_mask_pruned_tokens += int(valid.size - np.count_nonzero(valid))
        scores = np.where(valid, np.asarray(logits, dtype=np.float64), -np.inf)
        probs = np.exp(scores - np.max(scores))
        return probs / np.sum(probs), valid

    def begin_evaluation(self, seed: int) -> None:
        self.evaluation_rng = np.random.default_rng(int(seed))

    def set_energy_dual(self, energy_dual: np.ndarray) -> None:
        self.current_energy_dual = np.asarray(energy_dual, dtype=np.float32).copy()

    @torch.inference_mode()
    def choose_action(
        self, observation: np.ndarray, evaluation: bool = False
    ) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)
        s_t = torch.from_numpy(obs[None, :]).to(self.device)
        self.policy.eval()
        logits_tuple = self.policy(s_t)

        action = np.zeros(self.action_shape, dtype=np.int64)
        joint_log_prob = 0.0
        masked = self.config.use_dynamic_feasibility_mask
        partial = np.full(self.action_shape, -1, dtype=np.int32)
        valid_masks = [np.ones((self.num_uavs, c), dtype=bool) for c in self.factor_cardinalities]
        gen = self.evaluation_rng if evaluation else self.rng
        for factor, factor_logits in enumerate(logits_tuple):
            probs = F.softmax(factor_logits[0], dim=-1).cpu().numpy().astype(np.float64)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            for uav in range(self.num_uavs):
                if masked:
                    probs[uav], valid_masks[factor][uav] = self._masked_probabilities(
                        factor_logits[0, uav].cpu().numpy(), obs, partial, uav, factor
                    )
                if evaluation and not self.config.stochastic_evaluation:
                    val = int(np.argmax(probs[uav]))
                else:
                    val = int(gen.choice(len(probs[uav]), p=probs[uav]))
                action[uav, factor] = val
                partial[uav, factor] = val
                joint_log_prob += float(np.log(max(probs[uav, val], 1e-12)))

        if not evaluation:
            self.value_network.eval()
            val_est = float(self.value_network(s_t).item())
            self._pending = {
                "state": obs.copy(),
                "action": action.copy(),
                "log_prob": float(joint_log_prob),
                "value": val_est,
                "valid_masks": valid_masks,
            }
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
        del state, action, reward, feasible
        if self._pending is None:
            raise RuntimeError("PPO store_transition called without choose_action.")
        e_cost = (
            np.zeros(self.num_uavs, dtype=np.float32)
            if energy_cost is None
            else np.asarray(energy_cost, dtype=np.float32).copy()
        )
        self._rollout.append(
            {
                "state": self._pending["state"],
                "action": self._pending["action"],
                "log_prob": self._pending["log_prob"],
                "value": self._pending["value"],
                "valid_masks": self._pending["valid_masks"],
                "objective_reward": float(0.0 if objective_reward is None else objective_reward),
                "projection_penalty": float(projection_penalty),
                "energy_cost": e_cost,
                "next_state": np.asarray(next_state, dtype=np.float32).copy(),
                "done": float(done),
            }
        )
        self._pending = None

    def learn(self, force: bool = False) -> Optional[Dict[str, float]]:
        if not self._rollout:
            return None
        if len(self._rollout) < self.config.rollout_steps and not force:
            return None

        states = np.stack([r["state"] for r in self._rollout]).astype(np.float32)
        actions = np.stack([r["action"] for r in self._rollout]).astype(np.int64)
        old_log_probs = np.asarray([r["log_prob"] for r in self._rollout], dtype=np.float32)
        old_values = np.asarray([r["value"] for r in self._rollout], dtype=np.float32)
        obj_rewards = np.asarray([r["objective_reward"] for r in self._rollout], dtype=np.float32)
        proj_pen = np.asarray([r["projection_penalty"] for r in self._rollout], dtype=np.float32)
        e_costs = np.stack([r["energy_cost"] for r in self._rollout]).astype(np.float32)
        next_states = np.stack([r["next_state"] for r in self._rollout]).astype(np.float32)
        dones = np.asarray([r["done"] for r in self._rollout], dtype=np.float32)

        rewards = (
            float(self.config.reward_scale)
            * (
                obj_rewards
                + proj_pen
                - np.sum(e_costs * self.current_energy_dual[None, :], axis=1)
            )
        ).astype(np.float32)

        with torch.no_grad():
            self.value_network.eval()
            next_values = (
                self.value_network(torch.from_numpy(next_states).to(self.device))
                .cpu()
                .numpy()
                .astype(np.float32)
            )

        deltas = rewards + self.config.gamma * (1.0 - dones) * next_values - old_values
        advantages = np.zeros_like(deltas, dtype=np.float32)
        acc = 0.0
        for i in range(len(deltas) - 1, -1, -1):
            acc = float(deltas[i]) + self.config.gamma * self.config.gae_lambda * (1.0 - float(dones[i])) * acc
            advantages[i] = acc
        returns = (advantages + old_values).astype(np.float32)
        if self.config.normalize_advantage:
            advantages = (advantages - np.mean(advantages)) / max(float(np.std(advantages)), 1e-8)

        s_all = torch.from_numpy(states).to(self.device)
        a_all = torch.from_numpy(actions).to(self.device)
        olp_all = torch.from_numpy(old_log_probs).to(self.device)
        adv_all = torch.from_numpy(advantages.astype(np.float32, copy=False)).to(self.device)
        ret_all = torch.from_numpy(returns).to(self.device)
        mask_all = [
            torch.from_numpy(np.stack([r["valid_masks"][f] for r in self._rollout])).to(self.device)
            for f in range(self.num_factors)
        ]

        policy_losses, value_losses, entropies, approx_kls, clip_fracs = [], [], [], [], []
        completed_epochs = 0
        count = len(states)
        self.policy.train()
        self.value_network.train()

        for epoch in range(self.config.update_epochs):
            order = self.rng.permutation(count)
            epoch_kls = []
            for start in range(0, count, self.config.minibatch_size):
                idx = order[start : start + self.config.minibatch_size]
                s_b = s_all[idx]
                a_b = a_all[idx]
                olp_b = olp_all[idx]
                adv_b = adv_all[idx]
                ret_b = ret_all[idx]

                logits_tuple = self.policy(s_b)
                log_prob = torch.zeros(len(idx), device=self.device)
                entropy = torch.zeros(len(idx), device=self.device)
                for factor, factor_logits in enumerate(logits_tuple):
                    if self.config.use_dynamic_feasibility_mask:
                        factor_logits = factor_logits.masked_fill(~mask_all[factor][idx], -1.0e9)
                    dist = Categorical(logits=factor_logits)
                    log_prob = log_prob + dist.log_prob(a_b[:, :, factor]).sum(dim=1)
                    entropy = entropy + dist.entropy().mean(dim=1)

                log_ratio = log_prob - olp_b
                approx_kl = torch.mean(-log_ratio)
                ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))
                unclipped = ratio * adv_b
                clipped = (
                    torch.clamp(ratio, 1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio)
                    * adv_b
                )
                p_loss = -torch.mean(torch.minimum(unclipped, clipped)) - self.config.entropy_coefficient * torch.mean(entropy)
                clip_frac = torch.mean((torch.abs(ratio - 1.0) > self.config.clip_ratio).float())

                self.policy_optimizer.zero_grad(set_to_none=True)
                p_loss.backward()
                if self.config.max_gradient_norm is not None:
                    nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_gradient_norm)
                self.policy_optimizer.step()

                v_pred = self.value_network(s_b)
                v_loss = self.config.value_coefficient * F.mse_loss(v_pred, ret_b)
                self.value_optimizer.zero_grad(set_to_none=True)
                v_loss.backward()
                if self.config.max_gradient_norm is not None:
                    nn.utils.clip_grad_norm_(self.value_network.parameters(), self.config.max_gradient_norm)
                self.value_optimizer.step()

                policy_losses.append(float(p_loss.item()))
                value_losses.append(float(v_loss.item()))
                entropies.append(float(entropy.mean().item()))
                kl_val = float(approx_kl.item())
                approx_kls.append(kl_val)
                epoch_kls.append(kl_val)
                clip_fracs.append(float(clip_frac.item()))

            completed_epochs = epoch + 1
            if self.config.target_kl is not None and epoch_kls and np.mean(epoch_kls) > 1.5 * self.config.target_kl:
                break

        self.learning_steps += 1
        with torch.no_grad():
            self.value_network.eval()
            fitted = self.value_network(s_all).cpu().numpy()
        ret_var = float(np.var(returns))
        exp_var = 1.0 - float(np.var(returns - fitted)) / ret_var if ret_var > 1e-8 else 0.0
        self._rollout.clear()

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "critic_loss": float(np.mean(value_losses)),
            "mean_abs_td_error": float(np.mean(np.abs(returns - old_values))),
            "policy_entropy": float(np.mean(entropies)),
            "ppo_approx_kl": float(np.mean(approx_kls)),
            "ppo_clip_fraction": float(np.mean(clip_fracs)),
            "ppo_update_epochs": float(completed_epochs),
            "ppo_explained_variance": float(exp_var),
            "learning_steps": float(self.learning_steps),
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.config),
                "policy": self.policy.state_dict(),
                "value_network": self.value_network.state_dict(),
                "environment_steps": self.environment_steps,
                "learning_steps": self.learning_steps,
            },
            path,
        )
        return path

    def load(self, path: str | Path) -> Path:
        path = Path(path)
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(payload["policy"])
        self.value_network.load_state_dict(payload["value_network"])
        self.environment_steps = int(payload.get("environment_steps", 0))
        self.learning_steps = int(payload.get("learning_steps", 0))
        self.policy.eval()
        self.value_network.eval()
        return path
