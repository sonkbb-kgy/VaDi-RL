from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical
from torch.nn import functional as F

from env import MultiUAVMECEnv
from .diffusion_agent import JointReplayBuffer, resolve_device


AGOD_DIR = Path(__file__).resolve().parents[1] / "third_party" / "AGOD"


def _load_agod_diffusion():
    package_dir = AGOD_DIR / "diffusion"
    if not (package_dir / "diffusion.py").is_file():
        raise ImportError(
            f"AGOD sources not found under {AGOD_DIR} "
            "(see third_party/README.md); they are required by the d2sac method."
        )
    name = "agod_diffusion"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, package_dir / "__init__.py", submodule_search_locations=[str(package_dir)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_agod = _load_agod_diffusion()
AGODDiffusion = _agod.Diffusion
AGODDenoiser = importlib.import_module("agod_diffusion.model").MLP


@dataclass
class D2SACConfig:
    hidden_units: int = 256
    diffusion_steps: int = 5
    beta_schedule: str = "vp"
    policy_learning_rate: float = 1e-4
    critic_learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    entropy_coefficient: float = 0.05
    gamma: float = 0.95
    n_step: int = 3
    target_update_tau: float = 0.005
    replay_capacity: int = 1_000_000
    batch_size: int = 512
    learning_starts: int = 0
    policy_learning_starts: int = 0
    policy_update_interval: int = 1
    policy_batch_size: int | None = None
    policy_gradient_coefficient: float = 1.0
    joint_action_samples: int = 4
    use_dynamic_feasibility_mask: bool = False
    seed: int = 0
    device: str = "auto"


class JointDoubleCritic(nn.Module):

    def __init__(self, input_dim: int, hidden: int) -> None:
        super().__init__()
        self.q1 = self._network(input_dim, hidden)
        self.q2 = self._network(input_dim, hidden)

    @staticmethod
    def _network(input_dim: int, hidden: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, hidden), nn.Mish(),
            nn.Linear(hidden, hidden), nn.Mish(),
            nn.Linear(hidden, 1),
        )

    def forward(self, states: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
        values = torch.cat((states, actions), dim=-1)
        return self.q1(values).squeeze(-1), self.q2(values).squeeze(-1)

    def minimum(self, states: Tensor, actions: Tensor) -> Tensor:
        return torch.minimum(*self(states, actions))


class D2SACAgent:
    on_policy = False
    uses_replay_warmup = False

    def __init__(self, env: MultiUAVMECEnv, config: D2SACConfig) -> None:
        if config.joint_action_samples < 2:
            raise ValueError("D²SAC needs at least two samples for its policy-gradient baseline.")
        if not 1 <= config.batch_size <= config.replay_capacity or config.n_step < 1:
            raise ValueError("Require a positive n-step horizon and batch size within replay capacity.")
        if not 0 <= config.learning_starts <= config.replay_capacity:
            raise ValueError("learning_starts must fit in replay capacity.")
        if config.policy_learning_starts < 0 or config.policy_update_interval < 1:
            raise ValueError("Require a nonnegative actor warmup and a positive actor update interval.")
        if config.policy_batch_size is not None and not 1 <= config.policy_batch_size <= config.batch_size:
            raise ValueError("policy_batch_size must be between 1 and batch_size.")
        self.oracle = env
        self.config = config
        self.device = resolve_device(config.device)
        self.action_shape = env.policy_action_shape
        self.factor_sizes = tuple(env.policy_factor_cardinalities) * env.num_uavs
        action_dim = sum(self.factor_sizes)
        denoiser = AGODDenoiser(env.observation_dim, action_dim, config.hidden_units)
        self.actor = AGODDiffusion(
            env.observation_dim, action_dim, denoiser, 1.0,
            beta_schedule=config.beta_schedule, n_timesteps=config.diffusion_steps,
        ).to(self.device)
        self.critic = JointDoubleCritic(env.observation_dim + action_dim, config.hidden_units).to(self.device)
        self.target_actor = deepcopy(self.actor).eval().requires_grad_(False)
        self.target_critic = deepcopy(self.critic).eval().requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.policy_learning_rate, weight_decay=config.weight_decay,
        )
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_learning_rate)
        self.replay = JointReplayBuffer(
            config.replay_capacity, env.observation_dim, self.action_shape,
            np.random.default_rng(config.seed), alpha=0.0,
        )
        self.pending = deque()
        self.environment_steps = 0
        self.learning_steps = 0
        self.mask_queries = 0
        self.mask_total_tokens = 0
        self.mask_pruned_tokens = 0

    @property
    def diagnostics(self) -> dict[str, float]:
        return {
            "environment_steps": float(self.environment_steps),
            "learning_steps": float(self.learning_steps),
            "feasibility_mask_queries": float(self.mask_queries),
            "feasibility_mask_pruning_rate": self.mask_pruned_tokens / max(self.mask_total_tokens, 1),
            "feasibility_mask_total_tokens": float(self.mask_total_tokens),
            "feasibility_mask_pruned_tokens": float(self.mask_pruned_tokens),
        }

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for model in (self.actor, self.critic)
                   for parameter in model.parameters())

    def begin_evaluation(self, seed: int) -> None:
        torch.manual_seed(seed)

    def _tensor(self, value: np.ndarray) -> Tensor:
        return torch.from_numpy(np.asarray(value)).to(self.device)

    def _distribution(self, actor: nn.Module, states: Tensor) -> tuple[Categorical, ...]:
        scores, _ = actor.p_sample_loop(states, (len(states), sum(self.factor_sizes)))
        return tuple(Categorical(logits=part) for part in scores.split(self.factor_sizes, dim=-1))

    def _masked_sample(
        self, factors: tuple[Categorical, ...], states: np.ndarray, samples: int, greedy: bool = False,
    ) -> tuple[Tensor, list[Categorical]]:
        states = np.asarray(states, dtype=np.float32)
        batch, width = len(states), self.action_shape[1]
        partial = np.full((samples, batch) + self.action_shape, -1, dtype=np.int32)
        tokens, conditionals = [], []
        for index, size in enumerate(self.factor_sizes):
            uav, factor = divmod(index, width)
            valid = np.empty((samples, batch, size), dtype=bool)
            for b in range(batch):
                known: dict[bytes, np.ndarray] = {}
                for k in range(samples):
                    key = partial[k, b, :, factor].tobytes()
                    if key not in known:
                        known[key] = self.oracle.valid_policy_token_mask(
                            states[b], partial[k, b], uav, factor
                        )
                        self.mask_queries += 1
                        self.mask_total_tokens += size
                        self.mask_pruned_tokens += size - int(np.count_nonzero(known[key]))
                    valid[k, b] = known[key]
            if not valid.any(axis=-1).all():
                raise RuntimeError("Empty feasibility mask.")
            logits = factors[index].logits.unsqueeze(0).expand(samples, -1, -1)
            dist = Categorical(logits=logits.masked_fill(~self._tensor(valid), -1.0e9))
            token = dist.probs.argmax(dim=-1) if greedy else dist.sample()
            partial[:, :, uav, factor] = token.cpu().numpy()
            tokens.append(token)
            conditionals.append(dist)
        return torch.stack(tokens, dim=-1), conditionals

    def _one_hot(self, tokens: Tensor) -> Tensor:
        return torch.cat([
            F.one_hot(tokens[..., index], size)
            for index, size in enumerate(self.factor_sizes)
        ], dim=-1).float()

    @torch.no_grad()
    def choose_action(self, observation: np.ndarray, evaluation: bool = False) -> np.ndarray:
        states = self._tensor(np.asarray(observation, dtype=np.float32)[None, :])
        factors = self._distribution(self.actor, states)
        if self.config.use_dynamic_feasibility_mask:
            tokens, _ = self._masked_sample(
                factors, np.asarray(observation, dtype=np.float32)[None, :], 1, greedy=evaluation
            )
            return self.oracle.decode_policy_action(tokens[0, 0].cpu().numpy().reshape(self.action_shape))
        tokens = torch.stack([
            factor.probs.argmax(dim=-1) if evaluation else factor.sample()
            for factor in factors
        ], dim=-1)
        return self.oracle.decode_policy_action(tokens.cpu().numpy().reshape(self.action_shape))

    def store_transition(
        self, state: np.ndarray, action: np.ndarray, reward: float,
        next_state: np.ndarray, done: bool, feasible: bool = True, **unused,
    ) -> None:
        tokens = self.oracle.encode_policy_action(action)
        self.pending.append((state.copy(), tokens, reward, next_state.copy(), done, feasible))
        self.environment_steps += 1
        if len(self.pending) == self.config.n_step:
            self._emit_transition()
        if done:
            while self.pending:
                self._emit_transition()

    def _emit_transition(self) -> None:
        gamma = self.config.gamma
        state, action, _, _, _, feasible = self.pending[0]
        _, _, _, next_state, done, _ = self.pending[-1]
        reward = sum(gamma ** step * row[2] for step, row in enumerate(self.pending))
        self.replay.add(
            state, action, reward, 0.0, 0.0, next_state, done,
            gamma ** len(self.pending), feasible,
        )
        self.pending.popleft()

    def _actions_and_values(
        self, critic: JointDoubleCritic, states: Tensor, factors: tuple[Categorical, ...],
    ) -> tuple[Tensor, Tensor]:
        samples = self.config.joint_action_samples
        tokens = torch.stack([factor.sample((samples,)) for factor in factors], dim=-1)
        expanded_states = states.unsqueeze(0).expand(samples, -1, -1)
        with torch.no_grad():
            values = critic.minimum(expanded_states, self._one_hot(tokens))
        return tokens, values

    def _learn_actor(self, observations, states: Tensor, actions: Tensor) -> float:
        cfg = self.config
        factors = self._distribution(self.actor, states)
        if cfg.use_dynamic_feasibility_mask:
            sampled_tokens, factors = self._masked_sample(factors, observations, cfg.joint_action_samples)
            with torch.no_grad():
                values = self.critic.minimum(
                    states.unsqueeze(0).expand(cfg.joint_action_samples, -1, -1),
                    self._one_hot(sampled_tokens),
                )
        else:
            sampled_tokens, values = self._actions_and_values(self.critic, states, factors)
        log_prob = sum(factor.log_prob(sampled_tokens[..., i]) for i, factor in enumerate(factors))
        entropy = sum(factor.entropy() for factor in factors)
        baseline = (values.sum(dim=0) - values) / (cfg.joint_action_samples - 1)
        actor_loss = -((values - baseline) * log_prob + cfg.entropy_coefficient * entropy).mean()
        if cfg.policy_gradient_coefficient < 1:
            weight = cfg.policy_gradient_coefficient
            actor_loss = weight * actor_loss + (1 - weight) * self.actor.loss(actions, states)
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        return float(actor_loss.item())

    def learn(self) -> dict[str, float] | None:
        cfg = self.config
        if len(self.replay) < max(cfg.batch_size, cfg.learning_starts):
            return None
        batch = self.replay.sample(cfg.batch_size, alpha=0.0, beta=0.0)
        states = self._tensor(batch["states"])
        actions = self._one_hot(self._tensor(batch["actions"]).flatten(1))
        with torch.no_grad():
            next_states = self._tensor(batch["next_states"])
            next_factors = self._distribution(self.target_actor, next_states)
            if cfg.use_dynamic_feasibility_mask:
                next_tokens, _ = self._masked_sample(
                    next_factors, batch["next_states"], cfg.joint_action_samples
                )
                target_values = self.target_critic.minimum(
                    next_states.unsqueeze(0).expand(cfg.joint_action_samples, -1, -1),
                    self._one_hot(next_tokens),
                )
            else:
                _, target_values = self._actions_and_values(self.target_critic, next_states, next_factors)
            target = self._tensor(batch["objective_rewards"]) + (
                self._tensor(batch["discounts"]) * (1 - self._tensor(batch["dones"]))
                * target_values.mean(dim=0)
            )
        q1, q2 = self.critic(states, actions)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        next_learning_step = self.learning_steps + 1
        policy_loss = float("nan")
        if (next_learning_step >= cfg.policy_learning_starts
            and next_learning_step % cfg.policy_update_interval == 0):
            if cfg.policy_batch_size is not None and cfg.policy_batch_size < len(states):
                indexes = self.replay.rng.choice(len(states), size=cfg.policy_batch_size, replace=False)
                state_indexes = torch.as_tensor(indexes, dtype=torch.long, device=self.device)
                policy_loss = self._learn_actor(batch["states"][indexes], states[state_indexes], actions[state_indexes])
            else:
                policy_loss = self._learn_actor(batch["states"], states, actions)
        with torch.no_grad():
            for target_model, model in (
                (self.target_actor, self.actor), (self.target_critic, self.critic),
            ):
                for target_parameter, parameter in zip(target_model.parameters(), model.parameters()):
                    target_parameter.lerp_(parameter, cfg.target_update_tau)
        self.learning_steps += 1
        return {
            "critic_loss": critic_loss.item(),
            "policy_loss": policy_loss,
            "mean_abs_td_error": ((q1.detach() - target).abs() + (q2.detach() - target).abs()).mean().item() / 2,
            "learning_steps": float(self.learning_steps),
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": asdict(self.config),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            **self.diagnostics,
        }, path)
        return path

    def load(self, path: str | Path) -> Path:
        path = Path(path)
        payload = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        self.target_actor.load_state_dict(payload["target_actor"])
        self.target_critic.load_state_dict(payload["target_critic"])
        self.environment_steps = int(payload["environment_steps"])
        self.learning_steps = int(payload["learning_steps"])
        return path
