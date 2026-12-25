from __future__ import annotations

import copy
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .diffusion_agent import (
    DiffusionAgent,
    DiffusionConfig,
    JointTokenTransformerBlock,
)


class CausalTokenTransformerBlock(JointTokenTransformerBlock):

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(x, x, x, attn_mask=attn_mask, need_weights=False)
        latent = self.attention_norm(x + attended)
        return self.feed_forward_norm(latent + self.feed_forward(latent))


class StateConditionedAutoregressivePolicy(nn.Module):

    def __init__(
        self,
        observation_dim: int,
        num_uavs: int,
        factor_cardinalities: Sequence[int],
        factor_logit_biases: Sequence[np.ndarray],
        config: DiffusionConfig,
    ) -> None:
        super().__init__()
        self.num_uavs = int(num_uavs)
        self.factor_cardinalities = tuple(int(v) for v in factor_cardinalities)
        self.num_factors = len(self.factor_cardinalities)
        hidden = int(config.hidden_units)

        self.state_encoder = nn.Sequential(
            nn.Linear(int(observation_dim), hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.token_embeddings = nn.ModuleList(
            [nn.Embedding(card + 1, config.token_embedding_dim) for card in self.factor_cardinalities]
        )
        self.uav_embedding = nn.Embedding(self.num_uavs, config.uav_embedding_dim)
        self.factor_embedding = nn.Embedding(self.num_factors, config.uav_embedding_dim)
        self.local_projection = nn.Sequential(
            nn.Linear(hidden + 2 * config.uav_embedding_dim + config.token_embedding_dim, hidden),
            nn.ReLU(),
        )
        self.transformer_blocks = nn.ModuleList(
            [
                CausalTokenTransformerBlock(hidden, config.attention_heads)
                for _ in range(config.transformer_layers)
            ]
        )
        self.output_heads = nn.ModuleList()
        for factor, card in enumerate(self.factor_cardinalities):
            head = nn.Linear(hidden, card)
            nn.init.normal_(head.weight, mean=0.0, std=1.0e-3)
            with torch.no_grad():
                head.bias.copy_(torch.as_tensor(factor_logit_biases[factor], dtype=torch.float32))
            self.output_heads.append(head)

        length = self.num_uavs * self.num_factors
        uav_ids = torch.arange(self.num_uavs).view(-1, 1).expand(-1, self.num_factors)
        factor_ids = torch.arange(self.num_factors).view(1, -1).expand(self.num_uavs, -1)
        self.register_buffer("uav_ids", uav_ids.reshape(1, length).clone())
        self.register_buffer("factor_ids", factor_ids.reshape(1, length).clone())
        self.register_buffer(
            "causal_mask", torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
        )

    def forward(
        self, states: torch.Tensor, actions: torch.Tensor, timesteps: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, ...]:
        del timesteps
        batch = states.shape[0]
        length = self.num_uavs * self.num_factors
        tokens = torch.stack(
            [emb(actions[:, :, f]) for f, emb in enumerate(self.token_embeddings)], dim=2
        ).reshape(batch, length, -1)
        bos = self.token_embeddings[0].weight[self.factor_cardinalities[0]]
        previous = torch.cat((bos.expand(batch, 1, -1), tokens[:, :-1]), dim=1)
        state_latent = self.state_encoder(states)[:, None, :].expand(-1, length, -1)
        latent = self.local_projection(
            torch.cat(
                (
                    state_latent,
                    self.uav_embedding(self.uav_ids).expand(batch, -1, -1),
                    self.factor_embedding(self.factor_ids).expand(batch, -1, -1),
                    previous,
                ),
                dim=-1,
            )
        )
        for block in self.transformer_blocks:
            latent = block(latent, self.causal_mask)
        latent = latent.reshape(batch, self.num_uavs, self.num_factors, -1)
        return tuple(head(latent[:, :, f, :]) for f, head in enumerate(self.output_heads))


class MaskedARAgent(DiffusionAgent):

    def __init__(self, feasibility_oracle: Any, config: Optional[DiffusionConfig] = None) -> None:
        super().__init__(feasibility_oracle, config)
        self.policy = StateConditionedAutoregressivePolicy(
            self.observation_dim, self.num_uavs, self.factor_cardinalities,
            self.factor_logit_biases, self.config,
        ).to(self.device)
        self.old_policy = copy.deepcopy(self.policy).to(self.device)
        self.old_policy.eval()
        for p in self.old_policy.parameters():
            p.requires_grad_(False)
        self.policy_optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=self.config.policy_learning_rate
        )

    @torch.inference_mode()
    def _sample_joint_candidates_batch(
        self,
        states: np.ndarray,
        count: int,
        policy_model: nn.Module,
        generator: Optional[np.random.Generator] = None,
        track_diagnostics: bool = True,
        return_training_pairs: bool = False,
        use_vectorized_unmasked: bool = True,
    ) -> Any:
        del use_vectorized_unmasked
        states = np.asarray(states, dtype=np.float32)
        batch_size, count = len(states), max(int(count), 1)
        gen = self.rng if generator is None else generator
        repeated = np.repeat(states, count, axis=0)
        rows = len(repeated)
        actions = np.broadcast_to(
            self.mask_tokens[None, None, :], (rows,) + self.action_shape
        ).copy()
        states_t = torch.from_numpy(repeated).to(self.device)
        was_training = policy_model.training
        policy_model.eval()
        try:
            for uav in range(self.num_uavs):
                for factor, card in enumerate(self.factor_cardinalities):
                    logits = policy_model(states_t, torch.from_numpy(actions).to(self.device))
                    logits_np = logits[factor][:, uav].cpu().numpy()
                    for row in range(rows):
                        probs = self._reverse_token_probabilities(
                            logits_np[row], repeated[row], actions[row], uav, factor
                        )
                        actions[row, uav, factor] = int(gen.choice(card, p=probs))
        finally:
            if was_training:
                policy_model.train()
        if track_diagnostics:
            self.candidate_proposals += rows
        shape = (batch_size, count) + self.action_shape
        candidates = actions.reshape(shape)
        if not return_training_pairs:
            return candidates
        return (
            candidates,
            candidates.copy(),
            np.ones(shape, dtype=bool),
            np.ones((batch_size, count), dtype=np.int64),
        )

    def _corrupt_actions(
        self, clean_actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            clean_actions.copy(),
            np.ones(clean_actions.shape, dtype=bool),
            np.ones(len(clean_actions), dtype=np.int64),
        )
