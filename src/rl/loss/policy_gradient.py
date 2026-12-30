import jax
import jax.numpy as jnp
from jaxtyping import Array

from ...base.utils import check
from ..data import RLBatch
from .base import LossFunction


class CISPOLoss(LossFunction):
    def __init__(self, epsilon: float = 4):
        self.epsilon = epsilon

    def compute_advantage(self, batch: RLBatch) -> Array:
        return batch.rewards - batch.group_mean

    def compute_loss(self, x_logprobs: Array, advantages: Array, batch: RLBatch) -> tuple[Array, dict[str, Array]]:
        ratio = jnp.exp(x_logprobs - batch.reference_model_logprobs)
        min_ratio = jax.lax.stop_gradient(jnp.minimum(ratio, self.epsilon))
        token_loss = jnp.sum(advantages[:, None] * min_ratio * x_logprobs * batch.token_mask)
        return token_loss, {"clip_frac": jnp.sum((ratio > self.epsilon) * batch.token_mask)}


class DrGRPO(LossFunction):
    def __init__(self, epsilon_low: float = 0.001, epsilon_high: float = 0.001):
        self.epsilon_low = epsilon_low
        self.epsilon_high = epsilon_high

    def compute_advantage(self, batch: RLBatch) -> Array:
        return batch.rewards - batch.group_mean

    def compute_loss(self, x_logprobs: Array, advantages: Array, batch: RLBatch) -> tuple[Array, dict[str, Array]]:
        ratio = jnp.exp(x_logprobs - batch.reference_model_logprobs)
        loss = jnp.minimum(
            advantages[:, None] * jnp.clip(ratio, 1 - self.epsilon_low, 1 + self.epsilon_high),
            advantages[:, None] * ratio,
        )

        token_loss = jnp.sum(loss * batch.token_mask)
        clipped = (ratio < 1 - self.epsilon_low) | (ratio > 1 + self.epsilon_high)
        return token_loss, {"clip_frac": jnp.sum(clipped * batch.token_mask)}


class MISCispo(LossFunction):
    def __init__(self, epsilon_low: float = 0.0, epsilon_high: float = 5.0):
        self.epsilon_low = epsilon_low
        self.epsilon_high = epsilon_high

    def compute_advantage(self, batch: RLBatch) -> Array:
        return batch.rewards - batch.group_mean

    def compute_loss(self, x_logprobs: Array, advantages: Array, batch: RLBatch) -> tuple[Array, dict[str, Array]]:
        ratio = jnp.exp(x_logprobs - batch.reference_model_logprobs)
        masked = (ratio < self.epsilon_low) | (ratio > self.epsilon_high)
        weight = jax.lax.stop_gradient(jnp.where(masked, 0.0, ratio))
        token_loss = jnp.sum(weight * advantages[:, None] * x_logprobs * batch.token_mask)
        return token_loss, {"clip_frac": jnp.sum(masked * batch.token_mask)}


class RLOOLoss(LossFunction):
    def __init__(self, group_size: int):
        check(group_size > 1, f"RLOO requires group_size > 1 for leave-one-out baseline, got {group_size}")
        self.group_size = group_size

    def compute_advantage(self, batch: RLBatch) -> Array:
        G = self.group_size
        loo_mean = (G * batch.group_mean - batch.rewards) / (G - 1)
        advantages = batch.rewards - loo_mean
        return advantages

    def compute_loss(self, x_logprobs: Array, advantages: Array, batch: RLBatch) -> tuple[Array, dict[str, Array]]:
        token_loss = x_logprobs * batch.token_mask * advantages[:, None]
        token_loss = token_loss.sum()
        return token_loss, {}
