import abc
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree

from src.model import Model

from ..base.loss import BaseLoss
from ..base.utils import check
from .data import RLBatch


def ema_fn(x: Array, y: Array, alpha: float) -> Array:
    return (alpha * x + (1 - alpha) * y).astype(x.dtype)


def policy_metrics(x_logprobs: Array, batch: RLBatch) -> dict[str, Array]:
    log_ratio = x_logprobs - batch.reference_model_logprobs
    return {
        "is_ratio": jnp.sum(jnp.exp(log_ratio) * batch.token_mask),
        "kl": jnp.sum(log_ratio * batch.token_mask),
        "entropy": jnp.sum(-x_logprobs * batch.token_mask),
    }


class LossFunction(BaseLoss):
    @abc.abstractmethod
    def compute_advantage(self, batch: RLBatch) -> Array:
        raise NotImplementedError()

    @abc.abstractmethod
    def compute_loss(self, x_logprobs: Array, advantages: Array, batch: RLBatch) -> tuple[Array, dict[str, Array]]:
        """
        Compute the loss from the pre-computed PPO-clipped objective.
        Args:
            x_logprobs (Array): Log probabilities of the current policy. Shape: [B, T].
            advantages (Array): Computed advantages for the batch. Shape: [B].
            batch (RLBatch): The batch of data.
        Returns:
            loss (Array): The computed scalar loss.
        """
        raise NotImplementedError()

    def __call__(
        self, model: Model, params: PyTree, batch: RLBatch, train: bool = True, **loss_kwargs: Any
    ) -> tuple[Array, PyTree]:
        x_logprobs = model.get_logprobs(params, batch.tokens, batch.seq_lens)
        batch = batch.shift_by_one()

        advantages = jax.lax.stop_gradient(self.compute_advantage(batch))
        loss, aux_metrics = self.compute_loss(x_logprobs, advantages, batch)
        loss *= -1  # gradient descent

        # metrics will be reduced by compute_normalization function
        return loss, aux_metrics | {"loss": loss} | policy_metrics(x_logprobs, batch)

    @property
    def compute_normalization(self) -> Callable[[int | Array, PyTree], int | Array]:
        return lambda denom, batch: denom + jnp.sum(batch.token_mask)


def compute_gae(rewards: Array, values: Array, token_mask: Array, gamma: float, lam: Array | float) -> Array:
    """
    Args:
        rewards: [B] scalar reward per sequence.
        values: [B, T-1] value estimates of the state each token was sampled from.
        token_mask: [B, T-1] mask of tokens to train on.
    Returns:
        advantages: [B, T-1]
    """
    mask = token_mask.astype(values.dtype)
    values = values * mask
    next_values, next_mask = jax.tree.map(lambda x: jnp.pad(x[:, 1:], ((0, 0), (0, 1))), (values, mask))
    # mask * (1 - mask ) selects the last token that was valid
    #             mask: [0 0 0 1 1 1 1 1 1 1 1]
    #        next_mask: [0 0 1 1 1 1 1 1 1 1 0]
    # mask * next_mask: [0 0 0 0 0 0 0 0 0 0 1]
    deltas = mask * (1 - next_mask) * rewards[:, None] + gamma * next_values - values

    def step(gae, x):
        delta, cont = x  # [B,]
        gae = delta + gamma * lam * cont * gae  # [B,]
        return gae, gae

    _, advantages = jax.lax.scan(
        step, jnp.zeros_like(rewards, dtype=values.dtype), (deltas.T, next_mask.T), reverse=True
    )  # None, [T-1, B]
    return advantages.T * mask


class MSEValueLoss(BaseLoss):
    def __init__(
        self, gamma: float = 1.0, lam: float = 1.0, bound: str = "none", r_min: float = 0.0, r_max: float = 1.0
    ):
        self.gamma = gamma
        self.lam = lam
        self.bound = bound
        self.r_min = r_min
        self.r_max = r_max

    def transform_values(self, values: Array) -> Array:
        match self.bound:
            case "none":
                return values
            case "arctan":
                return self.r_min + (self.r_max - self.r_min) * (0.5 + jnp.arctan(values) / jnp.pi)
            case "tanh":
                return self.r_min + (self.r_max - self.r_min) * ((jnp.tanh(values) + 1) / 2)
            case "sigmoid":
                return self.r_min + (self.r_max - self.r_min) * jax.nn.sigmoid(values)
            case _:
                raise ValueError(f"Unknown value bound: {self.bound}")

    def predict(self, model: Model, params: PyTree, batch: RLBatch) -> Array:
        raw_values = model.get_values(params, batch.tokens, batch.seq_lens)
        values = self.transform_values(raw_values)
        return values

    def __call__(
        self, model: Model, params: PyTree, batch: RLBatch, train: bool = True, **loss_kwargs: Any
    ) -> tuple[Array, PyTree]:
        values = self.predict(model, params, batch)
        batch = batch.shift_by_one()
        assert batch.values is not None, "the value loss needs values on the batch from Critic.augment"
        returns = compute_gae(batch.rewards, batch.values, batch.token_mask, self.gamma, self.lam) + batch.values
        mask = batch.token_mask
        residuals = returns - values
        loss = jnp.sum(0.5 * residuals**2 * mask)
        return loss, {
            "loss": loss,
            "value_mean": jnp.sum(values * mask),
            "return_mean": jnp.sum(returns * mask),
            "return_sq_mean": jnp.sum(returns**2 * mask),
            "residual_mean": jnp.sum(residuals * mask),
            "residual_sq_mean": jnp.sum(residuals**2 * mask),
        }

    def epilogue(
        self,
        metrics: dict[str, Array],
        params: PyTree,
        opt_state: PyTree,
        ema: PyTree | None = None,
        ema_alpha: float | None = None,
        ema_sharding: PyTree | None = None,
        **loss_kwargs: Any,
    ) -> dict[str, Any]:
        if ema is not None:
            assert ema_alpha is not None and ema_sharding is not None, "ema needs ema_alpha and ema_sharding"
            ema = jax.tree.map(
                lambda e, p, s: ema_fn(jax.device_put(e, s.with_memory_kind("device")), p, ema_alpha),
                ema,
                params,
                ema_sharding,
            )
        metrics["explained_variance"] = self.explained_variance(
            return_mean=metrics["return_mean"],
            return_sq_mean=metrics.pop("return_sq_mean"),
            residual_mean=metrics.pop("residual_mean"),
            residual_sq_mean=metrics.pop("residual_sq_mean"),
        )
        out = {"metrics": metrics, "params": params, "opt_state": opt_state}
        return out if ema is None else {**out, "ema": ema}

    def explained_variance(
        self, return_mean: Array, return_sq_mean: Array, residual_mean: Array, residual_sq_mean: Array
    ) -> Array:
        return_var = return_sq_mean - return_mean**2
        residual_var = residual_sq_mean - residual_mean**2
        return 1 - residual_var / jnp.maximum(return_var, 1e-8)

    @property
    def compute_normalization(self) -> Callable[[int | Array, PyTree], int | Array]:
        return lambda denom, batch: denom + jnp.sum(batch.token_mask)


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


class PPOLoss(LossFunction):
    """Standard PPO: clip the importance ratio to [1 - eps_low, 1 + eps_high]."""

    def __init__(self, epsilon_low: float = 0.2, epsilon_high: float = 0.2, gamma: float = 1.0, lam: float = 1.0):
        self.epsilon_low = epsilon_low
        self.epsilon_high = epsilon_high
        self.gamma = gamma
        self.lam = lam

    def compute_advantage(self, batch: RLBatch) -> Array:
        assert batch.values is not None, "PPO needs values on the batch from Critic.augment, set critic_config"
        return compute_gae(batch.rewards, batch.values, batch.token_mask, self.gamma, self.lam)

    def compute_loss(self, x_logprobs: Array, advantages: Array, batch: RLBatch) -> tuple[Array, dict[str, Array]]:
        mask = batch.token_mask
        ratio = jnp.exp(x_logprobs - batch.reference_model_logprobs)
        clipped_ratio = jnp.clip(ratio, 1 - self.epsilon_low, 1 + self.epsilon_high)
        objective = jnp.minimum(advantages * clipped_ratio, advantages * ratio)
        clipped = (ratio < 1 - self.epsilon_low) | (ratio > 1 + self.epsilon_high)
        return jnp.sum(objective * mask), {
            "clip_frac": jnp.sum(clipped * mask),
            "advantage_mean": jnp.sum(advantages * mask),
        }


class PPOAdaptiveLoss(LossFunction):
    """PPO with length-adaptive GAE: lambda = 1 - 1 / (alpha * response length)."""

    def __init__(self, epsilon_low: float = 0.2, epsilon_high: float = 0.2, gamma: float = 1.0, alpha: float = 1.5):
        self.epsilon_low = epsilon_low
        self.epsilon_high = epsilon_high
        self.gamma = gamma
        self.alpha = alpha

    def compute_advantage(self, batch: RLBatch) -> Array:
        assert batch.values is not None, "PPO needs values on the batch from Critic.augment, set critic_config"
        lam = 1 - 1 / (self.alpha * jnp.maximum(batch.token_mask.sum(axis=1), 1))
        return compute_gae(batch.rewards, batch.values, batch.token_mask, self.gamma, lam)

    def compute_loss(self, x_logprobs: Array, advantages: Array, batch: RLBatch) -> tuple[Array, dict[str, Array]]:
        mask = batch.token_mask
        ratio = jnp.exp(x_logprobs - batch.reference_model_logprobs)
        clipped_ratio = jnp.clip(ratio, 1 - self.epsilon_low, 1 + self.epsilon_high)
        objective = jnp.minimum(advantages * clipped_ratio, advantages * ratio)
        clipped = (ratio < 1 - self.epsilon_low) | (ratio > 1 + self.epsilon_high)
        return jnp.sum(objective * mask), {
            "clip_frac": jnp.sum(clipped * mask),
            "advantage_mean": jnp.sum(advantages * mask),
        }


class DPPOLoss(PPOLoss):
    """DPPO: instead of clipping the ratio, mask tokens whose probability (not ratio) moved more than delta in the advantage's direction."""

    def __init__(self, delta: float = 0.2, gamma: float = 1.0, lam: float = 1.0):
        super().__init__(gamma=gamma, lam=lam)
        self.delta = delta

    def compute_loss(self, x_logprobs: Array, advantages: Array, batch: RLBatch) -> tuple[Array, dict[str, Array]]:
        mask = batch.token_mask
        ratio = jnp.exp(x_logprobs - batch.reference_model_logprobs)
        prob_diff = jnp.exp(x_logprobs) - jnp.exp(batch.reference_model_logprobs)
        clipped = jax.lax.stop_gradient(
            ((advantages > 0) & (prob_diff > self.delta)) | ((advantages < 0) & (-prob_diff > self.delta))
        )
        objective = (1 - clipped) * ratio * advantages
        return jnp.sum(objective * mask), {
            "clip_frac": jnp.sum(clipped * mask),
            "advantage_mean": jnp.sum(advantages * mask),
        }
