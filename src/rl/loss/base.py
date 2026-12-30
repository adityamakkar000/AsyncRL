import abc
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree

from src.model import Model

from ...base.loss import BaseLoss
from ..data import RLBatch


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

    def __call__(self, model: Model, params: PyTree, batch: RLBatch, train: bool = True) -> tuple[Array, PyTree]:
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
