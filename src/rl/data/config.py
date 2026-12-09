from dataclasses import dataclass
from typing import Any, cast

import jax
import numpy as np
from flax import struct
from stax.sharding import DataSharding

from src.data.config import Sample, Score, Split


class RLBatch(struct.PyTreeNode):
    tokens: jax.Array  # [B, max_seq_len] where B = P * G, P = num prompts, G = group size
    reference_model_logprobs: jax.Array  # [B, max_seq_len] logprobs of sampled token
    seq_lens: jax.Array  # [B] length of sequences (excluding padding)
    rewards: jax.Array  # [B] reward of each sequence
    group_mean: jax.Array  # [B] mean reward for sequence's group
    group_std: jax.Array  # [B] std of reward for sequence's group
    token_mask: jax.Array  # [B, T] mask for applying rl
    values: jax.Array | None = None

    @classmethod
    def get_test_batch(cls, batch_size: int, max_seq_len: int) -> "RLBatch":
        return cls.from_numpy(
            tokens=np.zeros((batch_size, max_seq_len), dtype=np.int32),
            reference_model_logprobs=np.zeros((batch_size, max_seq_len), dtype=np.float32),
            seq_lens=np.zeros((batch_size,), dtype=np.int32),
            rewards=np.zeros((batch_size,), dtype=np.float32),
            group_mean=np.zeros((batch_size,), dtype=np.float32),
            group_std=np.ones((batch_size,), dtype=np.float32),
            token_mask=np.zeros((batch_size, max_seq_len), dtype=np.bool),
        )

    @classmethod
    def data_sharding(cls) -> "RLBatch":
        token, sequence = DataSharding(dp=0, cp=1), DataSharding(dp=0)
        return cls(
            tokens=token,  # type: ignore
            reference_model_logprobs=token,  # type: ignore
            seq_lens=sequence,  # type: ignore
            rewards=sequence,  # type: ignore
            group_mean=sequence,  # type: ignore
            group_std=sequence,  # type: ignore
            token_mask=token,  # type: ignore
            values=token,  # type: ignore
        )

    @classmethod
    def from_numpy(
        cls,
        tokens: np.ndarray,
        reference_model_logprobs: np.ndarray,
        seq_lens: np.ndarray,
        rewards: np.ndarray,
        group_mean: np.ndarray,
        group_std: np.ndarray,
        token_mask: np.ndarray,
    ) -> "RLBatch":
        return cls(
            **jax.tree.map(
                lambda x: cast(jax.Array, x),
                {
                    "tokens": tokens,
                    "reference_model_logprobs": reference_model_logprobs,
                    "seq_lens": seq_lens,
                    "rewards": rewards,
                    "group_mean": group_mean,
                    "group_std": group_std,
                    "token_mask": token_mask,
                },
            )
        )

    def shift_by_one(self) -> "RLBatch":
        return self.replace(
            tokens=self.tokens[:, 1:],
            reference_model_logprobs=self.reference_model_logprobs[:, 1:],
            token_mask=self.token_mask[:, 1:],
            values=None if self.values is None else self.values[:, 1:],
        )


@dataclass
class InferenceRollout:
    sample: Sample
    rollout_strs: list[str]
    rollout_tokens: list[np.ndarray]
    rollout_logprobs: list[np.ndarray]
    weight_iteration: list[int]

    def __len__(self):
        assert len(self.rollout_logprobs) == len(self.rollout_tokens), (
            "rollout_logprobs and rollout_tokens must have the same length"
        )
        return len(self.rollout_tokens)

    def publish(self, queues: Any) -> None:
        out = queues.eval_rollout_queue if self.sample.split == Split.EVAL else queues.rollout_queue
        out.put(self)

    @property
    def n_rollouts(self) -> int:
        return self.sample.n_rollouts

    @property
    def lag(self) -> int:
        return min(self.weight_iteration) if self.weight_iteration else 0


@dataclass
class ScoredRollout:
    rollout: InferenceRollout
    scores: list[Score]

    @property
    def rewards(self) -> np.ndarray:
        return np.array([score.reward for score in self.scores], dtype=np.float32)

    @property
    def zero_variance(self) -> bool:
        return len({score.reward for score in self.scores}) == 1
