import jax.numpy as jnp
from flax import linen as nn
from jaxtyping import Array

from src.base.sharding import ShardingSpec, act_constrain


class FeedForward(nn.Module):
    model_dim: int
    d_ff: int
    activation_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x: Array):
        x = act_constrain(x, ShardingSpec.TP_IN)
        gate = nn.silu(nn.Dense(features=self.d_ff, use_bias=False, dtype=self.activation_dtype)(x))
        gate = act_constrain(gate, ShardingSpec.TP_UP)

        up = nn.Dense(features=self.d_ff, use_bias=False, dtype=self.activation_dtype)(x)
        up = act_constrain(up, ShardingSpec.TP_UP)

        h = up * gate

        out = nn.Dense(features=self.model_dim, use_bias=False, dtype=self.activation_dtype)(h)
        out = act_constrain(out, ShardingSpec.ACT)

        return out
