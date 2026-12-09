import jax.numpy as jnp
from jaxtyping import Array

from src.base.sharding import ShardingSpec, act_constrain


def embedding_lookup(embedding_table: Array, x: Array) -> Array:
    embedding_table = act_constrain(embedding_table, ShardingSpec.ROW_PARALLEL)
    x = jnp.take(embedding_table.astype(jnp.float32), x, axis=0)
    x = act_constrain(x, ShardingSpec.TP_IN)
    return act_constrain(x, ShardingSpec.ACT)
