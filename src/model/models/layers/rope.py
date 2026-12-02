from collections.abc import Callable

import jax.numpy as jnp
from jaxtyping import Array

from ...config import RopeMatrix

RopeCorrection = Callable[[Array], Array]


def no_correction(freq: Array) -> Array:
    return freq


def get_rope_matrix(
    pos: Array,
    head_dim: int,
    rope_base: int,
    correction: RopeCorrection = no_correction,
    dtype: jnp.dtype = jnp.float32,
    scale: float = 1.0,
) -> RopeMatrix:
    freq = jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim
    theta = correction(1.0 / (rope_base**freq))
    inp = pos.astype(jnp.float32)[:, None, :, None] * theta
    return RopeMatrix((jnp.sin(inp) * scale).astype(dtype), (jnp.cos(inp) * scale).astype(dtype))


def apply_rope(x: Array, sin: Array, cos: Array) -> Array:
    *_, C = x.shape
    x1, x2 = x[..., : C // 2], x[..., C // 2 :]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
