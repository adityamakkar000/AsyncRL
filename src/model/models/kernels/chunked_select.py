import functools

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ...sharding import ShardingSpec, act_constrain

Residuals = tuple[Array, Array, Array]


def make_chunks(B: int, chunk_size: int) -> int:
    assert B % chunk_size == 0, "B must be divisible by chunk_size"
    num_chunks = B // chunk_size
    return num_chunks


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def fused_linear_selection(h: Array, W: Array, targets: Array, chunk_size: int = 1024) -> Array:
    return _fwd(h, W, targets, chunk_size)[0]


def _fwd(h: Array, W: Array, targets: Array, chunk_size: int) -> tuple[Array, Residuals]:
    B, D = h.shape
    _, _V = W.shape
    chunk_size = min(chunk_size, B)
    num_chunks = make_chunks(B, chunk_size)

    h = act_constrain(h, ShardingSpec.FLAT)
    targets = act_constrain(targets, ShardingSpec.FLAT)

    h = h.reshape(num_chunks, chunk_size, D)
    targets = targets.reshape(num_chunks, chunk_size)

    chunked_hidden_inputs = act_constrain(h, spec=ShardingSpec.CHUNK_BATCH)  # num_chunks, chunk_size, D
    chunked_targets = act_constrain(targets, spec=ShardingSpec.CHUNK_BATCH)  # num_chunks, chunk_size
    W_gather = act_constrain(W, spec=ShardingSpec.COLUMN_PARALLEL)

    chunked_hidden_inputs, W_gather = jax.tree.map(lambda x: x.astype(jnp.float32), (chunked_hidden_inputs, W_gather))

    def body_fn(_carry: None, chunk: tuple[Array, Array]) -> tuple[None, Array]:
        hidden_chunk, target_chunk = chunk

        logits_chunked = hidden_chunk @ W_gather  # chunk_size x V
        logits_chunked = act_constrain(logits_chunked, ShardingSpec.CHUNK_ACT)

        log_softmax = jax.nn.log_softmax(logits_chunked, axis=-1)  # chunk_size x V
        target_log_probs = jnp.take_along_axis(log_softmax, target_chunk[:, None], axis=-1)[:, 0]  # chunk_size
        target_log_probs = act_constrain(target_log_probs, ShardingSpec.FLAT)

        return None, target_log_probs

    _, chunked_output = jax.lax.scan(body_fn, None, (chunked_hidden_inputs, chunked_targets))  # num_chunks x chunk_size
    output = chunked_output.reshape(B)  # (B,)
    output = act_constrain(output, ShardingSpec.FLAT)

    return output, (chunked_hidden_inputs, W_gather, chunked_targets)


def _bwd(chunk_size: int, residuals: Residuals, dy: Array) -> tuple[Array, Array, np.ndarray]:
    chunked_hidden_inputs, W_gather, chunked_targets = residuals
    num_chunks, chunk_size, D = chunked_hidden_inputs.shape
    _, V = W_gather.shape

    dy = act_constrain(dy, ShardingSpec.FLAT)
    dy = dy.astype(jnp.float32).reshape(num_chunks, chunk_size)
    chunked_dy = act_constrain(dy, spec=ShardingSpec.CHUNK_BATCH)

    def body(dW: Array, chunk: Residuals) -> tuple[Array, Array]:
        hidden_chunk, target_chunk, dy_chunk = chunk
        logits_chunked = hidden_chunk @ W_gather  # chunk_size x V
        logits_chunked = act_constrain(logits_chunked, ShardingSpec.CHUNK_ACT)

        p = jax.nn.softmax(logits_chunked, axis=-1)  # chunk_size x V
        onehot = jax.nn.one_hot(target_chunk, V, dtype=p.dtype)
        dz = dy_chunk[:, None] * (onehot - p)  # chunk_size x V
        dz = act_constrain(dz, ShardingSpec.CHUNK_ACT)

        dh_chunk = dz @ W_gather.T  # chunk_size x D
        dh_chunk = act_constrain(dh_chunk, ShardingSpec.FLAT)

        dW = dW + hidden_chunk.T @ dz  # D x V
        dW = act_constrain(dW, ShardingSpec.COLUMN_PARALLEL)

        return dW, dh_chunk

    dW, chunked_dh = jax.lax.scan(
        body,
        act_constrain(jnp.zeros_like(W_gather, dtype=jnp.float32), ShardingSpec.COLUMN_PARALLEL),
        (chunked_hidden_inputs, chunked_targets, chunked_dy),
    )

    dh = chunked_dh.reshape(-1, D)  # (B, D)
    dh = act_constrain(dh, ShardingSpec.FLAT)
    d_targets = np.zeros((num_chunks * chunk_size,), jax.dtypes.float0)
    return dh, dW, d_targets


fused_linear_selection.defvjp(_fwd, _bwd)
