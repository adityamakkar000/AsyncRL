from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from stax.sharding import AXIS_NAMES

from src.base.sharding import BATCH_AXES, CONTEXT_AXES, ShardingSpec, act_constrain

Residuals = tuple[Array, Array, Array]


def make_chunks(B: int, chunk_size: int) -> int:
    assert B % chunk_size == 0, "B must be divisible by chunk_size"
    num_chunks = B // chunk_size
    return num_chunks


def dist_softmax(logits: Array) -> Array:
    max_logit_local = jnp.max(logits, axis=-1, keepdims=True)
    max_logit = jax.lax.pmax(max_logit_local, axis_name=AXIS_NAMES.TP)

    exp_logits = jnp.exp(logits - max_logit)

    local_sum = jnp.sum(exp_logits, axis=-1, keepdims=True)
    global_sum = jax.lax.psum(local_sum, axis_name=AXIS_NAMES.TP)
    p = exp_logits / global_sum

    return p


@partial(jax.custom_vjp, nondiff_argnums=(3,))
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
    num_chunks, chunk_size, d = chunked_hidden_inputs.shape
    _d, V = W_gather.shape

    dy = act_constrain(dy, ShardingSpec.FLAT)
    dy = dy.astype(jnp.float32).reshape(num_chunks, chunk_size)
    chunked_dy = act_constrain(dy, spec=ShardingSpec.CHUNK_BATCH)

    @partial(
        jax.shard_map,
        in_specs=(*(ShardingSpec.CHUNK_BATCH.pspec,) * 3, ShardingSpec.COLUMN_PARALLEL.pspec),
        out_specs=(ShardingSpec.CHUNK_GRAD.pspec, ShardingSpec.CHUNK_BATCH.pspec),
    )
    def compute_backward(chunked_hidden_inputs, chunked_targets, chunked_dy, W_gather):
        TP_index = jax.lax.axis_index(AXIS_NAMES.TP)
        TP_size = jax.lax.axis_size(AXIS_NAMES.TP)
        local_v = V // TP_size

        dW_local = jnp.zeros((d, local_v), dtype=jnp.float32)
        dW_local = jax.lax.pvary(dW_local, (*BATCH_AXES, *CONTEXT_AXES, AXIS_NAMES.TP))

        def body(dW: Array, chunk: Residuals, *, W_gather: Array) -> tuple[Array, Array]:
            hidden_chunk, target_chunk, dy_chunk = chunk
            logits_chunked = hidden_chunk @ W_gather  # chunk_size // BATCH_SIZE x V  // TP

            p = dist_softmax(logits_chunked)
            local_target_chunk = target_chunk - TP_index * local_v
            onehot = jax.nn.one_hot(local_target_chunk, local_v, dtype=p.dtype)
            dz = dy_chunk[:, None] * (onehot - p)  # chunk_size // batch x V // TP

            dh_chunk = dz @ W_gather.T  # chunk_size // batch x D: U: {TP}
            dW = dW + hidden_chunk.T @ dz  # D x V // TP : U: {BATCH_DIMS}

            return dW, dh_chunk

        dW_local, chunked_dh_local = jax.lax.scan(
            partial(body, W_gather=W_gather), dW_local, (chunked_hidden_inputs, chunked_targets, chunked_dy)
        )  # [local_d, local_v]: U:{FSDP}, [n_chunks, chunk_size // BATCH_DIMS, d]

        dW = jax.lax.psum_scatter(dW_local, axis_name=AXIS_NAMES.FSDP, scatter_dimension=0, tiled=True)
        dW = jax.lax.psum(dW, (AXIS_NAMES.DP, AXIS_NAMES.CP_RING, AXIS_NAMES.CP_ULYSSES))

        dh = jax.lax.psum(chunked_dh_local, AXIS_NAMES.TP)

        return dW, dh

    dW, chunked_dh = compute_backward(chunked_hidden_inputs, chunked_targets, chunked_dy, W_gather)
    dh = chunked_dh.reshape(-1, d)
    dh = act_constrain(dh, ShardingSpec.FLAT)

    d_targets = np.zeros((num_chunks * chunk_size,), jax.dtypes.float0)

    return dh, dW, d_targets


fused_linear_selection.defvjp(_fwd, _bwd)
