from collections.abc import Callable
from statistics import fmean
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import struct
from jaxtyping import Array, PyTree
from stax import staxLogger as logger

from src.model import KVCache, Model

from .config import InferenceConfig


class InferenceState(struct.PyTreeNode):
    next_token: Array
    kv_cache: KVCache
    key: Array
    seq_lens: Array
    stop_mask: Array
    end_of_think: Array
    out_tokens: Array
    out_logprobs: Array
    prompt_id: Array

    def slice(self, index: Array | int) -> "InferenceState":
        def slice_arg(arr: Array, axis: int = 0):
            return jax.lax.dynamic_slice_in_dim(arr, start_index=index, slice_size=1, axis=axis)

        return InferenceState(
            next_token=slice_arg(self.next_token),
            kv_cache=KVCache(
                k=jax.tree.map(lambda x: slice_arg(x, axis=1), self.kv_cache.k),
                v=jax.tree.map(lambda x: slice_arg(x, axis=1), self.kv_cache.v),
                length=slice_arg(self.kv_cache.length),
            ),
            key=self.key,
            seq_lens=slice_arg(self.seq_lens),
            stop_mask=slice_arg(self.stop_mask),
            end_of_think=slice_arg(self.end_of_think),
            out_tokens=slice_arg(self.out_tokens),
            out_logprobs=slice_arg(self.out_logprobs),
            prompt_id=slice_arg(self.prompt_id),
        )

    def sub(self, batch: "InferenceState", replace_index: Array | int) -> "InferenceState":
        new_batch = batch.slice(replace_index)
        index = jnp.argmax(self.stop_mask[:, 0])

        def replace(arr: Array, new_arr: Array, axis: int = 0) -> Array:
            return jax.lax.dynamic_update_slice_in_dim(arr, new_arr.astype(arr.dtype), index, axis=axis)

        return InferenceState(
            next_token=replace(self.next_token, new_batch.next_token),
            kv_cache=KVCache(
                k=jax.tree.map(lambda x, y: replace(x, y, axis=1), self.kv_cache.k, new_batch.kv_cache.k),
                v=jax.tree.map(lambda x, y: replace(x, y, axis=1), self.kv_cache.v, new_batch.kv_cache.v),
                length=replace(self.kv_cache.length, new_batch.kv_cache.length),
            ),
            key=self.key,
            seq_lens=replace(self.seq_lens, new_batch.seq_lens),
            stop_mask=replace(self.stop_mask, new_batch.stop_mask),
            end_of_think=replace(self.end_of_think, new_batch.end_of_think),
            out_tokens=replace(self.out_tokens, new_batch.out_tokens),
            out_logprobs=replace(self.out_logprobs, new_batch.out_logprobs),
            prompt_id=replace(self.prompt_id, new_batch.prompt_id),
        )

    @classmethod
    def get_default(
        cls, batch_size: int, seq_len: int, key: Array, kv_cache: KVCache, sharding: jax.NamedSharding
    ) -> "InferenceState":
        return cls(
            next_token=jnp.zeros((batch_size, 1), dtype=jnp.int32, out_sharding=sharding),
            kv_cache=kv_cache,
            key=key,
            seq_lens=jnp.zeros((batch_size,), dtype=jnp.int32, out_sharding=sharding),
            stop_mask=jnp.ones((batch_size, 1), dtype=jnp.bool, out_sharding=sharding),
            end_of_think=jnp.zeros((batch_size, 1), dtype=jnp.bool, out_sharding=sharding),
            out_tokens=jnp.zeros((batch_size, seq_len), dtype=jnp.int32, out_sharding=sharding),
            out_logprobs=jnp.zeros((batch_size, seq_len), dtype=jnp.float32, out_sharding=sharding),
            prompt_id=jnp.zeros((batch_size, 1), dtype=jnp.int32, out_sharding=sharding),
        )


class Reduction(NamedTuple):
    within_worker: Callable[[list[float]], float]
    across_workers: Callable[[list[float]], float]


DEFAULT_REDUCTION = Reduction(within_worker=fmean, across_workers=fmean)
INFERENCE_REDUCTIONS: dict[str, Reduction] = {
    "decode_tps": Reduction(within_worker=fmean, across_workers=sum),
    "decode_sps": Reduction(within_worker=fmean, across_workers=sum),
    "decode_steps": Reduction(within_worker=sum, across_workers=sum),
    "decode_steps_subbed": Reduction(within_worker=sum, across_workers=sum),
    "ready_rollouts": Reduction(within_worker=sum, across_workers=sum),
    "memory_in_use_gb": Reduction(within_worker=fmean, across_workers=max),
    "memory_peak_gb": Reduction(within_worker=fmean, across_workers=max),
    "memory_limit_gb": Reduction(within_worker=fmean, across_workers=max),
}


def inference_reduction(name: str) -> Reduction:
    return INFERENCE_REDUCTIONS.get(name, DEFAULT_REDUCTION)


def naive_sample(
    logits: Array, key: Array, *, temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None
) -> tuple[Array, Array]:
    """
    Sample the next token from the logits using temperature, top-k, and top-p sampling.
    Args:
        logits (Array): The logits from the model. Shape: [batch_size, vocab_size].
        key (Array): The random key for sampling.
    Returns:
        next_tokens (Array): The sampled next tokens. Shape: [batch_size, 1].
        next_logprobs (Array): The log probabilities of the sampled tokens. Shape: [batch_size, 1].
    """
    B, _T, V = logits.shape
    logits = logits[:, -1, :] / temperature

    if top_k:
        logits, base_indices = jax.lax.top_k(logits, top_k)
    else:
        base_indices = jnp.tile(jnp.arange(V), (B, 1))

    log_probs = jax.nn.log_softmax(logits, axis=-1)
    if top_p is not None:
        sort_idx = jnp.argsort(-log_probs, axis=-1)
        sorted_probs = jnp.take_along_axis(jnp.exp(log_probs), sort_idx, axis=-1)
        sorted_logits = jnp.take_along_axis(logits, sort_idx, axis=-1)

        mask = jnp.cumsum(sorted_probs, axis=-1) <= top_p
        mask = mask.at[:, 0].set(True)

        filtered_logits = jnp.where(mask, sorted_logits, -jnp.inf)

        logits = jnp.take_along_axis(filtered_logits, jnp.argsort(sort_idx, axis=-1), axis=-1)
        log_probs = jax.nn.log_softmax(logits, axis=-1)

    next_idx = jax.random.categorical(key, logits, axis=-1)[:, None]
    next_tokens = jnp.take_along_axis(base_indices, next_idx, axis=-1)
    next_logprobs = jnp.take_along_axis(log_probs, next_idx, axis=-1)

    return next_tokens, next_logprobs


def _maybe_force_eot(
    next_token: Array,  # [B, 1]
    next_log_prob: Array,  # [B, 1]
    end_of_think_mask: Array,  # [B, 1]
    seq_lens: Array,  # [B]
    *,
    reasoning_budget: int,
    token_sequence: list[int],
):
    think_token = token_sequence[-1]
    total_tokens = len(token_sequence)

    end_of_think_mask = end_of_think_mask | (next_token == think_token)
    interrupt_mask = jnp.zeros_like(end_of_think_mask)

    for t in range(total_tokens):
        # NOTE: only 1 token in the loop can be inserted at most since the equality is differnt
        # for each token
        insert_token = (seq_lens[:, None] + (total_tokens - t)) == reasoning_budget
        interrupt_mask = insert_token & ~end_of_think_mask
        next_token = jnp.where(interrupt_mask, token_sequence[t], next_token)
        next_log_prob = jnp.where(interrupt_mask, 0.0, next_log_prob)

    end_of_think_mask = end_of_think_mask | interrupt_mask

    return next_token, next_log_prob, end_of_think_mask


def _maybe_force_eos(
    next_token: Array,  # [B, 1]
    next_log_prob: Array,  # [B, 1]
    stop_mask: Array,  # [B, 1]
    seq_lens: Array,  # [B]
    *,
    max_seq_len: int,
    eos_token_id: int,
):
    # using seq_len + 1 since current seq len doesn't account for the new generated token mean the next token generationed
    # will be the the max seqn len and hence should be <eos>
    length_stop_mask = stop_mask | (seq_lens[:, None] + 1 >= max_seq_len)
    eos_stop_mask = next_token == eos_token_id
    stop_mask = eos_stop_mask | length_stop_mask

    # always set next token for the stop mask to be eos
    # if len_stop_mask is true then we want to force prob 1 (log = 0) to be eos
    # otherwise use the real gen prob
    next_token = jnp.where(stop_mask, eos_token_id, next_token)
    next_log_prob = jnp.where(length_stop_mask, 0, next_log_prob)

    return next_token, next_log_prob, stop_mask


def prefill(
    model: Model,
    config: InferenceConfig,
    input_tokens: Array,
    seq_lens: Array,
    params: PyTree,
    key: Array,
    prompt_id_offset: int,
    *,
    max_prefill_prompts: int,
    max_attention_length: int,
    pad_token: int,
    sharding: jax.NamedSharding,
    kv_cache_sharding: KVCache,
) -> tuple[InferenceState, Array]:
    logger.info(f"Compiling prefill for sequence length {input_tokens.shape[1]}", log_for_all=True)

    kv_cache_dtype = config.kv_cache_dtype
    next_key, key = jax.random.split(key)

    with jax.named_scope("prefill"):
        kv_cache = model.init_kv_cache(
            max_prefill_prompts,
            length=input_tokens.shape[1],
            dtype=kv_cache_dtype,
            sharding=kv_cache_sharding,
        )
        _hidden, out_cache = model.apply(
            params,
            x=input_tokens,
            sequence_lens=seq_lens - 1,
            kv_cache=kv_cache,
            apply_lm_head=False,
        )
        out_tokens = (
            jnp.ones((max_prefill_prompts, max_attention_length), dtype=jnp.int32, out_sharding=sharding) * pad_token
        )
        out_logprobs = jnp.zeros((max_prefill_prompts, max_attention_length), dtype=jnp.float32, out_sharding=sharding)

        out_tokens = jax.lax.dynamic_update_slice_in_dim(out_tokens, input_tokens, 0, axis=1)
        out_logprobs = jax.lax.dynamic_update_slice_in_dim(
            out_logprobs,
            -jnp.inf * jnp.ones(input_tokens.shape, dtype=jnp.float32, out_sharding=sharding),
            0,
            axis=1,
        )
        next_tokens = jnp.take_along_axis(input_tokens, seq_lens[:, None] - 1, axis=-1)

    state = InferenceState(
        next_token=next_tokens,
        seq_lens=seq_lens,
        kv_cache=out_cache,
        key=key,
        stop_mask=jnp.zeros((max_prefill_prompts, 1), dtype=bool, out_sharding=sharding),
        end_of_think=jnp.zeros((max_prefill_prompts, 1), dtype=bool, out_sharding=sharding),
        out_tokens=out_tokens,
        out_logprobs=out_logprobs,
        prompt_id=jnp.arange(input_tokens.shape[0], out_sharding=sharding)[:, None] + prompt_id_offset,
    )
    return state, next_key


def decode(
    model: Model,
    config: InferenceConfig,
    state: InferenceState,
    params: PyTree,
    *,
    eos_token: int,
    thinking_tokens: list[int],
) -> InferenceState:
    logger.info(f"Compiling decode step for attention length {state.kv_cache.max_len}", log_for_all=True)
    key, sample_key = jax.random.split(state.key)

    with jax.named_scope("fwd_pass"):
        logits, out_cache = model.apply(
            params,
            x=state.next_token,
            sequence_lens=state.seq_lens,
            kv_cache=state.kv_cache,
        )

    with jax.named_scope("sampling"):
        next_token, next_log_prob = naive_sample(
            logits,
            sample_key,
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
        )

    with jax.named_scope("masking"):
        end_of_think = state.end_of_think
        if config.reasoning_budget is not None:
            next_token, next_log_prob, end_of_think = _maybe_force_eot(
                next_token,
                next_log_prob,
                state.end_of_think,
                state.seq_lens,
                reasoning_budget=config.reasoning_budget,
                token_sequence=thinking_tokens,
            )

        next_token, next_log_prob, stop_mask = _maybe_force_eos(
            next_token,
            next_log_prob,
            state.stop_mask,
            state.seq_lens,
            max_seq_len=config.max_seq_len,
            eos_token_id=eos_token,
        )

    rows = jnp.arange(state.out_tokens.shape[0])
    write_index = out_cache.length
    out_tokens = state.out_tokens.at[rows, write_index].set(next_token[:, 0])
    out_logprobs = state.out_logprobs.at[rows, write_index].set(next_log_prob[:, 0])

    return InferenceState(
        next_token=next_token,
        kv_cache=out_cache,
        key=key,
        seq_lens=state.seq_lens + 1,
        stop_mask=stop_mask,
        end_of_think=end_of_think,
        out_tokens=out_tokens,
        out_logprobs=out_logprobs,
        prompt_id=state.prompt_id,
    )
