import abc
import re
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax import struct
from jaxtyping import Array, PyTree
from omegaconf import MISSING
from stax.sharding import ModelSharding
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from .utils import dequantize, get_torch_weights_to_jax, quantize, save_to_hf


class Int8Array(struct.PyTreeNode):
    value: jax.Array
    scale: jax.Array

    @classmethod
    def quantize(cls, x: jax.Array) -> "Int8Array":
        return cls(*quantize(x))

    def dequantize(self, dtype: jnp.dtype = jnp.bfloat16) -> jax.Array:
        return dequantize(self.value, self.scale, dtype)

    @property
    def dtype(self) -> jnp.dtype:
        return jnp.dtype(jnp.int8)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.value.shape

    @property
    def shape_and_dtype(self) -> PyTree[jax.ShapeDtypeStruct]:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), (self))


class KVCache(struct.PyTreeNode):
    k: Array | Int8Array  # [l,b,h,t,d]
    v: Array | Int8Array
    length: Array

    def prefill(self, layer: Array, k: Array, v: Array) -> "KVCache":
        def _update_cache(cache: Array | Int8Array, new: Array) -> Array | Int8Array:
            update = Int8Array.quantize(new) if isinstance(cache, Int8Array) else new
            return jax.tree.map(
                lambda c, n: jax.lax.dynamic_update_slice(c, n[None].astype(c.dtype), (layer,) + (0,) * (c.ndim - 1)),
                cache,
                update,
            )

        return self.replace(k=_update_cache(self.k, k), v=_update_cache(self.v, v))

    @classmethod
    def init_sharded_cache(
        cls, shape: tuple[int, int, int, int, int], dtype: jnp.dtype, sharding: "KVCache"
    ) -> "KVCache":
        def cache(out_sharding):
            value = jnp.zeros(shape, dtype=dtype, out_sharding=out_sharding)
            if dtype != jnp.int8:
                return value
            return Int8Array(value=value, scale=jnp.zeros(shape[:-1], dtype=jnp.bfloat16, out_sharding=out_sharding))

        @jax.jit
        def init():
            length = jnp.zeros(shape[1], dtype=jnp.int32, out_sharding=sharding.length)  # type: ignore
            return cls(k=cache(sharding.k), v=cache(sharding.v), length=length)

        return init()

    @property
    def max_len(self) -> int:
        return self.k.shape[-2]

    @property
    def is_quantized(self) -> bool:
        return isinstance(self.k, Int8Array)

    @property
    def dtype(self) -> jnp.dtype:
        return self.k.dtype

    @property
    def shape_dtype(self):
        if isinstance(self.k, Int8Array):
            return self.k.shape_and_dtype
        return jax.ShapeDtypeStruct(self.k.shape, self.dtype)


class AttentionMask(NamedTuple):
    q_segment_ids: Array
    k_segment_ids: Array


class RopeMatrix(NamedTuple):
    sin: Array
    cos: Array


@dataclass
class CheckpointConfig:
    path: str = MISSING
    key: str = "actor"


@dataclass
class ModelConfig:
    hf_model_name: str
    model_args: dict[str, Any] = MISSING
    fused_chunk_size: int | None = 1024
    checkpoint: CheckpointConfig | None = None


class BaseModel(abc.ABC, nn.Module):
    @staticmethod
    def get_chat_template(system_prompt: str | None, prompt: str) -> list[dict[str, str]]:
        system = [{"role": "system", "content": system_prompt}] if system_prompt else []
        return [*system, {"role": "user", "content": prompt}]

    @classmethod
    def apply_chat_template(
        cls, tokenizer: PreTrainedTokenizerBase, system_prompt: str | None, prompt: str, enable_thinking: bool = True
    ) -> list[int]:
        tokens = tokenizer.apply_chat_template(
            cls.get_chat_template(system_prompt, prompt),
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            tokenize=True,
            return_dict=False,
        )
        return cast(list[int], tokens)

    def load_from_hf(self, params: PyTree, model_name: str) -> PyTree:
        return get_torch_weights_to_jax(params, model_name, self.hf_mapping)

    def save_to_hf(self, path: str, params: PyTree, model_name: str) -> None:
        params = dict(params)
        stacked = params.pop("Block")
        n_layers = jax.tree.leaves(stacked)[0].shape[0]
        for i in range(n_layers):
            params[f"Block_{i}"] = jax.tree.map(lambda p, i=i: p[i], stacked)
        save_to_hf(path, params, model_name, self.reverse_hf_mapping)

    @staticmethod
    def weight_shard_fn(path: str, param: Array) -> ModelSharding:
        if param.ndim < 2:
            return ModelSharding(None, None)
        if re.search(r"\['Block'\]", path):
            if param.ndim < 3:
                return ModelSharding(None, None)
            row_parallel = re.search(r"\['(GroupedQueryAttention_0'\]\['Dense_3|FeedForward_0'\]\['Dense_2)'\]", path)
            return ModelSharding(fsdp=2, tp=1) if row_parallel else ModelSharding(fsdp=1, tp=2)
        if re.search(r"\['token_emb'\]", path):
            return ModelSharding(fsdp=1, tp=0)
        return ModelSharding(fsdp=0, tp=1)

    @abc.abstractmethod
    def __call__(self, x: Array, sequence_lens: Array, kv_cache: KVCache | None = None) -> tuple[Array, KVCache | None]:
        pass

    @property
    @abc.abstractmethod
    def seq_len(self) -> int:
        pass

    @property
    @abc.abstractmethod
    def kv_shape(self) -> tuple[int, int, int]:
        pass

    @property
    @abc.abstractmethod
    def num_vocab(self) -> int:
        pass

    @property
    @abc.abstractmethod
    def ff_dim(self) -> int:
        pass

    @property
    @abc.abstractmethod
    def num_kv_heads(self) -> int:
        pass

    @property
    @abc.abstractmethod
    def hf_mapping(self):
        pass

    @property
    @abc.abstractmethod
    def reverse_hf_mapping(self):
        pass
