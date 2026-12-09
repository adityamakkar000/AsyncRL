from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import stax
from flax.linen.summary import tabulate
from hydra.utils import instantiate
from jax.sharding import Sharding
from jaxtyping import Array, PyTree
from omegaconf import DictConfig
from optax import GradientTransformation
from stax import HFModelBase
from stax import staxLogger as logger
from stax.sharding import ModelSharding
from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from src.base.sharding import MeshConfig, mesh_size
from src.base.utils import check

from .config import BaseModel, KVCache, ModelConfig
from .models.kernels import fused_linear_selection
from .models.layers.transformer import ValueHead
from .utils import convert_dtype, get_lm_head_weights

shardingType = PyTree[Sharding] | None


class Model(HFModelBase):
    def __init__(self, config: DictConfig | ModelConfig, mesh_config: MeshConfig | None = None):
        self.config = config
        self.model: BaseModel = instantiate(config.model_args)
        assert isinstance(self.model, BaseModel), (
            f"Expected model to be an instance of BaseModel, got {type(self.model)}"
        )
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(config.hf_model_name)
        eos_token = self.tokenizer.eos_token_id
        assert isinstance(eos_token, int), f"tokenizer has no eos_token_id: {self.tokenizer}"
        pad_token = self.tokenizer.pad_token_id
        self.eos_token: int = eos_token
        self.pad_token: int = pad_token if isinstance(pad_token, int) else eos_token
        if mesh_config is not None:
            self.validate_model(mesh_config)

    def validate_model(self, mesh_config: MeshConfig):
        tp = mesh_config.tp_group_size
        ulysses = mesh_config.cp_ulysses_group_size
        cp = ulysses * mesh_config.cp_ring_group_size
        check(
            self.num_kv_heads % (ulysses * tp) == 0,
            f"ulysses * tp must divide num_kv_heads, got {ulysses=}, {tp=} and {self.num_kv_heads}",
        )
        check(
            self.sequence_len % (cp * tp) == 0,
            f"cp * tp must divide model sequence_len, got {cp=}, {tp=} and {self.sequence_len}",
        )
        check(self.ff_dim % tp == 0, f"tp must divide ff_dim, got {tp=} and {self.ff_dim}")
        check(self.num_vocab % tp == 0, f"tp must divide num_vocab, got {tp=} and {self.num_vocab}")

    def decode_tokens(self, tokens: Any, skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)

    def _init_model(self, rng: Array, tx: GradientTransformation | None) -> PyTree:
        batch = mesh_size()
        x = jnp.ones((batch, self.sequence_len), jnp.int32)
        sequence_lens = jnp.ones((batch,), jnp.int32)
        params = self.model.init(rngs=rng, x=x, sequence_lens=sequence_lens, kv_cache=None)["params"]
        return {"params": params, "opt_state": tx.init(params) if tx else None}

    def init_state(self, rng: Array, sharding: stax.Shardings, tx: GradientTransformation | None = None) -> PyTree:
        out_state = super().init_state(rng, sharding, tx)
        logger.info(jax.tree.map(lambda x: (x.shape, x.sharding.spec), out_state["params"]))
        out_state["params"] = self.load_pretrained(out_state["params"])

        batch = mesh_size()
        table = tabulate(self.model, rngs=jax.random.PRNGKey(0), depth=1)
        logger.info(
            table(
                x=np.ones((batch, self.sequence_len), np.int32),
                sequence_lens=np.ones((batch,), np.int32),
                kv_cache=None,
            )
        )
        return out_state

    def init_kv_cache(self, batch_size: int, length: int, sharding: KVCache, dtype: str = "bfloat16") -> KVCache:
        if length > self.sequence_len:
            raise ValueError(f"Requested KV cache length {length} exceeds maximum of {self.sequence_len}")
        n_layers, n_kv_heads, head_dim = self.model.kv_shape
        shape = (n_layers, batch_size, n_kv_heads, length, head_dim)
        return KVCache.init_sharded_cache(shape, convert_dtype(dtype), sharding)

    def load_pretrained(self, params: PyTree) -> PyTree:
        ckpt = self.config.checkpoint
        if ckpt is None:
            return self.load_from_hf(params, self.config.hf_model_name)
        return self.restore_params(ckpt.path, params, ckpt.key)

    def restore_params(self, path: str, params: PyTree, key: str, on_host: bool = False) -> PyTree:
        checkpointer = ocp.PyTreeCheckpointer()
        saved = checkpointer.metadata(f"{path}/state").item_metadata
        assert saved is not None, f"no tree metadata in checkpoint {path}"
        check(key in saved.tree, f"{key} not in checkpoint {path}, found {list(saved.tree)}")
        if missing := set(params) - set(saved.tree[key]["params"]):
            logger.warning(f"{missing} not in checkpoint {path}, keeping their init")
        if on_host:
            # use np.ndarray to load on CPU from sharded arrays (https://github.com/google/orbax/issues/648)
            restore_args = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), params)
        else:
            restore_args = ocp.checkpoint_utils.construct_restore_args(params)
        restored = checkpointer.restore(
            f"{path}/state",
            args=ocp.args.PyTreeRestore(
                {key: {"params": params}}, restore_args={key: {"params": restore_args}}, partial_restore=True
            ),
        )
        return restored[key]["params"]

    def load_from_hf(self, params: PyTree, model_name: str) -> PyTree:
        return self.model.load_from_hf(params, model_name)

    def save_hf(self, path: str, params: PyTree) -> None:
        self.model.save_to_hf(path, params, self.config.hf_model_name)

    def __call__(
        self,
        params: PyTree,
        *,
        x: Array,
        sequence_lens: Array,
        kv_cache: KVCache | None = None,
        apply_lm_head: bool = True,
    ) -> tuple[Array, KVCache]:
        logits, cache = self.model.apply(params, x, sequence_lens, kv_cache, apply_lm_head)

        return logits, cache  # type: ignore

    def hidden_states(self, params: PyTree, tokens: Array, seq_lens: Array) -> Array:
        """
        Final hidden states of the model, before the lm head.
        Args:
            params: Model parameters.
            tokens: Input tokens of shape (B, T).
            seq_lens: Sequence lengths of shape (B,).
        Returns:
            hidden: Hidden states of shape (B, T, D).
        """
        hidden, _ = self.model.apply(
            {"params": params}, x=tokens, sequence_lens=seq_lens, kv_cache=None, apply_lm_head=False
        )
        return hidden

    def logprobs_from_hidden(self, params: PyTree, hidden: Array, tokens: Array) -> Array:
        """
        Log probability of each target token, computed in chunks of fused_chunk_size (one chunk if None).
        Args:
            params: Model parameters.
            hidden: Hidden states of shape (B, T, D).
            tokens: Input tokens of shape (B, T).
        Returns:
            x_logprobs: Log probabilities of shape (B, T - 1).
        """
        B, T, D = hidden.shape
        chunk_size = self.config.fused_chunk_size or B * T
        flat_targets = jnp.roll(tokens, -1, axis=-1).reshape(B * T)
        weights = get_lm_head_weights(params)  # D, V
        logprobs = fused_linear_selection(hidden.reshape(B * T, D), weights, flat_targets, chunk_size)
        return logprobs.reshape(B, T)[:, :-1]

    def get_logprobs(self, params: PyTree, tokens: Array, seq_lens: Array) -> Array:
        return self.logprobs_from_hidden(params, self.hidden_states(params, tokens, seq_lens), tokens)

    def get_values(self, params: PyTree, tokens: Array, seq_lens: Array) -> Array:
        assert self.is_value_model, "value model is needed for values"
        values, _ = self.model.apply({"params": params}, x=tokens, sequence_lens=seq_lens, kv_cache=None)
        return values[:, :-1]

    def apply(
        self,
        params: PyTree,
        *,
        x: Array,
        sequence_lens: Array,
        kv_cache: KVCache | None = None,
        apply_lm_head: bool = True,
    ) -> tuple[Array, KVCache]:
        """
        Forward pass of the model
        Args:
            params: Model parameters.
            x: Input tokens of shape (B, T).
            sequence_lens: Sequence lengths of shape (B,).
            kv_cache: Optional list of KVCache for each layer.
        Returns:
            logits: Output logits of shape (B, T, vocab_size)
            out_cache: Optional list of KVCache for each layer if kv_cache was provided.
        """
        return self(params, x=x, sequence_lens=sequence_lens, kv_cache=kv_cache, apply_lm_head=apply_lm_head)

    @property
    def is_value_model(self) -> bool:
        return isinstance(self.model, ValueHead)

    @property
    def sequence_len(self) -> int:
        return self.model.seq_len

    @property
    def num_vocab(self) -> int:
        return self.model.num_vocab

    @property
    def ff_dim(self) -> int:
        return self.model.ff_dim

    @property
    def num_kv_heads(self) -> int:
        return self.model.num_kv_heads

    @property
    def weight_shard_fn(self) -> Callable[[str, Array], ModelSharding]:
        return self.model.weight_shard_fn
