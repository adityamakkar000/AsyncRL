import jax
import jax.numpy as jnp
from flax import linen as nn
from jaxtyping import Array

from src.base.sharding import ShardingSpec, act_constrain

from ...config import AttentionMask, BaseModel, KVCache
from .block import RematBlock
from .embedding import embedding_lookup
from .norm import RMSNorm
from .rope import RopeCorrection, get_rope_matrix, no_correction


class Transformer(BaseModel):
    vocab_size: int
    sequence_len: int
    model_dim: int
    d_ff: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    n_layers: int
    rope_base: int
    dtype: jnp.dtype = jnp.float32
    tie_weights: bool = False
    qk_norm: bool = False
    rms_eps: float = 1e-6
    rope_correction: RopeCorrection = no_correction

    @nn.compact
    def __call__(
        self,
        x: Array,  # [B, T]
        sequence_lens: jax.Array,  # [B, ]
        kv_cache: KVCache | None = None,
        apply_lm_head: bool = True,
    ) -> tuple[Array, KVCache | None]:
        B, T = x.shape
        x = act_constrain(x, ShardingSpec.TOKEN)

        embed_layer = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.model_dim,
            dtype=jnp.float32,
            name="token_emb",
        )
        x = embedding_lookup(embed_layer.embedding, x)

        t_start = kv_cache.length if kv_cache else jnp.zeros((B,), dtype=jnp.int32)

        pos = jnp.arange(T)[None, :]
        shifted_pos = pos + t_start[:, None]

        masks = AttentionMask(
            q_segment_ids=shifted_pos < sequence_lens[:, None],
            k_segment_ids=pos < sequence_lens[:, None],
        )
        masks = act_constrain(masks, ShardingSpec.BATCH)

        rope_matrix = get_rope_matrix(
            shifted_pos, self.head_dim, self.rope_base, self.rope_correction, dtype=self.dtype
        )
        rope_matrix = act_constrain(rope_matrix, ShardingSpec.ROPE)

        ScanBlock = nn.scan(
            RematBlock,
            variable_axes={"params": 0},
            split_rngs={"params": True},
            in_axes=(nn.broadcast, nn.broadcast, 0),  # pyright: ignore[reportArgumentType]
            length=self.n_layers,
            unroll=self.n_layers if kv_cache is not None else 1,
        )

        (x, out_cache), _ = ScanBlock(
            model_dim=self.model_dim,
            d_ff=self.d_ff,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            activation_dtype=self.dtype,
            qk_norm=self.qk_norm,
            rms_eps=self.rms_eps,
            name="Block",
        )((x, kv_cache), masks, rope_matrix, jnp.arange(self.n_layers, dtype=jnp.int32))

        if out_cache is not None:
            assert kv_cache is not None
            out_cache = out_cache.replace(length=kv_cache.length + 1 if T == 1 else sequence_lens)

        x = RMSNorm(activation_dtype=self.dtype, eps=self.rms_eps)(x)
        x = act_constrain(x, ShardingSpec.TP_IN)

        if apply_lm_head:
            x = self.head(x, embed_layer)

        return x.astype(jnp.float32), out_cache

    def head(self, x: Array, embed_layer: nn.Embed) -> Array:
        if self.tie_weights:
            x = embed_layer.attend(x)
        else:
            x = nn.Dense(features=self.vocab_size, use_bias=False, dtype=jnp.float32, name="Lm_Head")(x)
        return act_constrain(x, ShardingSpec.TP_UP)

    @property
    def seq_len(self) -> int:
        return self.sequence_len

    @property
    def kv_shape(self):
        return (self.n_layers, self.n_kv_heads, self.head_dim)

    @property
    def num_vocab(self) -> int:
        return self.vocab_size

    @property
    def ff_dim(self) -> int:
        return self.d_ff

    @property
    def num_kv_heads(self) -> int:
        return self.n_kv_heads


class ValueHead:
    def head(self, x: Array, embed_layer: nn.Embed) -> Array:
        values = nn.Dense(
            features=1, use_bias=False, dtype=jnp.float32, name="value_head", kernel_init=jax.nn.initializers.zeros
        )(x)[..., 0]
        values = act_constrain(values, ShardingSpec.TOKEN)
        return values
