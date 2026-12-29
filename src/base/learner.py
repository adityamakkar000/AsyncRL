import abc
from collections.abc import Callable
from functools import partial

import jax
import optax
import stax
from hydra.utils import instantiate
from jax.sharding import Mesh
from jaxtyping import Array, PyTree
from stax.fn import get_steps_fn

from src.model import Model

from .config import BaseTrainerConfig, LearnerConfig
from .loss import BaseLoss
from .utils import check, to_steps, track_grad_norm


class Learner(abc.ABC):
    learner_id: str

    def __init__(
        self,
        config: BaseTrainerConfig,
        learner_config: LearnerConfig,
        mesh: Mesh,
        data_shardings: stax.DataShardings,
    ):
        self.config = config
        self.learner_config = learner_config
        self.loss = instantiate(learner_config.loss_config)
        check(isinstance(self.loss, BaseLoss), f"loss_config must instantiate a BaseLoss, got {type(self.loss)}")
        self.model = Model(learner_config.model_config, config.sharding_config.mesh_config)
        self.tx = self.build_tx()

        self.params: PyTree | None = None
        self.opt_state: PyTree | None = None
        self.ema: PyTree | None = None

        self.shardings = stax.get_sharding(
            mesh, self.sharding_config(self.model.init_abstract_state(jax.random.PRNGKey(0), self.tx))
        )
        self.ema_sharding = jax.tree.map(lambda s: s.with_memory_kind("pinned_host"), self.shardings.param_sharding)
        self.step_fn, _ = get_steps_fn(
            self.loss_fn,
            self.model,
            self.tx,
            self.shardings,
            has_aux=True,
            grad_steps=self.config.grad_accum_steps,
            reduce_fn=self.loss.compute_normalization,
            val_steps=1,
            train_jit_kwargs={"donate_argnums": (1,), "donate_argnames": ("ema",)},
            epilogue=partial(self.loss.epilogue, ema_alpha=self.ema_alpha, ema_sharding=self.ema_sharding)
            if self.use_ema
            else self.loss.epilogue,
            train_out_shardings={"ema": self.ema_sharding} if self.use_ema else {},
        )
        self.augment_fn = stax.get_predict_fn(
            self.augment,
            self.model,
            self.shardings,
            data_shardings,
            data_shardings.sharding,
            microbatches=self.config.grad_accum_steps,
        )

    def sharding_config(self, state_shape: PyTree) -> stax.ShardingConfig:
        sharding_config = self.config.sharding_config
        return stax.ShardingConfig(
            params_shape=state_shape["params"],
            opt_state_shape=state_shape["opt_state"],
            opt_state_offload=sharding_config.opt_state_offload,
            min_bytes_for_fsdp=sharding_config.min_bytes_for_fsdp,
            weight_shard_fn=self.model.weight_shard_fn,
        )

    def build_tx(self) -> optax.GradientTransformation:
        optimizer_config = self.learner_config.optimizer_config
        match optimizer_config.name:
            case "adam":
                optimizer = optax.adam
            case "adamw":
                optimizer = optax.adamw
            case "sgd":
                optimizer = optax.sgd
            case _:
                raise ValueError(f"Unsupported optimizer: {optimizer_config.name}")

        lr_config, num_steps = optimizer_config.lr_config, self.config.num_steps
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=lr_config.learning_rate_init,
            peak_value=lr_config.learning_rate_peak,
            warmup_steps=to_steps(lr_config.warmup_steps, num_steps),
            decay_steps=to_steps(lr_config.decay_steps, num_steps),
            end_value=lr_config.learning_rate_end,
        )
        grad_clip = optimizer_config.grad_clip
        return optax.chain(
            track_grad_norm(),
            optax.clip_by_global_norm(grad_clip) if grad_clip is not None else optax.identity(),
            optax.inject_hyperparams(optimizer)(**{**optimizer_config.kwargs, "learning_rate": schedule}),
        )

    def init(self, key: Array) -> None:
        state = self.model.init_state(key, self.shardings, self.tx)
        self.params, self.opt_state = state["params"], state["opt_state"]
        if self.use_ema:
            self.ema = jax.device_put(self.params, self.ema_sharding)

    def abstract_tree(self) -> PyTree:
        state = self.model.init_abstract_state(jax.random.PRNGKey(0), self.tx)
        shardings = {"params": self.shardings.param_sharding, "opt_state": self.shardings.opt_state_sharding}
        if self.use_ema:
            state, shardings = {**state, "ema": state["params"]}, {**shardings, "ema": self.shardings.param_sharding}
        return jax.tree.map(lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s), state, shardings)

    def save_tree(self) -> PyTree:
        tree = {"params": self.params, "opt_state": self.opt_state}
        if self.ema is not None:
            tree["ema"] = jax.device_put(self.ema, self.shardings.param_sharding)
        return tree

    def restore(self, tree: PyTree) -> None:
        self.params, self.opt_state = tree["params"], tree["opt_state"]
        if self.use_ema:
            self.ema = jax.device_put(tree["ema"], self.ema_sharding)

    def augment(self, model: Model, params: PyTree, batch: PyTree) -> PyTree:
        return batch

    def augment_batch(self, batch: PyTree) -> PyTree:
        params = self.params if self.ema is None else jax.device_put(self.ema, self.shardings.param_sharding)
        return self.augment_fn(params, batch)

    def step(self, batch: PyTree) -> dict[str, Array]:
        out = self.step_fn(self.params, self.opt_state, batch, ema=self.ema)
        self.params, self.opt_state = out["params"], out["opt_state"]
        if self.ema is not None:
            self.ema = out["ema"]
        return {f"{self.learner_id}/{k}": v for k, v in out["metrics"].items()}

    def compile(self, batch: PyTree) -> None:
        self.step_fn.lower(self.params, self.opt_state, batch, ema=self.ema).compile()  # type: ignore

    def metrics(self) -> dict[str, Array]:
        assert self.opt_state is not None, "Optimizer state not initialized."
        grad_norm_state, _clip_state, opt_state = self.opt_state
        return {
            f"{self.learner_id}/grad_norm": grad_norm_state.grad_norm,
            f"{self.learner_id}/lr": opt_state.hyperparams["learning_rate"],
        }

    def is_training(self, step: int) -> bool:
        return self.start_training_after is None or step >= self.start_training_after

    def count_params(self) -> int:
        return self.model.count_params(self.params)

    @property
    def loss_fn(self) -> Callable[..., tuple[Array, PyTree]]:
        return self.loss

    @property
    def start_training_after(self) -> int | None:
        return self.learner_config.start_training_after

    @property
    def mesh(self) -> jax.sharding.Mesh:
        return self.shardings.mesh

    @property
    def use_ema(self) -> bool:
        return self.ema_alpha is not None

    @property
    def ema_alpha(self) -> float | None:
        return self.learner_config.ema_config.alpha
