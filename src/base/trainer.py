import abc
import os
from functools import partial
from typing import Any

import jax
import numpy as np
import stax
from jaxtyping import Array, PyTree
from omegaconf import OmegaConf
from stax import staxLogger as logger
from stax import sync_over_mesh

from .config import BaseTrainerConfig, LearnerConfig, LRConfig
from .constants import RUN_PATH
from .learner import Learner
from .utils import Key, check, setup, to_steps
from .worker import Worker


class BaseTrainer(Worker):
    def __init__(self, config: BaseTrainerConfig, worker_mesh: jax.sharding.Mesh):
        self.config = config
        self.worker_mesh = worker_mesh

        self.checkpointer: stax.Checkpointer | None = None
        self.writer_id = None
        self.writer = None
        self.key = Key(self.config.seed)
        self.global_step = 0

        self.worker_rank = stax.get_rank()
        gs_path = f"{RUN_PATH}/{self.config.experiment_name}"
        self.checkpoint_path = f"{gs_path}/checkpoints"
        self.profile_path = f"{gs_path}/profiles"
        self.config_path = f"{gs_path}/config.json"

    def validate_lr_config(self, name: str, lr_cfg: LRConfig):
        num_steps = self.config.num_steps
        check(
            min(lr_cfg.learning_rate_init, lr_cfg.learning_rate_peak, lr_cfg.learning_rate_end) >= 0,
            f"{name}: learning rates must be non-negative",
        )
        check(
            to_steps(lr_cfg.warmup_steps, num_steps) + to_steps(lr_cfg.decay_steps, num_steps) <= num_steps,
            f"{name}: warmup_steps and decay_steps must sum to at most num_steps",
        )

    def validate_learner_config(self, name: str, learner_cfg: LearnerConfig):
        optimizer_cfg = learner_cfg.optimizer_config
        self.validate_lr_config(f"{name}.optimizer_config.lr_config", optimizer_cfg.lr_config)
        check(
            learner_cfg.start_training_after is None or 0 <= learner_cfg.start_training_after < self.config.num_steps,
            f"{name}: start_training_after must be in [0, num_steps) if set",
        )
        check(
            optimizer_cfg.name in ["adam", "adamw", "sgd"],
            f"{name}: unsupported optimizer {optimizer_cfg.name}",
        )
        check(
            optimizer_cfg.grad_clip is None or optimizer_cfg.grad_clip > 0,
            f"{name}: grad_clip must be positive if set",
        )

    def validate_config(self):
        cfg = self.config
        check(cfg.grad_accum_steps >= 1, "grad_accumulation must be at least 1")
        check(cfg.num_steps >= 1, "num_steps must be at least 1")

    @partial(setup, component="mesh")
    def _setup_mesh(self):
        mesh_config = self.config.sharding_config.mesh_config
        self.mesh = stax.setup_mesh(
            stax.MeshConfig(
                dp=mesh_config.dp_group_size,
                fsdp=mesh_config.fsdp_group_size,
                cp_ring=mesh_config.cp_ring_group_size,
                cp_ulysses=mesh_config.cp_ulysses_group_size,
                tp=mesh_config.tp_group_size,
            ),
            self.worker_mesh.devices.reshape(-1),
        )

    @partial(setup, component="checkpointer")
    def _setup_checkpointer(self):
        self.log_info(f"rank: {stax.get_rank()}")

        self.checkpointer = stax.Checkpointer(
            output_dir=self.checkpoint_path,
            max_to_keep=self.config.max_checkpoints_to_keep,
            # only allow train workers to write checkpoints
            active_processes={d.process_index for d in self.worker_mesh.devices.flat},
            train_mesh=self.worker_mesh,
            keep_every=self.config.keep_every,
        )

    @partial(setup, component="metric_logger")
    def _setup_writer(self):
        if writer_config := self.config.wandb_config:
            writer_kwargs: dict[str, Any] = {
                "metrics_to_print": self.config.metrics_to_log,
                "mesh": self.worker_mesh,
                "lag_one_step": False,  # training blocks until params are done so log right away
            }
            if self.writer_id is not None:
                writer_kwargs["run_id"] = self.writer_id
            else:
                writer_kwargs["config"] = OmegaConf.to_object(self.config)

            writer = stax.WandBWriter(
                name=self.config.experiment_name,
                entity=os.getenv("WANDB_ENTITY", ""),
                project=writer_config.project,
                notes=writer_config.notes,
                tags=writer_config.tags,
                **writer_kwargs,
            )
        else:
            writer = stax.TextWriter(
                metrics_to_print=self.config.metrics_to_log,
                mesh=self.worker_mesh,
                lag_one_step=False,
            )

        self.writer_id = writer.id
        self.writer = writer

    @partial(setup, component="train state")
    def _setup_train_state(self):
        if self.resumed:
            self.log_info("Checkpoint found, skipping parameter initialization.")
            self.restore_save_tree()
            return

        self.log_info("Initializing new run ...")
        for learner in self.learners:
            learner.init(self.key())
            logger.info(
                f"{learner.learner_id} params intialized with total size: {learner.count_params():_} parameters.",
                log_for_all=True,
            )

    def extra_metadata(self) -> dict[str, Any]:
        return {}

    def restore_extra_metadata(self, metadata: dict[str, Any]):
        pass

    def make_save_tree(self) -> tuple[PyTree, dict[str, Any]]:
        state = {learner.learner_id: learner.save_tree() for learner in self.learners}
        metadata = {
            "writer_id": self.writer_id,
            "global_step": self.global_step,
            "key": np.asarray(self.key.key).tolist(),
        } | self.extra_metadata()
        return state, metadata

    def save_checkpoint(self, step: int):
        if not self.config.debug:
            assert self.checkpointer is not None, "Checkpointer not set up."
            state, metadata = self.make_save_tree()
            self.sync_train_workers(f"dataset_snapshot_{step}")
            self.log_info(f"[checkpointer] Saving checkpoint at step {step} ...")
            self.checkpointer.save_checkpoint(step, save_tree=state, metadata=metadata)
        else:
            self.log_info(f"Debug mode enabled, skipping checkpoint save at step {step}.")

    def restore_save_tree(self):
        assert self.checkpointer is not None, "Checkpointer not set up."

        if self.checkpointer.latest_step is None:
            raise ValueError("No checkpoint found to restore from.")

        self.global_step = self.checkpointer.latest_step

        target = {learner.learner_id: learner.abstract_tree() for learner in self.learners}
        restored = self.checkpointer.restore(state=target)
        state, metadata = restored["state"], restored["metadata"]
        for learner in self.learners:
            learner.restore(state[learner.learner_id])

        self.key.key = jax.numpy.asarray(metadata["key"], dtype=jax.numpy.uint32)
        self.writer_id = metadata.get("writer_id", None)
        self.restore_extra_metadata(metadata)

    def learner_metrics(self) -> dict[str, Array]:
        return {k: v for learner in self.learners for k, v in learner.metrics().items()}

    def sync_train_workers(self, name: str):
        sync_over_mesh(name, self.worker_mesh)

    def block_checkpointer(self):
        assert self.checkpointer is not None, "Checkpointer not set up."
        self.checkpointer.wait_until_finished()

    def log_info(self, msg: str):
        logger.info(msg, log_for_all=self.config.debug)

    @property
    @abc.abstractmethod
    def learners(self) -> list[Learner]:
        raise NotImplementedError()

    @property
    def total_steps(self):
        return self.config.num_steps

    @property
    def resumed(self):
        assert self.checkpointer is not None, "Checkpointer not set up."
        return self.checkpointer.latest_step is not None

    @property
    def should_checkpoint(self) -> bool:
        return self.global_step % self.config.checkpoint_interval == 0 or self.global_step == self.total_steps
