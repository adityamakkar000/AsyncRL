import json
from collections import defaultdict
from functools import partial
from typing import Any

import jax
import jax._src.distributed as dist
import stax
from dotenv import load_dotenv
from omegaconf import OmegaConf
from stax import staxLogger as logger
from stax.utils import metrics_all_reduce
from stax.writer import TableMetrics

from ..base.learner import Learner
from ..base.trainer import BaseTrainer
from ..base.utils import check, memory_metrics, setup, write_to_gcs
from .actor import Actor
from .config import AsyncOptions, RLTrainerConfig
from .constants import EVAL_TIMEOUT, TIMEOUT
from .critic import Critic
from .data import DataWorker, EvalWorker, RLBatch
from .inference_utils import inference_reduction
from .rdma_transfer import RDMATransferServer

load_dotenv()


class AsyncTrainerWorker(BaseTrainer):
    """
    A Trainer class to handle the training process of a machine learning model using JAX on TPUs.
    """

    config: RLTrainerConfig

    def __init__(self, config: RLTrainerConfig, async_options: AsyncOptions):
        """
        Initialize the training module.

        Args:
            config (RLTrainerConfig): Configuration object containing model, data, training parameters, etc.
            async_options (AsyncOptions): Configuration object containing asynchronous training parameters.
        """
        super().__init__(config, async_options.train_mesh)
        self.async_options = async_options
        self.actor: Actor | None = None
        self.critic: Critic | None = None
        self.weight_iteration = 0
        self.rdma_server = RDMATransferServer(train_workers=self.config.async_config.train_workers)
        self.log_info(f"Setting up {self.config.experiment_name}")
        self.log_info(f"runtime={stax.get_rank()}, distributed={dist.global_state.process_id}")

        with stax.Tracker(timer=True) as tracker:
            self.validate_config()
            self._setup_mesh()
            self._setup_learners()
            self._setup_checkpointer()
            self._setup_replicate_params()
            self._setup_dataset()
            self._setup_train_state()
            self._setup_writer()

            if not self.resumed:
                self.log_info("Saving intial checkpoint ...")
                self.save_checkpoint(step=0)
                dict_config = json.dumps(OmegaConf.to_container(self.config))
                write_to_gcs(self.config_path, dict_config)

            self.sync_train_workers("Trainer initialization")

        self.log_info(f"Trainer initialization complete in {tracker.data['time']:.2f} seconds")

    def validate_config(self):
        super().validate_config()
        cfg = self.config
        self.validate_learner_config("actor_config", cfg.actor_config)
        if cfg.critic_config is not None:
            self.validate_learner_config("critic_config", cfg.critic_config)
            check(cfg.critic_config.updates_per_step >= 1, "critic updates_per_step must be at least 1")
        check(
            cfg.train_batch_size % cfg.group_size == 0,
            f"Batch size must be divisible by group size for proper batching in inference, got {cfg.train_batch_size} batch size and {cfg.group_size} group size.",
        )
        inference_config = cfg.inference_config
        check(
            inference_config.prefill_batch_size * cfg.group_size >= inference_config.max_decode_batch_size,
            f"prefill_batch_size * group_size must fill the decode batch, got {inference_config.prefill_batch_size} prefill batch size, {cfg.group_size} group size, and {inference_config.max_decode_batch_size} max decode batch size.",
        )
        fused_chunk_size = cfg.actor_config.model_config.fused_chunk_size
        if fused_chunk_size is not None:
            flat_tokens = (cfg.train_batch_size // cfg.grad_accum_steps) * cfg.inference_config.max_seq_len
            check(
                flat_tokens % fused_chunk_size == 0,
                f"Fused chunk size {fused_chunk_size} must evenly divide B * T {flat_tokens}.",
            )

        mesh_config = cfg.sharding_config.mesh_config
        cp = mesh_config.cp_ulysses_group_size * mesh_config.cp_ring_group_size
        tp = mesh_config.tp_group_size
        max_seq_len = cfg.inference_config.max_seq_len
        check(
            max_seq_len % (cp * tp) == 0,
            f"cp * tp must divide inference max_seq_len, got {cp=}, {tp=} and {max_seq_len}",
        )

        n_hosts = jax.process_count()
        train_batch_size = cfg.train_batch_size
        check(
            train_batch_size % (cfg.group_size * n_hosts) == 0,
            f"Train batch size must be divisible by group size * number of hosts to get a correct number of prompts per batch for inference, got {train_batch_size} batch size, {cfg.group_size} group size, and {n_hosts} hosts.",
        )

        n_devices_train = jax.local_device_count() * cfg.async_config.train_workers
        check(
            train_batch_size % (n_devices_train * cfg.grad_accum_steps) == 0,
            f"Train batch size must be divisible by train devices * grad_accum_steps for proper gradient accumulation, got {train_batch_size} train batch size, {n_devices_train} train devices, and {cfg.grad_accum_steps} grad_accum_steps.",
        )
        check(
            (train_batch_size // cfg.group_size) % jax.process_count() == 0,
            f"Number of groups per step must be divisible by number of hosts for proper distribution of groups, got {train_batch_size} train batch size, {cfg.group_size} group size, and {jax.process_count()} hosts.",
        )

    @partial(setup, component="learners")
    def _setup_learners(self):
        self.data_shardings = stax.get_data_sharding(self.mesh, RLBatch.data_sharding())
        self.actor = Actor(self.config, self.mesh, self.data_shardings)
        critic_config = self.config.critic_config
        if critic_config is not None:
            self.critic = Critic(self.config, critic_config, self.mesh, self.data_shardings)

    @partial(setup, component="replicate params")
    def _setup_replicate_params(self):
        assert self.actor is not None, "Learners must be set up before the weight sync."
        dtype = self.config.inference_config.params_dtype
        self.replicate_params_fn = jax.jit(
            lambda params: jax.tree.map(lambda p: p.astype(dtype), params),
            out_shardings=jax.NamedSharding(self.mesh, jax.P()),
        )

    @partial(setup, component="dataset")
    def _setup_dataset(self):
        assert self.actor is not None, "Learners must be set up before the data workers."
        group_size = self.config.group_size
        queues = self.async_options.queues
        train_workers = self.async_options.train_workers

        self.data_worker = DataWorker(
            self.config.train_envs,
            queues,
            rank=self.worker_rank,
            seed=self.config.seed,
            n_prompts=self.config.train_batch_size // group_size // train_workers,
            group_size=group_size,
            pad_token=self.actor.model.pad_token,
            max_seq_len=self.config.inference_config.max_seq_len,
            max_lag=self.config.async_config.max_lag,
            zero_variance_filter=self.config.zero_variance_filter,
            timeout=TIMEOUT,
        )

        self.eval_worker = EvalWorker(
            self.config.eval_config,
            queues,
            n_train_workers=train_workers,
            rank=self.worker_rank,
            timeout=EVAL_TIMEOUT,
        )

    def extra_metadata(self) -> dict[str, Any]:
        return {"dataset": self.data_worker.save()} if self.worker_rank == 0 else {}

    def restore_extra_metadata(self, metadata: dict[str, Any]):
        if self.worker_rank == 0:
            self.data_worker.restore(metadata["dataset"])

    def train_sync_weights(self):
        assert self.actor is not None, "Learners not set up."
        params_cast = self.replicate_params_fn(self.actor.params)
        if self.worker_rank == 0:
            for _ in range(self.async_options.inference_workers):
                self.async_options.queues.weight_sync_queue.put("sync")

        _ = self.rdma_server.transfer({"params": params_cast}, init_mesh=self.mesh)

        del params_cast
        self.weight_iteration += 1

    def get_step_metrics(
        self,
        train_metrics: dict,
        local_rollout_metrics: dict,
        local_batch_metrics: dict,
        *,
        prep_batch_time: float,
        learner_time: float,
        sync_time: float,
        step_time: float,
        eval_out: tuple[dict[str, float], list[TableMetrics]] | None,
        eval_time: float | None,
    ) -> tuple[dict, list[TableMetrics]]:
        train = (
            train_metrics
            | metrics_all_reduce(local_rollout_metrics | local_batch_metrics, self.async_options.train_mesh)
            | self.learner_metrics()
            | {
                "prep_batch_time": prep_batch_time,
                "learner_step_time": learner_time,
                "weight_sync_time": sync_time,
                "step_time": step_time,
            }
        )
        metrics = {f"train/{k}": v for k, v in train.items()} | {
            f"devices/{k}": v for k, v in memory_metrics(jax.local_devices()).items()
        }
        tables: list[TableMetrics] = []

        if stax.get_rank() == 0:
            metrics |= self.get_inference_metrics()

        if eval_out is not None:
            eval_metrics, eval_tables = eval_out
            metrics |= {f"eval/{k}": v for k, v in (eval_metrics | {"time": eval_time}).items()}
            tables.extend(TableMetrics(f"eval/{t.table_name}", t.table) for t in eval_tables)

        is_ratio = metrics.get(f"train/{Actor.learner_id}/is_ratio")
        unstable = is_ratio is not None and abs(1 - float(is_ratio)) > 0.05
        if self.global_step % self.config.log_generations_every_n_steps == 0 or unstable:
            if unstable:
                logger.warning(f"unstable training detected, saving table for step {self.global_step}")
            tables.append(TableMetrics("train/generations", self.data_worker.table()))

        return metrics, tables

    def get_inference_metrics(self) -> dict[str, float]:
        by_worker: dict[int, list[dict]] = defaultdict(list)
        while not self.async_options.queues.inference_metrics_queue.empty():
            record = self.async_options.queues.inference_metrics_queue.get(timeout=TIMEOUT)
            by_worker[record["worker_id"]].append(record)

        metrics: dict[str, float] = {}
        per_key: dict[str, list[float]] = defaultdict(list)

        for worker_id, records in by_worker.items():
            for k in {k for r in records for k in r} - {"worker_id"}:
                value = inference_reduction(k).within_worker([r[k] for r in records if k in r])
                metrics[f"inference/worker_{worker_id}/{k}"] = value
                per_key[k].append(value)

        for k, values in per_key.items():
            metrics[f"inference/{k}"] = inference_reduction(k).across_workers(values)

        expected_workers = self.async_options.inference_workers * jax.local_device_count()
        metrics["inference/workers_reporting"] = len(by_worker)

        if len(by_worker) < expected_workers:
            logger.warning(
                f"Only {len(by_worker)}/{expected_workers} inference workers reported metrics.",
                log_for_all=True,
            )

        return metrics

    def train_step(self, local_batch: RLBatch, profile: bool = False) -> dict:
        assert self.actor is not None, "Learners not set up."

        trace_path = f"{self.profile_path}/step_{self.global_step}" if profile else None
        metrics = {}

        with stax.Tracker(trace=trace_path):
            batch = self.global_batch(local_batch)
            for learner in self.learners:
                if learner.is_training(self.global_step):
                    metrics |= learner.step(batch)
            # we have to sync weights so might as well block to get true step time
            jax.tree.map(lambda x: x.block_until_ready(), ([learner.save_tree() for learner in self.learners], metrics))

        return metrics

    def global_batch(self, local_batch: RLBatch) -> RLBatch:
        global_batch = self.data_shardings.shard_data(local_batch)
        for learner in self.learners:
            global_batch = learner.augment_batch(global_batch)
        return global_batch

    def compile_train_fn(self):
        assert self.actor is not None, "Learners not set up."
        self.log_info("Precompiling test batch")

        local_test_batch = RLBatch.get_test_batch(
            batch_size=self.config.train_batch_size // self.config.async_config.train_workers,
            max_seq_len=self.config.inference_config.max_seq_len,
        )
        test_batch = self.global_batch(local_test_batch)
        for learner in self.learners:
            learner.compile(test_batch)

    def _maybe_eval(self) -> tuple[tuple[dict[str, float], list[TableMetrics]] | None, float | None]:
        if not self.should_eval:
            return None, None
        with stax.Tracker(timer=True) as eval_t:
            eval_out = self.eval_worker.run_eval()
        return eval_out, eval_t.data["time"]

    def _maybe_checkpoint(self):
        if self.should_checkpoint:
            self.save_checkpoint(step=self.global_step)

    def train(self):
        assert self.writer is not None, "Writer not set up."
        assert self.checkpointer is not None, "Checkpointer not set up."

        self.train_sync_weights()
        self.data_worker.start()
        self.compile_train_fn()

        initial_step = self.global_step
        self.log_info(f"Starting training loop at step {self.global_step}")
        while self.global_step < self.total_steps:
            with stax.Tracker(timer=True) as step_t:
                with stax.Tracker(timer=True) as prep_batch_t:
                    local_train_batch, local_rollout_metrics, local_batch_metrics = self.data_worker.next(
                        self.weight_iteration
                    )

                with stax.Tracker(timer=True) as learner_t:
                    train_metrics = self.train_step(local_train_batch, profile=self.global_step == initial_step)

                with stax.Tracker(timer=True) as sync_t:
                    self.train_sync_weights()

            eval_out, eval_time = self._maybe_eval()

            metrics, tables = self.get_step_metrics(
                train_metrics,
                local_rollout_metrics,
                local_batch_metrics,
                prep_batch_time=prep_batch_t.data["time"],
                learner_time=learner_t.data["time"],
                sync_time=sync_t.data["time"],
                step_time=step_t.data["time"],
                eval_out=eval_out,
                eval_time=eval_time,
            )

            self.writer(self.global_step, metrics, table_metrics=tables)
            self.global_step += 1
            self._maybe_checkpoint()

        self.log_info("Training complete.")

    def start(self):
        try:
            self.train()
        finally:
            self.finish()

    @partial(setup, component="cleanup")
    def finish(self):
        self.data_worker.cleanup()
        self.eval_worker.cleanup()
        if self.checkpointer:
            self.log_info("[checkpointer] saving final checkpointing...")
            self.block_checkpointer()
        if self.writer is not None:
            self.writer.finish()
        if self.worker_rank == 0:
            for _ in range(self.async_options.inference_workers):
                self.async_options.queues.weight_sync_queue.put("stop")

    @property
    def learners(self) -> list[Learner]:
        assert self.actor is not None, "Learners not set up."
        learners: list[Learner] = [self.actor]
        if self.critic is not None:
            learners += [self.critic]
        return learners

    @property
    def should_eval(self) -> bool:
        return (
            self.global_step % self.config.eval_config.eval_every_n_steps == 0
            and (self.global_step > 0 or self.config.eval_config.eval_on_step_0)
        ) or self.global_step == self.total_steps - 1
