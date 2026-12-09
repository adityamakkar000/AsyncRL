from dataclasses import dataclass, field
from threading import Condition, Event, Lock
from typing import Any

import jax
from omegaconf import MISSING

from ..base.config import BaseTrainerConfig, LearnerConfig
from .utils import MPQueues


@dataclass
class InferenceConfig:
    temperature: float = MISSING
    top_k: int | None = MISSING
    top_p: float | None = MISSING
    max_seq_len: int = MISSING
    max_decode_batch_size: int = MISSING
    prefill_batch_size: int = MISSING
    warmup_seq_len: int = 1024
    tp: int = 1
    min_prefill_length: int = 128
    kv_cache_dtype: str = "bfloat16"
    params_dtype: str = "bfloat16"
    reasoning_budget: int | None = None
    think_mode: bool = True


@dataclass
class AsyncState:
    MRUparams: jax.Array
    read_write_lock: Lock = field(default_factory=Lock)
    weight_sync_event: Event = field(default_factory=Event)
    n_workers_ready: int = 0
    n_workers_condition: Condition = field(default_factory=Condition)
    weight_iteration: int = 0


@dataclass
class CriticConfig(LearnerConfig):
    updates_per_step: int = 1


@dataclass
class AsyncConfig:
    train_workers: int = 1
    max_lag: int = 4


@dataclass
class EvalConfig:
    group_size: int = 8
    pass_k: list[int] = field(default_factory=lambda: [32, 64, 128])
    log_traces_n_prompts: int = -1
    eval_every_n_steps: int = 50
    eval_on_step_0: bool = False
    eval_envs: dict[str, Any] = field(default_factory=dict)


@dataclass
class RLTrainerConfig(BaseTrainerConfig):
    train_envs: dict[str, Any] = MISSING
    actor_config: LearnerConfig = MISSING
    critic_config: CriticConfig | None = None
    group_size: int = 1
    zero_variance_filter: bool = False
    inference_config: InferenceConfig = MISSING

    eval_config: EvalConfig = field(default_factory=EvalConfig)
    async_config: AsyncConfig = field(default_factory=AsyncConfig)

    log_generations_every_n_steps: int = 25


@dataclass
class AsyncOptions:
    train_workers: int
    inference_workers: int
    queues: MPQueues
    train_mesh: jax.sharding.Mesh
