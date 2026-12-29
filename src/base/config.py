from dataclasses import dataclass, field
from typing import Any

from omegaconf import MISSING

from src.model import ModelConfig

from .sharding import MeshConfig


@dataclass
class ShardingConfig:
    opt_state_offload: bool = False
    min_bytes_for_fsdp: int = int(1e6)  # 1e6/(1024*1024) = 1MB
    mesh_config: MeshConfig = field(default_factory=MeshConfig)


@dataclass
class WandBConfig:
    project: str = "Debug"
    notes: str | None = None
    tags: list[str] | None = None


@dataclass
class LRConfig:
    learning_rate_init: float = 0.0
    learning_rate_peak: float = 1e-4
    learning_rate_end: float = 1e-5
    warmup_steps: Any = 0.1
    decay_steps: Any = 0.9


@dataclass
class OptimizerConfig:
    name: str = "adamw"  # "adamw", "adam", "sgd"
    kwargs: dict = field(default_factory=dict)
    grad_clip: float | None = None
    lr_config: LRConfig = field(default_factory=LRConfig)


@dataclass
class EMAConfig:
    alpha: float | None = None


@dataclass
class LearnerConfig:
    model_config: ModelConfig = MISSING
    optimizer_config: OptimizerConfig = field(default_factory=OptimizerConfig)
    loss_config: dict[str, Any] = MISSING
    start_training_after: int | None = None
    ema_config: EMAConfig = field(default_factory=EMAConfig)


@dataclass
class BaseTrainerConfig:
    experiment_name: str = MISSING  # The name of the experiment

    sharding_config: ShardingConfig = field(default_factory=ShardingConfig)

    seed: int = 0

    num_steps: int = 1000
    train_batch_size: int = MISSING
    grad_accum_steps: int = 1

    wandb_config: WandBConfig | None = None
    metrics_to_log: list[str] = field(default_factory=lambda: ["train/actor/loss"])  # Metrics to log to terminal

    checkpoint_interval: int = 1000
    max_checkpoints_to_keep: int = 5
    keep_every: int | None = None

    debug: bool = False
