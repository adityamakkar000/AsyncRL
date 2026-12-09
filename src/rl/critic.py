import jax.numpy as jnp
import stax
from jax.sharding import Mesh
from jaxtyping import Array, PyTree

from src.model import Model

from ..base.learner import Learner
from ..base.utils import check
from .config import CriticConfig, RLTrainerConfig
from .data import RLBatch
from .loss import MSEValueLoss


class Critic(Learner):
    config: RLTrainerConfig
    learner_config: CriticConfig
    loss: MSEValueLoss
    learner_id = "critic"

    def __init__(
        self, config: RLTrainerConfig, critic_config: CriticConfig, mesh: Mesh, data_shardings: stax.DataShardings
    ):
        super().__init__(config, critic_config, mesh, data_shardings)
        check(isinstance(self.loss, MSEValueLoss), f"critic loss must be an MSEValueLoss, got {type(self.loss)}")
        check(self.model.is_value_model, "critic model_args._target_ must be a value model, e.g. Qwen3Value")

    def augment(self, model: Model, params: PyTree, batch: RLBatch) -> RLBatch:
        values = jnp.pad(self.loss.predict(model, params, batch), ((0, 0), (1, 0)))
        return batch.replace(values=values)

    def step(self, batch: RLBatch) -> dict[str, Array]:
        metrics = {}
        for _ in range(self.updates_per_step):
            metrics = super().step(batch)
        return metrics

    @property
    def updates_per_step(self) -> int:
        return self.learner_config.updates_per_step
