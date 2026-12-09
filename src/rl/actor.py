import stax
from jax.sharding import Mesh

from ..base.learner import Learner
from ..base.utils import check
from .config import RLTrainerConfig
from .loss import LossFunction


class Actor(Learner):
    config: RLTrainerConfig
    loss: LossFunction
    learner_id = "actor"

    def __init__(self, config: RLTrainerConfig, mesh: Mesh, data_shardings: stax.DataShardings):
        super().__init__(config, config.actor_config, mesh, data_shardings)
        check(isinstance(self.loss, LossFunction), f"actor loss must be a LossFunction, got {type(self.loss)}")
