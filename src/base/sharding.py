from dataclasses import dataclass
from enum import StrEnum, auto

import jax
from jax.sharding import PartitionSpec as P
from jaxtyping import Array, PyTree
from stax.sharding import AXIS_NAMES

BATCH_AXES = AXIS_NAMES.data_parallel_mesh()
CONTEXT_AXES = AXIS_NAMES.context_parallel_mesh()


@dataclass
class MeshConfig:
    dp_group_size: int = 1
    fsdp_group_size: int = -1
    cp_ring_group_size: int = 1
    cp_ulysses_group_size: int = 1
    tp_group_size: int = 1


def has_mesh() -> bool:
    return not jax.sharding.get_abstract_mesh().empty


def is_train_mesh() -> bool:
    return has_mesh() and tuple(jax.sharding.get_abstract_mesh().axis_names) == AXIS_NAMES.full_mesh()


def mesh_size() -> int:
    return jax.sharding.get_abstract_mesh().size if has_mesh() else 1


class ShardingSpec(StrEnum):
    ACT = auto()
    TP_IN = auto()
    TP_UP = auto()
    QKV = auto()
    OUT = auto()
    BATCH = auto()
    ROPE = auto()
    TOKEN = auto()
    COLUMN_PARALLEL = auto()
    ROW_PARALLEL = auto()
    CHUNK_BATCH = auto()
    CHUNK_ACT = auto()
    CHUNK_GRAD = auto()
    FLAT = auto()

    @property
    def pspec(self) -> P:
        if not is_train_mesh():
            # TODO: add in TP support and then support some the shardings for inference (tp ones)
            raise NotImplementedError("sharding specs are only implemented for the train mesh")
        return TRAIN_SPECS[self]


TRAIN_SPECS: dict[ShardingSpec, P] = {
    ShardingSpec.ACT: P(BATCH_AXES, (*CONTEXT_AXES, AXIS_NAMES.TP), None),
    ShardingSpec.TP_IN: P(BATCH_AXES, CONTEXT_AXES, None),
    ShardingSpec.TP_UP: P(BATCH_AXES, CONTEXT_AXES, AXIS_NAMES.TP),
    ShardingSpec.QKV: P(BATCH_AXES, (AXIS_NAMES.TP, AXIS_NAMES.CP_ULYSSES), AXIS_NAMES.CP_RING, None),
    ShardingSpec.OUT: P(BATCH_AXES, AXIS_NAMES.TP, CONTEXT_AXES, None),
    ShardingSpec.BATCH: P(BATCH_AXES),
    ShardingSpec.ROPE: P(BATCH_AXES, None, AXIS_NAMES.CP_RING, None),
    ShardingSpec.TOKEN: P(BATCH_AXES, CONTEXT_AXES),
    ShardingSpec.COLUMN_PARALLEL: P(None, AXIS_NAMES.TP),
    ShardingSpec.ROW_PARALLEL: P(AXIS_NAMES.TP, None),
    ShardingSpec.CHUNK_BATCH: P(None, (*BATCH_AXES, *CONTEXT_AXES)),
    ShardingSpec.CHUNK_ACT: P((*BATCH_AXES, *CONTEXT_AXES), AXIS_NAMES.TP),
    ShardingSpec.CHUNK_GRAD: P(AXIS_NAMES.FSDP, AXIS_NAMES.TP),
    ShardingSpec.FLAT: P((*BATCH_AXES, *CONTEXT_AXES)),
}


def act_constrain(x: PyTree[Array], spec: ShardingSpec = ShardingSpec.ACT) -> PyTree[Array]:
    # TODO: remove once inference shardings are supported
    if not is_train_mesh():
        return x
    return jax.lax.with_sharding_constraint(x, spec.pspec)
