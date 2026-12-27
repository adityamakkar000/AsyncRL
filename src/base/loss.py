import abc
from collections.abc import Callable

from jaxtyping import Array, PyTree

from src.model import Model


class BaseLoss(abc.ABC):
    @abc.abstractmethod
    def __call__(self, model: Model, params: PyTree, batch: PyTree, train: bool = True) -> tuple[Array, PyTree]:
        raise NotImplementedError()

    @property
    @abc.abstractmethod
    def compute_normalization(self) -> Callable[[int | Array, PyTree], int | Array]:
        raise NotImplementedError()

    @property
    def compute_epilogue(self) -> Callable[[dict[str, Array]], dict[str, Array]] | None:
        return None
