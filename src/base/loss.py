import abc
from collections.abc import Callable
from typing import Any

from jaxtyping import Array, PyTree
from stax.fn.main import default_epilogue

from src.model import Model


class BaseLoss(abc.ABC):
    @abc.abstractmethod
    def __call__(
        self, model: Model, params: PyTree, batch: PyTree, train: bool = True, **loss_kwargs: Any
    ) -> tuple[Array, PyTree]:
        raise NotImplementedError()

    def epilogue(
        self,
        metrics: dict[str, Array],
        params: PyTree,
        opt_state: PyTree,
        ema: PyTree | None = None,
        **loss_kwargs: Any,
    ) -> dict[str, Any]:
        out = default_epilogue(metrics=metrics, params=params, opt_state=opt_state, **loss_kwargs)
        return out if ema is None else {**out, "ema": ema}

    @property
    @abc.abstractmethod
    def compute_normalization(self) -> Callable[[int | Array, PyTree], int | Array]:
        raise NotImplementedError()
