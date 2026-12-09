import time
from collections.abc import Callable
from functools import wraps
from typing import NamedTuple

import gcsfs
import jax
import jax.numpy as jnp
import optax
import stax
from jaxtyping import Array
from stax import staxLogger as logger


def check(condition: bool, message: str, error: type[Exception] = ValueError) -> None:
    if not condition:
        raise error(message)


def to_steps(value: float, num_steps: int) -> int:
    return value if isinstance(value, int) else int(value * num_steps)


def memory_metrics(devices) -> dict[str, float]:
    stats = [d.memory_stats() or {} for d in devices]
    return {
        "memory_in_use_gb": max(s.get("bytes_in_use", 0) for s in stats) / 2**30,
        "memory_peak_gb": max(s.get("peak_bytes_in_use", 0) for s in stats) / 2**30,
        "memory_limit_gb": max(s.get("bytes_limit", 0) for s in stats) / 2**30,
    }


def setup[**P, T](setup_fn: Callable[P, T], component: str) -> Callable[P, T]:
    @wraps(setup_fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        logger.info(f"Setting up {component}")
        start = time.time()
        out = setup_fn(*args, **kwargs)
        end = time.time()
        logger.info(f"{component} setup complete in {end - start:.2f} seconds.")
        return out

    return wrapper


class GradNormState(NamedTuple):
    grad_norm: Array


def track_grad_norm() -> optax.GradientTransformation:
    def init(params: optax.Params) -> optax.OptState:
        return GradNormState(jnp.zeros([], jnp.float32))

    def update(
        updates: optax.Updates, state: optax.OptState, params: optax.Params | None = None
    ) -> tuple[optax.Updates, optax.OptState]:
        return updates, GradNormState(optax.global_norm(updates).astype(jnp.float32))

    return optax.GradientTransformation(init, update)


class Key:
    def __init__(self, seed: int):
        self.key = jax.random.PRNGKey(seed)

    def __call__(self, num_keys: int = 1):
        self.key, subkey = jax.random.split(self.key)
        keys = jax.random.split(subkey, (num_keys,))
        return keys if num_keys > 1 else keys[0]


def write_to_gcs(path: str, data: str):
    if stax.get_rank() == 0:
        fs = gcsfs.GCSFileSystem()
        with fs.open(path.replace("gs://", ""), "w") as f:
            f.write(data)
