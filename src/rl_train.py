import hydra
import jax
import numpy as np
import stax
from hydra.core.config_store import ConfigStore
from jax.experimental.multihost_utils import sync_global_devices
from jax.sharding import AxisType
from omegaconf import DictConfig, OmegaConf
from stax.logger import staxLogger as logger

from src.base.utils import check
from src.rl import AsyncInferenceWorker, AsyncOptions, AsyncTrainerWorker, RLTrainerConfig, metrics
from src.rl.constants import GLOBAL_IP, VM_IP
from src.rl.utils import MPQueues

cs = ConfigStore.instance()
cs.store(name="base", node=RLTrainerConfig)


@hydra.main(version_base=None, config_path="./configs/rl")
def main(cfg: DictConfig) -> None:
    jax.config.update("jax_cross_host_transfer_timeout_seconds", 600)
    stax.init_distributed_jax()
    metrics.serve()

    train_workers = cfg.async_config.train_workers
    n_hosts = jax.process_count()
    check(n_hosts > train_workers > 0, "Number of train workers must be between 1 and total number of processes - 1")
    check(
        n_hosts % train_workers == 0,
        f"Number of train workers must divide total processes, got {n_hosts} and {train_workers}",
    )
    inference_workers = n_hosts - train_workers

    devices = np.array(jax.devices())
    devices_per_host = jax.local_device_count()

    train_devices = devices[: train_workers * devices_per_host].reshape(train_workers, devices_per_host)

    train_mesh = jax.sharding.Mesh(
        train_devices,
        ("processes", "local_devices"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )

    queues = MPQueues(GLOBAL_IP)
    queues.register(
        maxsizes={
            "prompt_queue": 1,
            "scored_queue": 2 * cfg.train_batch_size // cfg.group_size,
            "weight_sync_queue": inference_workers,
        }
    )

    if VM_IP == GLOBAL_IP:
        queues.start_server()
    sync_global_devices("serverReady")

    queues.connect()

    async_options = AsyncOptions(
        train_workers=train_workers,
        inference_workers=inference_workers,
        queues=queues,
        train_mesh=train_mesh,
    )

    logger.info(OmegaConf.to_yaml(cfg), log_for_all=True)

    rank = stax.get_rank()
    worker = (AsyncTrainerWorker if rank < train_workers else AsyncInferenceWorker)(cfg, async_options)  # type: ignore
    worker.start()

    logger.info(f"Process at {VM_IP} finished.", log_for_all=True)


if __name__ == "__main__":
    main()
