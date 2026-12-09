import queue
import threading
import time
from multiprocessing.managers import BaseManager

from stax import staxLogger as logger

from .constants import GLOBAL_IP, KEY, PORT


class QueueManager(BaseManager):
    pass


class MPQueues:
    prompt_queue: queue.Queue
    rollout_queue: queue.Queue
    scored_queue: queue.Queue
    weight_sync_queue: queue.Queue[str]
    inference_metrics_queue: queue.Queue[dict]
    eval_prompt_queue: queue.Queue
    eval_rollout_queue: queue.Queue
    eval_done_queue: queue.Queue[str]
    data_events_queue: queue.Queue[tuple[str, tuple[str, int, int]]]

    NAMES = (
        "prompt_queue",
        "rollout_queue",
        "scored_queue",
        "weight_sync_queue",
        "inference_metrics_queue",
        "eval_prompt_queue",
        "eval_rollout_queue",
        "eval_done_queue",
        "data_events_queue",
    )

    def __init__(self, global_ip: str = GLOBAL_IP, port: int = PORT, key: bytes = KEY):
        self.global_ip = global_ip
        self.port = port
        self.key = key

    def register(self, maxsizes: dict[str, int] | None = None) -> None:
        maxsizes = maxsizes or {}
        for name in self.NAMES:
            local_queue = queue.Queue(maxsize=maxsizes.get(name, 0))
            QueueManager.register(f"get_{name}", callable=lambda q=local_queue: q)

    def start_server(self) -> None:
        def _serve():
            manager = QueueManager(address=("0.0.0.0", self.port), authkey=self.key)
            server = manager.get_server()
            logger.info(f"[Server] Queue server listening on {self.global_ip}:{self.port}...")
            server.serve_forever()

        threading.Thread(target=_serve, daemon=True).start()

    def connect(self, retries: int = 6):
        manager = QueueManager(address=(self.global_ip, self.port), authkey=self.key)

        for _ in range(retries):
            try:
                manager.connect()
                for name in self.NAMES:
                    setattr(self, name, getattr(manager, f"get_{name}")())
                return
            except ConnectionError:
                logger.info(f"[Client] Waiting for server at {self.global_ip}...", log_for_all=True)
                time.sleep(1)

        raise ConnectionError(f"Could not connect to server at {self.global_ip} after {retries} attempts.")
