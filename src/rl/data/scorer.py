import multiprocessing as mp
import os
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from src.data import Environment, Score

from .config import InferenceRollout, ScoredRollout

SLEEP = 5


def exit_with_parent(parent: int) -> None:
    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(SLEEP)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def grade(env: Environment, problem: Any, completions: list[str]) -> list[Score]:
    return [env.score(problem, completion) for completion in completions]


class Scorer:
    def __init__(self, n_processes: int, max_pending: int = 0) -> None:
        self.n_processes = n_processes
        self.executor = ProcessPoolExecutor(
            n_processes, mp_context=mp.get_context("spawn"), initializer=exit_with_parent, initargs=(os.getpid(),)
        )
        self.done: queue.Queue[ScoredRollout] = queue.Queue()
        self.slots = threading.BoundedSemaphore(max_pending) if max_pending > 0 else None

    def submit(self, env: Environment, rollout: InferenceRollout) -> None:
        if self.slots is not None:
            self.slots.acquire()
        future = self.executor.submit(grade, env, env.problems[rollout.sample.id], rollout.rollout_strs)
        future.add_done_callback(lambda f: self.done.put(ScoredRollout(rollout, f.result())))

    def get(self) -> ScoredRollout:
        scored = self.done.get()
        if self.slots is not None:
            self.slots.release()
        return scored

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
