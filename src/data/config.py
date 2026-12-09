from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple


class DataEvent(StrEnum):
    FINISHED = "finished"
    CONSUMED = "consumed"
    DROPPED = "dropped"


class Split(StrEnum):
    TRAIN = "train"
    EVAL = "eval"


class SampleKey(NamedTuple):
    env: str
    epoch: int
    id: int


class ReplayKey(NamedTuple):
    key: SampleKey
    retries: int


@dataclass(frozen=True)
class Sample:
    env: str
    epoch: int
    id: int
    system_prompt: str | None
    prompt: str
    n_rollouts: int
    split: Split = Split.TRAIN

    @property
    def key(self) -> SampleKey:
        return SampleKey(self.env, self.epoch, self.id)


class ScoreStatus(StrEnum):
    CORRECT = "correct"
    WRONG = "wrong"
    UNPARSABLE = "unparsable"
    JUDGED = "judged"


@dataclass(frozen=True)
class Score:
    reward: float
    status: ScoreStatus
    extracted: str | None = None
    expected: str | None = None


@dataclass
class DatasetConfig:
    n_samples: int | None = None
