import os
import threading
import time
import traceback
from functools import partial
from queue import Empty, Queue

import jax
import jax.numpy as jnp
import numpy as np
import stax
from jax.sharding import PartitionSpec as P
from jaxtyping import Array, PyTree
from stax import Tracker
from stax.logger import staxLogger as logger
from stax.sharding import AXIS_NAMES

from src.data import Sample
from src.model import KVCache, Model

from ..base.utils import check, memory_metrics
from ..base.worker import Worker
from . import metrics as pm
from .config import AsyncOptions, AsyncState, InferenceConfig, RLTrainerConfig
from .constants import TIMEOUT
from .data import InferenceRollout
from .inference_utils import InferenceState, decode, prefill
from .rdma_transfer import RDMATransferServer

GLOBAL_AXIS = "global"
DECODE_METRICS_EVERY = 64

INTERUPT_THINKING_PHARSE = "Okay, time is up. Let me stop thinking and formulate a final answer now. \n\n</think>"


class SingleInferenceReplica:
    def __init__(
        self,
        config: InferenceConfig,
        model: Model,
        async_state: AsyncState,
        async_options: AsyncOptions,
        worker_id: int,
        inference_rank: int,
        devices: np.ndarray,
    ):
        self.config = config

        self.model = model
        self.tokenizer = self.model.tokenizer
        self.pad_token, self.eos_token = self.model.pad_token, self.model.eos_token
        self.thinking_tokens = (
            self.tokenizer(INTERUPT_THINKING_PHARSE, add_special_tokens=False, return_tensors="np")
            .input_ids[0]
            .tolist()
        )

        self.async_options = async_options
        self.async_state = async_state
        self.weight_iteration = 0

        self.worker_id = worker_id
        self.inference_rank = inference_rank
        self.devices = devices
        self.tp = devices.size
        self.global_worker_id = (jax.local_device_count() // self.tp) * inference_rank + worker_id
        self.mesh = jax.sharding.Mesh(
            devices, axis_names=(AXIS_NAMES.TP,), axis_types=(jax.sharding.AxisType.Explicit,)
        )

        # TODO: have to make sharding across TP
        self.sharding = jax.NamedSharding(self.mesh, P())
        self.kv_cache_sharding = KVCache(k=self.sharding, v=self.sharding, length=self.sharding)  # type: ignore

        self.prefill_fns = {}
        self.decode_fn = None
        self.initial_state_fn = None

        self.prompt_id_offset = 0
        self.global_rollouts: dict[int, InferenceRollout] = {}

        self.finish_queue: Queue = Queue()

    def start(self, key: Array):
        key = jax.device_put(key, self.sharding)
        prev_state = None
        self.block_until_params_update()
        self.warmup()
        threading.Thread(target=self.finish_loop, daemon=True).start()

        while True:
            with Tracker(timer=True) as t:
                input_tokens, seq_lens, prompt_metrics = self.get_samples()
                prev_state, key, batch_metrics = self.batch_rollout(input_tokens, seq_lens, key, prev_state)

                self.prompt_id_offset = (self.prompt_id_offset + self.max_prefill_prompts) % 1048576

            worker = str(self.global_worker_id)
            pm.rollout_loop_seconds.labels(worker).observe(t.data["time"])
            pm.get_prompts_seconds.labels(worker).observe(prompt_metrics["get_prompts_time"])
            pm.eval_prompts.labels(worker).inc(prompt_metrics["eval_prompts"])
            pm.prefill_seconds.labels(worker).observe(batch_metrics["ttft"])

    def report_decode_metrics(self, steps: list[Array], elapsed: float):
        n_steps = sum(int(s) for s in jax.device_get(steps))
        n_tokens = n_steps * self.config.max_decode_batch_size
        memory = memory_metrics(self.devices.flatten())
        worker = str(self.global_worker_id)
        pm.decode_steps.labels(worker).inc(n_steps)
        pm.decode_tokens.labels(worker).inc(n_tokens)
        pm.decode_seconds.labels(worker).inc(elapsed)
        for kind in ("in_use", "peak", "limit"):
            pm.device_memory_gb.labels(worker, kind).set(memory[f"memory_{kind}_gb"])
        logger.info(
            f"[throughput] worker={worker} decode_tps={n_tokens / elapsed:.0f} decode_steps={n_steps} "
            f"mem={memory['memory_in_use_gb']:.1f}/{memory['memory_limit_gb']:.1f}GiB "
            f"peak={memory['memory_peak_gb']:.1f}GiB",
            log_for_all=True,
        )

    def get_samples(self):
        with Tracker(timer=True) as t1:
            samples: list[Sample] = []
            while len(samples) < self.max_prefill_prompts:
                try:
                    samples.append(self.async_options.queues.eval_prompt_queue.get_nowait())
                except Empty:
                    break

            n_eval = len(samples)
            while len(samples) < self.max_prefill_prompts:
                samples.append(self.async_options.queues.prompt_queue.get(timeout=TIMEOUT))

        with Tracker(timer=True) as t2:
            for i, sample in enumerate(samples):
                self.global_rollouts[self.prompt_id_offset + i] = InferenceRollout(
                    sample=sample,
                    rollout_tokens=[],
                    rollout_logprobs=[],
                    rollout_strs=[],
                    weight_iteration=[],
                )

            input_tokens, seq_lens = self.tokenize(samples)

        metrics = {"get_prompts_time": t1.data["time"], "tokenize_time": t2.data["time"], "eval_prompts": n_eval}
        return input_tokens, seq_lens, metrics

    def batch_rollout(
        self, batch_tokens: np.ndarray, seq_lens: np.ndarray, key: Array, prev_state: InferenceState | None
    ) -> tuple[InferenceState, Array, dict[str, float]]:
        x_batch_sharded = jax.device_put(batch_tokens, self.sharding)
        seq_lens_sharded = jax.device_put(seq_lens, self.sharding)

        prefill_state, next_key, prefill_metrics = self.prefill_step(
            x_batch_sharded, seq_lens_sharded, self.params, key
        )
        prev_state = self.continuous_batch(prefill_state, prev_state)

        return prev_state, next_key, prefill_metrics

    def prefill_step(
        self, input_tokens: Array, seq_lens: Array, params: PyTree, key: Array
    ) -> tuple[InferenceState, Array, dict[str, float]]:
        if self.prefill_fns.get(precompiled_length := input_tokens.shape[1]) is None:
            self.prefill_fns[precompiled_length] = jax.jit(
                partial(
                    prefill,
                    self.model,
                    self.config,
                    max_prefill_prompts=self.max_prefill_prompts,
                    max_attention_length=self.max_attention_length,
                    pad_token=self.pad_token,
                    sharding=self.sharding,
                    kv_cache_sharding=self.kv_cache_sharding,
                )
            )

        with Tracker(timer=True) as t:
            out, next_key = self.prefill_fns[precompiled_length](
                input_tokens, seq_lens, params, key, self.prompt_id_offset
            )
            jax.tree.map(lambda x: x.block_until_ready(), (out, next_key))
        return out, next_key, {"ttft": t.data["time"]}

    def continuous_batch(self, prefill_prompts: InferenceState, state: InferenceState | None) -> InferenceState:
        if self.decode_fn is None:
            self.decode_fn = jax.jit(self._decode_single_loop, donate_argnums=(0,))

        global_ids = jax.device_get(prefill_prompts.prompt_id).flatten().tolist()
        local_to_global = {i: gid for i, gid in enumerate(global_ids)}

        prompt_queue: list[int] = [
            i
            for i in range(self.max_prefill_prompts)
            for _ in range(self.global_rollouts[local_to_global[i]].n_rollouts)
        ]

        if state is None:
            ids = [prompt_queue.pop() for _ in range(self.config.max_decode_batch_size)]
            state = self.create_initial_state(prefill_prompts, ids)
            for i in ids:
                self.global_rollouts[local_to_global[i]].weight_iteration.append(self.weight_iteration)

        steps, window_start = [], time.perf_counter()
        while len(prompt_queue) > 0:
            next_index = prompt_queue.pop()

            (state, tokens, logprobs, prompt_ids, n_steps) = self.decode_fn(
                state, self.params, prefill_prompts, next_index
            )

            self.finish_queue.put((tokens, logprobs, prompt_ids))

            jax.block_until_ready(state)
            self._maybe_update_params()

            self.global_rollouts[local_to_global[next_index]].weight_iteration.append(self.weight_iteration)
            steps.append(n_steps)

            if len(steps) == DECODE_METRICS_EVERY or len(prompt_queue) == 0:
                self.report_decode_metrics(steps, time.perf_counter() - window_start)
                steps, window_start = [], time.perf_counter()

        assert state is not None, "decode returned no state"
        return state

    def warmup(self):
        with Tracker(timer=True) as t:
            key = jax.device_put(jax.random.PRNGKey(0), self.sharding)
            n = self.max_prefill_prompts
            seq_len = self.config.min_prefill_length
            while seq_len <= min(self.config.warmup_seq_len, self.max_attention_length):
                logger.info(f"Warming up prefill for sequence length {seq_len}", log_for_all=True)
                tokens = jax.device_put(np.full((n, seq_len), self.pad_token, dtype=np.int32), self.sharding)
                seq_lens = jax.device_put(np.full((n,), seq_len, dtype=np.int32), self.sharding)
                _ = self.prefill_step(tokens, seq_lens, self.params, key)
                seq_len *= 2

        logger.info(f"Warmup finished in {t.data['time']:.1f}s", log_for_all=True)

    def create_initial_state(self, prefill_prompts: InferenceState, ids: list[int]) -> InferenceState:
        if self.initial_state_fn is None:
            self.initial_state_fn = jax.jit(self._create_initial_state)
        return self.initial_state_fn(prefill_prompts, jax.device_put(np.array(ids, dtype=np.int32), self.sharding))

    def _create_initial_state(self, prefill_prompts: InferenceState, ids: Array) -> InferenceState:
        batch_size = self.config.max_decode_batch_size
        kv_cache = self.model.init_kv_cache(
            batch_size, self.max_attention_length, self.kv_cache_sharding, self.config.kv_cache_dtype
        )
        state = InferenceState.get_default(
            batch_size, self.max_attention_length, prefill_prompts.key, kv_cache, self.sharding
        )
        return jax.lax.fori_loop(0, batch_size, lambda j, state: state.sub(prefill_prompts, ids[j]), state)

    def _decode_single_loop(
        self, state: InferenceState, params: PyTree, prefill_prompts: InferenceState, next_index: int
    ) -> tuple[InferenceState, Array, Array, Array, Array]:
        with jax.named_scope("single_decode_loop"):
            before_length = state.kv_cache.length
            state = jax.lax.while_loop(
                lambda state: ~jnp.any(state.stop_mask),
                lambda state: decode(
                    self.model,
                    self.config,
                    state,
                    params,
                    eos_token=self.eos_token,
                    thinking_tokens=self.thinking_tokens,
                ),
                state,
            )
            after_length = state.kv_cache.length

            index = jnp.argmax(state.stop_mask[:, 0], keepdims=True)
            tokens, logprobs, prompt_ids = (
                state.out_tokens[index],
                state.out_logprobs[index],
                state.prompt_id[index],
            )

        with jax.named_scope("sub_next_batch"):
            state = state.sub(prefill_prompts, next_index)

        return state, tokens, logprobs, prompt_ids, jnp.max(after_length - before_length)

    def finish_loop(self):
        try:
            while True:
                tokens, logprobs, prompt_ids = jax.device_get(self.finish_queue.get())
                pid = prompt_ids.item()
                rollout = self.global_rollouts[pid]
                rollout.rollout_tokens.append(tokens[0])
                rollout.rollout_logprobs.append(logprobs[0])
                if len(rollout) == rollout.n_rollouts:
                    del self.global_rollouts[pid]
                    self.publish(rollout)
        except BaseException:  # noqa: BLE001
            logger.warning(f"finish_loop crashed, exiting:\n{traceback.format_exc()}", log_for_all=True)
            os._exit(1)

    def publish(self, rollout: InferenceRollout):
        cleaned = [self.clean_sequence(t, lp) for t, lp in zip(rollout.rollout_tokens, rollout.rollout_logprobs)]
        rollout.rollout_tokens = [t for t, _ in cleaned]
        rollout.rollout_logprobs = [lp for _, lp in cleaned]
        rollout.rollout_strs = self.tokenizer.batch_decode(
            [t.tolist() for t in rollout.rollout_tokens], skip_special_tokens=False
        )
        rollout.publish(self.async_options.queues)
        pm.ready_rollouts.labels(str(self.global_worker_id)).inc()

    def clean_sequence(self, tokens: np.ndarray, logprobs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eos_idx = np.where((tokens != self.eos_token) & (tokens != self.pad_token))[0][-1] + 1
        if eos_idx == tokens.shape[0] or tokens[eos_idx] != self.eos_token:
            raise ValueError(
                "No eos token found in rollout.\nToken sequence: "
                + str(tokens)
                + "\nDetokenized string: "
                + self.model.decode_tokens(tokens)
            )
        return tokens[: eos_idx + 1], logprobs[: eos_idx + 1]

    def _maybe_update_params(self):
        if not self.async_state.weight_sync_event.is_set():
            return

        with self.async_state.n_workers_condition:
            self.async_state.n_workers_ready += 1
            self.async_state.n_workers_condition.notify_all()

        while self.async_state.weight_sync_event.is_set():
            time.sleep(0.1)

        with self.async_state.read_write_lock:
            assert self.weight_iteration < self.async_state.weight_iteration, (
                "expected new weight iteration to be greater than current weight iteration"
            )
            self.params = jax.tree.map(
                lambda x: jax.make_array_from_single_device_arrays(
                    x.shape,
                    self.sharding,
                    arrays=[s.data for s in x.addressable_shards if s.device in self.devices],
                    dtype=x.dtype,
                ),
                self.async_state.MRUparams,
            )
            self.weight_iteration = self.async_state.weight_iteration
            pm.inference_weight_iteration.labels(str(self.global_worker_id)).set(self.weight_iteration)

        logger.info(f"Params updated on inference worker {self.global_worker_id}", log_for_all=True)

    def block_until_params_update(self):
        logger.info("Waiting for initial parameters from training workers...", log_for_all=True)
        while not self.async_state.weight_sync_event.is_set():
            time.sleep(0.2)
        self._maybe_update_params()

    def tokenize(self, samples: list[Sample]) -> tuple[np.ndarray, np.ndarray]:
        inputs: list[list[int]] = [
            self.model.model.apply_chat_template(
                self.tokenizer,
                sample.system_prompt,
                sample.prompt,
                enable_thinking=self.config.think_mode,
            )
            for sample in samples
        ]

        seq_lens = np.array([len(x) for x in inputs], dtype=np.int32)
        next_power_of_two = 1 << int(seq_lens.max()).bit_length()
        padding_length = max(min(next_power_of_two, self.max_attention_length), self.config.min_prefill_length)
        inputs = [x + (padding_length - len(x)) * [self.pad_token] for x in inputs]
        tokens = np.array(inputs, dtype=np.int32)

        return tokens, seq_lens

    @property
    def max_prefill_prompts(self) -> int:
        return self.config.prefill_batch_size

    @property
    def max_attention_length(self) -> int:
        return min(self.config.max_seq_len, self.model.sequence_len)


class AsyncInferenceWorker(Worker):
    def __init__(self, trainer_config: RLTrainerConfig, async_options: AsyncOptions):
        self.inference_config = trainer_config.inference_config
        self.async_options = async_options

        self.model = Model(trainer_config.actor_config.model_config)
        self.validate_config()

        params_shape = self.model.init_abstract_state(jax.random.PRNGKey(0))["params"]
        dummy_params = jax.tree.map(
            lambda x: jnp.zeros(x.shape, dtype=self.inference_config.params_dtype), {"params": params_shape}
        )

        self.mesh = jax.sharding.Mesh(
            np.array(jax.local_devices()), axis_names=(GLOBAL_AXIS,), axis_types=(jax.sharding.AxisType.Explicit,)
        )
        self.sharding = jax.NamedSharding(self.mesh, P())

        self.worker_rank = stax.get_rank() - self.async_options.train_workers
        self.async_state = AsyncState(MRUparams=jax.device_put(dummy_params, self.sharding))
        self.transfer_server = RDMATransferServer(train_workers=self.async_options.train_workers)
        self.monitor_thread = threading.Thread(
            target=self.monitor_weight_sync, args=(self.async_state, self.async_options), daemon=True
        )
        self.monitor_thread.start()

        device_groups = np.array(jax.local_devices()).reshape(-1, self.inference_config.tp)
        self.n_replicas = device_groups.shape[0]

        workers = [
            SingleInferenceReplica(
                self.inference_config,
                self.model,
                self.async_state,
                async_options,
                i,
                self.worker_rank,
                device_groups[i],
            )
            for i in range(self.n_replicas)
        ]

        init_keys = jax.random.split(jax.random.PRNGKey(1024), len(workers))
        self.thread_workers = [threading.Thread(target=w.start, args=(init_keys[i],)) for i, w in enumerate(workers)]

    def start(self):
        for t in self.thread_workers:
            t.start()
        for t in self.thread_workers:
            t.join()

    def monitor_weight_sync(self, async_state: AsyncState, async_options: AsyncOptions):
        while True:
            if async_options.queues.weight_sync_queue.get() == "stop":
                logger.info(f"[shutdown] Rank {stax.get_rank()} received stop signal, exiting", log_for_all=True)
                os._exit(0)

            logger.info(
                f"[weight_sync] Rank {stax.get_rank()} received sync signal from train worker, syncing weights to latest parameters...",
                log_for_all=True,
            )

            with async_state.n_workers_condition:
                async_state.n_workers_ready = 0
                async_state.weight_sync_event.set()
                async_state.n_workers_condition.wait_for(
                    lambda: async_state.n_workers_ready >= self.n_replicas, timeout=60
                )
                if async_state.n_workers_ready < self.n_replicas:
                    logger.warning(f"Got {async_state.n_workers_ready} signals, expected {self.n_replicas}")

            shapes = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), async_state.MRUparams)
            with async_state.read_write_lock:
                jax.tree.map(lambda x: x.delete(), async_state.MRUparams)
                async_state.MRUparams = self.transfer_server.transfer(shapes)
                async_state.weight_iteration += 1

            async_state.weight_sync_event.clear()

    def validate_config(self):
        check(
            jax.local_device_count() % self.inference_config.tp == 0,
            f"tp {self.inference_config.tp} must divide local device count {jax.local_device_count()}",
        )
        check(
            self.inference_config.max_seq_len <= self.model.sequence_len,
            f"expected inference max seq len {self.inference_config.max_seq_len} to be less than model sequence length {self.model.sequence_len}",
        )
        check(
            self.inference_config.max_seq_len & (self.inference_config.max_seq_len - 1) == 0,
            f"max_seq_len must be a power of 2, got {self.inference_config.max_seq_len}",
        )
        check(
            self.inference_config.min_prefill_length & (self.inference_config.min_prefill_length - 1) == 0,
            f"min_prefill_length must be a power of 2, got {self.inference_config.min_prefill_length}",
        )
        check(
            self.inference_config.min_prefill_length >= 128,
            "Flash-attention prefill requires min prefill length of 128",
        )

        if self.inference_config.reasoning_budget is not None:
            answer_tokens = min(1024, self.inference_config.max_seq_len // 2)
            check(
                self.inference_config.reasoning_budget <= self.inference_config.max_seq_len - answer_tokens,
                f"Reasoning budget {self.inference_config.reasoning_budget} must be less than or equal to {self.inference_config.max_seq_len - answer_tokens} to account answer tokens",
            )

        check(
            self.inference_config.think_mode or self.inference_config.reasoning_budget is None,
            "Reasoning budget should be None when think_mode is disabled",
        )

        prefill_batch_size = self.inference_config.prefill_batch_size
        check(prefill_batch_size > 0, f"prefill_batch_size must be positive, got {prefill_batch_size}")

        if self.inference_config.warmup_seq_len is not None:
            warmup_seq_len = self.inference_config.warmup_seq_len
            check(
                warmup_seq_len & (warmup_seq_len - 1) == 0, f"warmup_seq_len must be a power of 2, got {warmup_seq_len}"
            )

        check(
            self.inference_config.top_k is None or self.inference_config.top_k > 0,
            f"top_k must be positive, got {self.inference_config.top_k}",
        )

        check(
            self.inference_config.top_p is None or 0.0 < self.inference_config.top_p <= 1.0,
            f"top_p must be in the range (0, 1], got {self.inference_config.top_p}",
        )

        if self.inference_config.tp > 1:
            raise NotImplementedError("tp >1 is not supported right now")
