from prometheus_client import Counter, Gauge, Histogram, start_http_server

METRICS_PORT = 9400

TIME_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)

decode_steps = Counter("asyncrl_decode_steps", "Decode steps run", ["worker"])
decode_tokens = Counter("asyncrl_decode_tokens", "Tokens decoded across the decode batch", ["worker"])
decode_seconds = Counter("asyncrl_decode_seconds", "Wall time spent in decode windows", ["worker"])
ready_rollouts = Counter("asyncrl_ready_rollouts", "Prompt groups finished and published", ["worker"])
eval_prompts = Counter("asyncrl_eval_prompts", "Eval prompts pulled by inference", ["worker"])
prefill_seconds = Histogram(
    "asyncrl_prefill_seconds", "Prefill (time to first token)", ["worker"], buckets=TIME_BUCKETS
)
get_prompts_seconds = Histogram(
    "asyncrl_get_prompts_seconds", "Time waiting for prompts", ["worker"], buckets=TIME_BUCKETS
)
rollout_loop_seconds = Histogram(
    "asyncrl_rollout_loop_seconds", "One prefill + decode loop", ["worker"], buckets=TIME_BUCKETS
)
device_memory_gb = Gauge("asyncrl_device_memory_gb", "Device memory", ["worker", "kind"])
inference_weight_iteration = Gauge("asyncrl_inference_weight_iteration", "Weight iteration in use", ["worker"])

rollouts_scored = Counter("asyncrl_rollouts_scored", "Rollout groups scored")
rollouts_consumed = Counter("asyncrl_rollouts_consumed", "Rollout groups consumed by the trainer")
rollouts_filtered = Counter("asyncrl_rollouts_filtered", "Rollout groups dropped", ["reason"])
scores = Counter("asyncrl_scores", "Completion scores by status", ["status"])
score_seconds = Histogram("asyncrl_score_seconds", "Submit to scored latency per group", buckets=TIME_BUCKETS)
consumed_lag = Histogram(
    "asyncrl_consumed_lag", "Off-policy lag of consumed rollouts", buckets=(0, 1, 2, 3, 4, 6, 8, 16)
)
queue_size = Gauge("asyncrl_queue_size", "Items waiting in a queue", ["queue"])
train_step = Gauge("asyncrl_train_step", "Current train step")
trainer_weight_iteration = Gauge("asyncrl_trainer_weight_iteration", "Latest weight iteration published by the trainer")


def serve(port: int = METRICS_PORT) -> None:
    start_http_server(port)
