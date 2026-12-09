#!/usr/bin/env bash
set -euo pipefail

RUN="${1:?usage: start.sh <run-name> <host-ip> [<host-ip> ...]}"
shift
[ "$#" -gt 0 ] || { echo "need at least one host ip" >&2; exit 1; }

HERE="$(cd "$(dirname "$0")" && pwd)"
STATE="${ASYNCRL_MONITORING_DIR:-$HOME/.asyncrl_monitoring}"
SSH_USER="${SSH_USER:-$USER}"
REMOTE_PORT=9400
BASE_PORT=9401
mkdir -p "$STATE/prometheus" "$STATE/grafana"

pids=()
cleanup() { kill "${pids[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

targets="["
i=0
for ip in "$@"; do
  port=$((BASE_PORT + i))
  ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
    -L "$port:localhost:$REMOTE_PORT" "$SSH_USER@$ip" &
  pids+=($!)
  [ "$i" -gt 0 ] && targets+=","
  targets+="{\"targets\":[\"localhost:$port\"],\"labels\":{\"run\":\"$RUN\",\"host\":\"$i\",\"ip\":\"$ip\"}}"
  i=$((i + 1))
done
echo "$targets]" > "$STATE/targets.json"
cp "$HERE/prometheus.yml" "$STATE/prometheus.yml"

prometheus --config.file="$STATE/prometheus.yml" --storage.tsdb.path="$STATE/prometheus" \
  --web.listen-address=127.0.0.1:9090 > "$STATE/prometheus.log" 2>&1 &
pids+=($!)

GRAFANA_HOME="$(brew --prefix grafana)/share/grafana"
ASYNCRL_DASHBOARDS="$HERE/grafana/dashboards" \
GF_PATHS_DATA="$STATE/grafana" \
GF_PATHS_LOGS="$STATE/grafana" \
GF_PATHS_PROVISIONING="$HERE/grafana/provisioning" \
GF_SERVER_HTTP_ADDR=127.0.0.1 \
GF_AUTH_ANONYMOUS_ENABLED=true \
GF_AUTH_ANONYMOUS_ORG_ROLE=Admin \
GF_AUTH_DISABLE_LOGIN_FORM=true \
  grafana server --homepath "$GRAFANA_HOME" > "$STATE/grafana.log" 2>&1 &
pids+=($!)

echo "run=$RUN hosts=$* -> grafana http://localhost:3000/d/asyncrl  prometheus http://localhost:9090"
wait
