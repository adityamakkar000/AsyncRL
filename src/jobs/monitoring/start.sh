#!/usr/bin/env bash
set -euo pipefail

PROJECT="${GCLOUD_TPU_PROJECT:?set GCLOUD_TPU_PROJECT}"
HERE="$(cd "$(dirname "$0")" && pwd)"
STATE="${ASYNCRL_MONITORING_DIR:-$HOME/.asyncrl_monitoring}"
PORT=9400
DISCOVER_EVERY="${DISCOVER_EVERY:-30}"
mkdir -p "$STATE/prometheus" "$STATE/grafana"

trap 'kill $(jobs -p) 2>/dev/null' EXIT

discover() {
  gcloud compute tpus tpu-vm list --project="$PROJECT" --zone=- --filter="state=READY" --format=json |
    jq --arg port "$PORT" '[.[] | (.name | split("/")) as $n | .networkEndpoints | to_entries[]
      | {targets: ["\(.value.accessConfig.externalIp):\($port)"], labels: {tpu: $n[5], zone: $n[3], host: "\(.key)"}}]' \
    > "$STATE/targets.json.tmp" && mv "$STATE/targets.json.tmp" "$STATE/targets.json" || true
}

discover
cp "$HERE/prometheus.yml" "$STATE/prometheus.yml"

prometheus --config.file="$STATE/prometheus.yml" --storage.tsdb.path="$STATE/prometheus" \
  --web.listen-address=127.0.0.1:9090 > "$STATE/prometheus.log" 2>&1 &

GRAFANA_HOME="$(brew --prefix grafana)/share/grafana"
ASYNCRL_DASHBOARDS="$HERE/grafana/dashboards" \
GF_PATHS_DATA="$STATE/grafana" \
GF_PATHS_LOGS="$STATE/grafana" \
GF_PATHS_PROVISIONING="$HERE/grafana/provisioning" \
GF_SERVER_HTTP_ADDR="${GRAFANA_ADDR:-127.0.0.1}" \
GF_AUTH_ANONYMOUS_ENABLED=true \
GF_AUTH_ANONYMOUS_ORG_ROLE=Admin \
GF_AUTH_DISABLE_LOGIN_FORM=true \
  grafana server --homepath "$GRAFANA_HOME" > "$STATE/grafana.log" 2>&1 &

echo "grafana http://${GRAFANA_ADDR:-localhost}:3000/d/asyncrl  prometheus http://localhost:9090"
while true; do
  sleep "$DISCOVER_EVERY"
  discover
done
