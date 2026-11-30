#!/bin/sh
set -eu

repo=$(CDPATH= cd "$(dirname "$0")/../.." && pwd)
python_bin=${ALPHA_FACTORY_PYTHON:-python3}
node_bin=${ALPHA_FACTORY_NODE:-node}
research_port=${ALPHA_FACTORY_RESEARCH_PORT:-${ADMISSIONS_RESEARCH_PORT:-18811}}
operations_port=${ALPHA_FACTORY_OPERATIONS_PORT:-${ADMISSIONS_OPERATIONS_PORT:-18812}}
research_url="http://127.0.0.1:$research_port"
operations_url="http://127.0.0.1:$operations_port"
ops="$repo/showcase/native_operations"

if ! test -f "$ops/node_modules/next/dist/bin/next"; then
    printf '%s\n' 'Install the pinned Operations dependencies before starting the preview.' >&2
    exit 1
fi
cd "$repo"
"$python_bin" -m showcase.native_operations.export
"$python_bin" -m showcase.native_operations.export_market

ALPHA_FACTORY_OPERATIONS_URL="$operations_url" "$python_bin" -m streamlit run \
    showcase/native_research_app.py --server.address 127.0.0.1 --server.port "$research_port" \
    --server.headless true --server.fileWatcherType none &
research_pid=$!
(
    cd "$ops"
    NEXT_TELEMETRY_DISABLED=1 NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL="$research_url" \
        exec "$node_bin" node_modules/next/dist/bin/next dev --webpack --hostname 127.0.0.1 --port "$operations_port"
) &
operations_pid=$!
stop_previews() {
    kill "$research_pid" "$operations_pid" 2>/dev/null || true
    wait "$research_pid" "$operations_pid" 2>/dev/null || true
}
trap stop_previews EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'Research %s\nOperations %s\n' "$research_url" "$operations_url"
while kill -0 "$research_pid" 2>/dev/null && kill -0 "$operations_pid" 2>/dev/null; do
    sleep 1
done
printf '%s\n' 'A preview process exited. See its startup output.' >&2
exit 1
