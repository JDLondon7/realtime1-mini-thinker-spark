#!/usr/bin/env bash
# Stop and remove the container serve.sh started.
set -euo pipefail
CONTAINER=${CONTAINER:-realtime1-thinker}
docker rm -f "$CONTAINER"
