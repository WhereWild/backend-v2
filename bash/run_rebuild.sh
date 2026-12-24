#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

# Usage: run_rebuild.sh [--push] [--force] [--stage STAGE] [--re-enrich]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$REPO_DIR/logs"

mkdir -p "$LOG_DIR"
exec >> "$LOG_DIR/rebuild.log" 2>&1

# One rebuild at a time: the monthly cron must not start on top of a long run.
LOCK_FILE="$LOG_DIR/rebuild.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) [run_rebuild] already running, skipping"
    exit 0
fi

docker compose -f "$REPO_DIR/docker-compose.yml" up -d gdal
# choom: should the machine run out of memory, stop the rebuild and not something else on it.
docker compose -f "$REPO_DIR/docker-compose.yml" exec -T --user ubuntu -e PYTHONUNBUFFERED=1 gdal \
    bash -lc ". /etc/wherewild_aliases.sh; cd /workspace && choom -n 700 -- uv run --env-file /workspace/.env python -u -m scripts.rebuild $*"
