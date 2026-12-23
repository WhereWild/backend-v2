# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared memory budget for the rebuild pipeline.

Each pipeline stage, and each heavy phase inside one, runs in its own process
(util.isolation), so at any time one phase has the machine to itself. Its
budget: one DuckDB query (DUCKDB_MEMORY_LIMIT) plus the phase's own Python data.
The default fits a 64 GB host; override it in .env on smaller ones.
"""

from __future__ import annotations

import os

DUCKDB_MEMORY_LIMIT = os.environ.get("WW_DUCKDB_MEMORY_LIMIT", "28GB")
