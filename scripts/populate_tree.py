# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Stream occurrence.txt (DWCA) into one consolidated occurrences.parquet.

occurrence.txt and multimedia.txt are parsed by several processes, a stretch of
bytes each (scripts.build_tree.read_export), into unsorted parquet files. A single
DuckDB pass then adds each observation's photo and sorts by taxon_key, so
single-taxon reads get row-group pruning, and writes the final
data/taxonomy/occurrences.parquet. The photos are joined there, not looked up
while parsing: a dict of them took ~25 GB at 71M observations. No dedup on
catalogNumber: it's the iNaturalist observation ID, unique by construction — see
_consolidate.

Rows carry only taxon_key, not the taxon's path — the taxonomy tree
(path, rank, ancestry) already lives in the in-memory catalog
(util.taxa.load_catalog), keyed by taxon_key, so there is no reason to
duplicate a taxon's ~100-byte path string onto every one of its occurrence
rows. Subtree-scoped reads resolve a taxon_key set from the catalog
(iter_descendants) and join/filter against that instead.

Rows are matched to a catalog entry by taxonKey, or by scientificName if the
catalog doesn't have the key (see scripts.build_tree.TaxonRouter).
"""

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from config.config import load_config
from scripts.build_tree import (
    TaxonRouter,
    _is_usable_license,
    _normalize_license_url,
    file_parts,
    parse_pool,
    read_export,
)
from util.gis import hilbert_index
from util.isolation import run_isolated
from util.memory import DUCKDB_MEMORY_LIMIT
from util.taxa import load_catalog, load_name_index

CONFIG = load_config("global")

OCCURRENCE_PATH = Path("data/occurrences/occurrence.txt")
MULTIMEDIA_PATH = Path("data/occurrences/multimedia.txt")
OCCURRENCES_FILE = Path("data/taxonomy/occurrences.parquet")
CATALOG_NUMBER_INDEX_FILE = Path("data/taxonomy/catalog_number_index.parquet")

# _consolidate's dedup+sort over the full occurrences table (tens of
# millions of rows) has no natural batching point the way the streaming
# parse above does — it's one DuckDB window function + ORDER BY. A bare
# duckdb.connect() has no temp_directory, so on an in-memory connection it
# never spills to disk and just keeps growing until the OS OOM-kills it
# (confirmed in practice: a 60M-row consolidation hit 61GB RSS and got
# killed). Capping memory_limit well under total RAM and giving it a real
# temp_directory to spill into turns that into "slower", not "crashes".
_DUCKDB_SPILL_DIR = Path("data/tmp/duckdb_spill")
_DUCKDB_MEMORY_LIMIT = DUCKDB_MEMORY_LIMIT


def _duckdb_connect() -> duckdb.DuckDBPyConnection:
    _DUCKDB_SPILL_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{_DUCKDB_MEMORY_LIMIT}'")
    con.execute(f"PRAGMA temp_directory='{_DUCKDB_SPILL_DIR.as_posix()}'")
    # Both call sites below have their own explicit ORDER BY, which already
    # overrides whatever row order the scan emits — so there's no reason to
    # also pay for insertion-order preservation's default-on per-thread
    # buffering. See scripts/carry_forward.py's _duckdb_connect for the
    # concrete OOM this was confirmed to cause on the equivalent join+sort.
    con.execute("PRAGMA preserve_insertion_order=false")
    con.execute("PRAGMA threads=4")
    return con


# Rows buffered in memory, per process, before a flush to the unsorted temp file.
BATCH_ROWS = 100_000

OCCURRENCE_DELIMITER = "|"

SCHEMA = pa.schema([
    ("decimalLatitude",               pa.float64()),
    ("decimalLongitude",              pa.float64()),
    ("catalogNumber",                 pa.string()),
    ("hilbertIdx",                    pa.int32()),
    ("eventTimestamp",                pa.int64()),
    ("coordinateUncertaintyInMeters", pa.float64()),
    ("obscured",                      pa.string()),
    ("gbifRegion",                    pa.string()),
    ("level0Gid",                     pa.string()),
    ("level1Gid",                     pa.string()),
    ("level2Gid",                     pa.string()),
    ("dp",                            pa.string()),
    ("vitality",                      pa.string()),
    ("rcs",                           pa.string()),
    ("lifeStage",                     pa.string()),
    ("sex",                           pa.string()),
    ("taxon_key",                     pa.string()),
    ("mediaUrl",                      pa.string()),
    ("mediaAttribution",              pa.string()),
    ("mediaLicense",                  pa.string()),
])
_MEDIA_COLUMNS = ("mediaUrl", "mediaAttribution", "mediaLicense")
# Parsed occurrences have the gbifID in place of the photo, to join it by
PARSED_SCHEMA = pa.schema([("gbifID", pa.int64()), *(f for f in SCHEMA if f.name not in _MEDIA_COLUMNS)])
MEDIA_SCHEMA = pa.schema([("gbifID", pa.int64()), ("position", pa.int64()), *(SCHEMA.field(c) for c in _MEDIA_COLUMNS)])

_OCCURRENCE_COLUMNS = (
    "gbifID", "taxonKey", "scientificName", "taxonRank", "decimalLatitude", "decimalLongitude", "catalogNumber",
    "coordinateUncertaintyInMeters", "eventDate", "eventTime", "informationWithheld", "gbifRegion",
    "level0Gid", "level1Gid", "level2Gid", "dynamicProperties", "vitality", "reproductiveCondition",
    "lifeStage", "sex",
)
_MULTIMEDIA_COLUMNS = ("gbifID", "identifier", "license", "rightsHolder", "creator")


def _parse_timestamp(date: str, time: str) -> int | None:
    date = (date or "").strip()
    time = (time or "").strip()
    if not date:
        return None
    try:
        date_only = date.split("T")[0]
        if time and time.lower() != "na":
            dt = datetime.fromisoformat(f"{date_only}T{time}")
        else:
            dt = datetime.fromisoformat(date)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return int(dt.timestamp())
    except (ValueError, TypeError):
        return None


def _parse_dp(raw: str) -> str:
    """Extract evidenceOfPresence from dynamicProperties JSON, joined by |."""
    if not raw:
        return ""
    obj = json.loads(raw)
    ev = obj.get("evidenceOfPresence", "")
    if isinstance(ev, list):
        return OCCURRENCE_DELIMITER.join(ev)
    return ev or ""


def _parse_obscured(info_withheld: str) -> str:
    if not info_withheld:
        return "No"
    return "Hidden" if info_withheld.split(" ")[-1] == "taxon" else "Obscured"


class _Rows:
    """Rows on their way into one parquet file, written BATCH_ROWS at a time.
    No file without rows."""

    def __init__(self, path: Path, schema: pa.Schema) -> None:
        self._path, self._schema, self._writer = path, schema, None
        self._rows: list[tuple] = []
        self.written = 0

    def add(self, row: tuple) -> None:
        self._rows.append(row)
        if len(self._rows) >= BATCH_ROWS:
            self._flush()

    def _flush(self) -> None:
        if not self._rows:
            return
        if self._writer is None:
            self._writer = pq.ParquetWriter(self._path, self._schema, compression="zstd")
        self._writer.write_table(pa.table(
            [pa.array(values, type=field.type) for field, values in zip(self._schema, zip(*self._rows))], schema=self._schema,
        ))
        self.written += len(self._rows)
        self._rows = []

    def close(self) -> None:
        self._flush()
        if self._writer is not None:
            self._writer.close()


def _parse_media_part(path: Path, part: tuple[int, int], dest: Path) -> int:
    """Write the photo of every gbifID in a part of multimedia.txt. Returns how many.

    A gbifID can have several media rows, one after the other; only the first one
    is considered (no scanning ahead for a "better" one), and it's kept only if
    _is_usable_license accepts its license — the same permissive-license bar
    build_tree.py already applies to GBIF backup images, so callers don't
    need to reason about two different license policies.
    """
    rows = _Rows(dest, MEDIA_SCHEMA)
    previous = None
    for position, (gbif_id, identifier, license_raw, rights_holder, creator) in read_export(path, _MULTIMEDIA_COLUMNS, part):
        if gbif_id == previous or not gbif_id:
            continue
        previous = gbif_id
        if identifier and _is_usable_license(license_raw):
            rows.add((int(gbif_id), position, identifier, rights_holder or creator, _normalize_license_url(license_raw)))
    rows.close()
    return rows.written


def _consolidate(parsed: Path, dest: Path | None = None) -> None:
    """Add the photos, sort by taxon_key and write the final occurrences.parquet.

    `parsed`: folder with occurrences_*.parquet and media_*.parquet.

    No dedup on catalogNumber: it's the iNaturalist observation ID, unique
    by construction, so a first-seen-wins pass over every row would only be
    paying for a guarantee the data already provides — and the window
    function driving that pass was the single biggest memory cost of this
    step (confirmed: it OOM-killed a 60M-row run at 61GB RSS). A stray
    duplicate would still get caught downstream — carry_forward.py already
    dedupes its old-tree side defensively regardless of this file.
    """
    dest = dest or OCCURRENCES_FILE
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(".parquet.tmp")
    con = _duckdb_connect()
    occurrences = f"read_parquet('{(parsed / 'occurrences_*.parquet').as_posix()}')"
    if any(parsed.glob("media_*.parquet")):
        media = f"read_parquet('{(parsed / 'media_*.parquet').as_posix()}')"
        # The rows of a gbifID that a part boundary cuts through, or that aren't
        # together after all, would otherwise repeat its observation.
        con.execute(f'CREATE TEMP TABLE repeated AS SELECT "gbifID" FROM {media} GROUP BY 1 HAVING count(*) > 1')
        con.execute(f"""
            CREATE TEMP VIEW media AS
            SELECT * FROM {media} WHERE "gbifID" NOT IN (SELECT "gbifID" FROM repeated)
            UNION ALL
            SELECT * FROM {media} WHERE "gbifID" IN (SELECT "gbifID" FROM repeated)
            QUALIFY row_number() OVER (PARTITION BY "gbifID" ORDER BY position) = 1
        """)
        source = f'{occurrences} o LEFT JOIN media m ON o."gbifID" = m."gbifID"'
        select = ", ".join(f'm."{f.name}"' if f.name in _MEDIA_COLUMNS else f'o."{f.name}"' for f in SCHEMA)
    else:
        source = f"{occurrences} o"
        select = ", ".join(f'NULL::VARCHAR AS "{f.name}"' if f.name in _MEDIA_COLUMNS else f'o."{f.name}"' for f in SCHEMA)
    con.execute(f"""
        COPY (
            SELECT {select} FROM {source}
            ORDER BY o.taxon_key
        ) TO '{tmp_dest.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 50000)
    """)
    con.close()
    tmp_dest.replace(dest)


def _build_catalog_number_index(src: Path | None = None, dest: Path | None = None) -> None:
    """Write catalogNumber -> (taxon_key, lat, lon), sorted by catalogNumber.

    occurrences.parquet itself is sorted by taxon_key for taxon-scoped reads
    — a catalogNumber lookup (e.g. GET /occurrence/{id}, resolving an
    inaturalist observation id to its taxon) against that file would need a
    full scan. This is a narrow, catalogNumber-sorted copy so a point lookup
    gets row-group pruning instead. lat/lon are carried along so that one
    lookup is enough to place the highlighted point on the map — no second
    read against occurrences.parquet needed. Media/timestamp deliberately
    aren't carried here: for an ingested observation, the frontend already
    has those from its normal /species/{id}/occurrences fetch once it lands
    on the species page, so returning them again here would be redundant.
    """
    src = src or OCCURRENCES_FILE
    dest = dest or CATALOG_NUMBER_INDEX_FILE
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(".parquet.tmp")
    con = _duckdb_connect()
    con.execute(f"""
        COPY (
            SELECT "catalogNumber", taxon_key, "decimalLatitude", "decimalLongitude"
            FROM read_parquet('{src.as_posix()}')
            ORDER BY "catalogNumber"
        ) TO '{tmp_dest.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 50000)
    """)
    con.close()
    tmp_dest.replace(dest)


# Share of name-routable occurrence rows (leaf rank, coordinates, catalog
# number, scientific name) that may be dropped before populate aborts.
# Ambiguous = unknown taxonKey and the name maps to >1 catalog taxon; the Dec 2026 GBIF synonym-rank
# change silently dropped ~10M rows (~15%) this way. Unmatched = name not in
# the catalog at all; that baseline wasn't measured yet, so its limit is a
# loose guess meant only to catch wholesale breakage.
MAX_AMBIGUOUS_FRACTION = 0.005
MAX_UNMATCHED_FRACTION = 0.10


def check_routing_losses(written: int, unmatched: int, ambiguous: int) -> None:
    total = written + unmatched + ambiguous
    if not total:
        return
    amb, unm = ambiguous / total, unmatched / total
    print(
        f"  Routing: {written:,} written, {unmatched:,} unmatched ({unm:.2%}), "
        f"{ambiguous:,} ambiguous ({amb:.2%}) of {total:,} routable rows",
        flush=True,
    )
    problems = []
    if amb > MAX_AMBIGUOUS_FRACTION:
        problems.append(f"{ambiguous:,} rows ({amb:.2%}) matched >1 catalog taxon by name (limit {MAX_AMBIGUOUS_FRACTION:.2%})")
    if unm > MAX_UNMATCHED_FRACTION:
        problems.append(f"{unmatched:,} rows ({unm:.2%}) matched no catalog taxon (limit {MAX_UNMATCHED_FRACTION:.2%})")
    if problems:
        raise RuntimeError(
            "populate_tree would drop too many occurrences: " + "; ".join(problems)
            + ". Likely a GBIF export format change; previous occurrences.parquet left untouched."
        )


# Largest drop in total occurrence rows vs the previous tree before populate
# aborts. The iNat export only grows month to month (+0.7M to +2.2M rows); the
# Dec 2026 export bug lost ~14% (69.9M -> ~60M). A new silent loss that slips
# under the per-cause limits above still shows up here.
MAX_ROW_DROP_FRACTION = float(os.environ.get("WW_MAX_ROW_DROP_PCT", "5")) / 100
# Where rebuild.py stages the previous tree for carry_forward (absent with --re-enrich).
OLD_TREE_PATH = Path("data/tmp/old_occurrences.parquet")


def check_row_drop(written: int, old_path: Path | None = None) -> None:
    old_path = old_path or OLD_TREE_PATH
    if not old_path.exists():
        return
    old = pq.ParquetFile(old_path).metadata.num_rows
    if not old:
        return
    drop = (old - written) / old
    print(f"  Rows vs previous tree: {written:,} now, {old:,} before ({-drop:+.2%})", flush=True)
    if drop > MAX_ROW_DROP_FRACTION:
        raise RuntimeError(
            f"populate_tree would shrink the tree from {old:,} to {written:,} occurrences "
            f"({drop:.1%} drop, limit {MAX_ROW_DROP_FRACTION:.0%}). Likely a GBIF export or "
            "routing change; previous tree left in place for carry_forward."
        )


def _finalize_occurrences(parsed: Path, dest: Path, index_dest: Path) -> None:
    print("  Consolidating into occurrences.parquet...", flush=True)
    _consolidate(parsed, dest)
    print("  Building catalogNumber index...", flush=True)
    _build_catalog_number_index(dest, index_dest)


def main() -> None:
    # Parsing and consolidation run in separate processes (util.isolation), so
    # that nothing the first leaves in memory adds to DuckDB's sort.
    parsed = OCCURRENCES_FILE.parent / ".occurrences_parsed"
    shutil.rmtree(parsed, ignore_errors=True)
    parsed.mkdir(parents=True)
    try:
        run_isolated(_route_occurrences, OCCURRENCE_PATH, MULTIMEDIA_PATH, parsed)
        if any(parsed.glob("occurrences_*.parquet")):
            run_isolated(_finalize_occurrences, parsed, OCCURRENCES_FILE, CATALOG_NUMBER_INDEX_FILE)
    finally:
        shutil.rmtree(parsed, ignore_errors=True)

    # Only remove the occurrences dir when it's the real pipeline path (not a test tmp dir).
    occ_dir = OCCURRENCE_PATH.parent
    if occ_dir.name == "occurrences":
        shutil.rmtree(occ_dir, ignore_errors=True)


_parser: dict = {}


def _start_parser(occurrence_path: Path, multimedia_path: Path, parsed: Path) -> None:
    _parser.update(
        router=TaxonRouter(load_catalog(), load_name_index()),
        occurrence_path=occurrence_path, multimedia_path=multimedia_path, parsed=parsed,
    )


def _float(text: str) -> float | None:
    try:
        return float(text) if text else None
    except ValueError:
        return None


def _parse_occurrence_part(path: Path, part: tuple[int, int], dest: Path) -> tuple[int, int, int, int]:
    """Write the routable occurrences of a part. Returns (read, written, unmatched, ambiguous)."""
    router = _parser["router"]
    rows = _Rows(dest, PARSED_SCHEMA)
    read = unmatched = ambiguous = 0
    for _, (
        gbif_id, taxon_key, name, reported_rank, lat_raw, lon_raw, catalog_number, uncertainty, date, time,
        withheld, region, level0, level1, level2, properties, vitality, rcs, life_stage, sex,
    ) in read_export(path, _OCCURRENCE_COLUMNS, part):
        read += 1
        rank, key = router.route(taxon_key, name, reported_rank)
        if rank not in CONFIG.leaf_rank_set or not catalog_number or not name:
            continue
        lat, lon = _float(lat_raw), _float(lon_raw)
        if lat is None or lon is None:
            continue
        # Skip unmatched and ambiguous (homonym) names rather than guess.
        if key is None:
            unmatched += 1
            continue
        if key == TaxonRouter.AMBIGUOUS:
            ambiguous += 1
            continue
        rows.add((
            int(gbif_id) if gbif_id else None, lat, lon, catalog_number, hilbert_index(lat, lon), _parse_timestamp(date, time),
            _float(uncertainty), _parse_obscured(withheld), region or None, level0 or None, level1 or None, level2 or None,
            _parse_dp(properties), vitality.lower(), rcs, life_stage.lower(), sex.lower(), key,
        ))
    rows.close()
    return read, rows.written, unmatched, ambiguous


def _parse_part(job: tuple[str, int, tuple[int, int]]) -> tuple[str, tuple[int, ...]]:
    kind, number, part = job
    dest = _parser["parsed"] / f"{kind}_{number:05d}.parquet"
    if kind == "media":
        return kind, (_parse_media_part(_parser["multimedia_path"], part, dest),)
    return kind, _parse_occurrence_part(_parser["occurrence_path"], part, dest)


def _route_occurrences(occurrence_path: Path, multimedia_path: Path, parsed: Path) -> None:
    """Parse both files into `parsed`, every occurrence with its catalog taxon."""
    jobs = [("occurrences", i, part) for i, part in enumerate(file_parts(occurrence_path))]
    if multimedia_path.exists():
        jobs += [("media", i, part) for i, part in enumerate(file_parts(multimedia_path))]
    totals = {"occurrences": np.zeros(4, dtype=np.int64), "media": np.zeros(1, dtype=np.int64)}
    with parse_pool(_start_parser, occurrence_path, multimedia_path, parsed) as run:
        for i, (kind, counts) in enumerate(run(_parse_part, jobs), 1):
            totals[kind] += counts
            if i % 10 == 0:  # pragma: no cover
                print(f"  {i}/{len(jobs)} parts, {totals['occurrences'][1]:,} written...", flush=True)
    read, written, unmatched, ambiguous = totals["occurrences"].tolist()
    print(f"Done reading. {read:,} rows read, {written:,} written, {totals['media'][0]:,} usable-license media links.")
    # Raising here keeps the previous occurrences.parquet and occurrence.txt, so
    # the stage can be rerun once the catalog is fixed.
    check_routing_losses(written, unmatched, ambiguous)
    check_row_drop(written)


if __name__ == "__main__":  # pragma: no cover
    main()
