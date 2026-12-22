# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Full taxonomy rebuild pipeline.

Checks GBIF for new iNat crawl data. If new data is available, wipes the
data directory (preserving sync_state.json) and runs the full pipeline:
  1. sync_gbif     — download taxonomy + occurrence data from GBIF
  2. build_tree    — build catalog, ID maps, names, and images
  3. populate_tree — stream occurrence.txt → per-taxon parquet files
  4. carry_forward — carry enrichment forward from the prior tree
  5. process_gadm  — download GADM GeoPackage + build location tables and catalog
  6. download_gis  — download all GIS layers (runs every scripts/gis/download_*.py)
  7. build_overviews — build COG overviews for all GIS layers
  8. prop_metadata   — embed /gis-editor metadata (data type + legend) into GIS layers
  9. enrich_tree     — sample GIS layer values into per-taxon occurrence parquets
 10. enrich_temporal — enrich occurrences with time-windowed ERA5 weather statistics
 11. occurrence_tiles — build the map-tile index of displayable occurrences
 12. process_tree             — compute per-taxon summary statistics and KDE density graphs
 13. process_tree_rankings    — compute relative rankings across all taxa
 14. process_tree_consolidate — build global stats files
 15. push            — sync data/ to production server (only with --push)

Pipeline state is written to sync_state.json["pipeline"] so an external
process (e.g. a Discord bot) can poll it without coupling to this script.
The 4am system reboot is delayed via systemd-inhibit until the pipeline
finishes.
"""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import threading
import traceback as tb
from datetime import UTC, datetime
from pathlib import Path

import httpx
import psutil

import scripts.build_occurrence_tiles as build_occurrence_tiles
import scripts.build_tree as build_tree
import scripts.carry_forward as carry_forward
import scripts.enrich_temporal as enrich_temporal
import scripts.enrich_tree as enrich_tree
import scripts.gis.build_overviews as build_overviews
import scripts.gis.process_gadm as process_gadm
import scripts.gis.prop_metadata as prop_metadata
import scripts.populate_tree as populate_tree
import scripts.process_tree as process_tree
import scripts.sync_gbif as sync_gbif
from config.config import load_config
from util.atomic import write_json_atomic
from util.disk import start_disk_watchdog
from util.isolation import run_isolated

DATA_DIR = Path("data")
SYNC_STATE_PATH = Path("data/sync_state.json")
OLD_OCCURRENCES_STAGE = Path("data/tmp/old_occurrences.parquet")
NOTIFY_URL = os.environ.get("WHEREWILD_NOTIFY_URL", "")
STATUS_PUSH_URL = os.environ.get("WHEREWILD_STATUS_PUSH_URL", "")
SKIPPABLE_REBUILD_STAGES: frozenset[str] = frozenset(
    s.strip() for s in os.environ.get("SKIPPABLE_REBUILD_STAGES", "").split(",") if s.strip()
)


# ---------------------------------------------------------------------------
# sync_state helpers
# ---------------------------------------------------------------------------

def _read_sync_state() -> dict:
    return json.loads(SYNC_STATE_PATH.read_text()) if SYNC_STATE_PATH.exists() else {}


def _write_sync_state(state: dict) -> None:
    SYNC_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(SYNC_STATE_PATH, state)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _update_pipeline(updates: dict) -> None:
    state = _read_sync_state()
    pipeline = state.get("pipeline", {})
    pipeline.update(updates)
    state["pipeline"] = pipeline
    _write_sync_state(state)
    _push_pipeline_state(pipeline)


def _set_stage(name: str, status: str, peak_rss_mb: float | None = None) -> None:
    state = _read_sync_state()
    pipeline = state.get("pipeline", {})
    pipeline["stage"] = name
    stages = pipeline.get("stages", {})
    entry = stages.get(name, {}) if isinstance(stages.get(name), dict) else {}
    entry["status"] = status
    if status == "in_progress":
        entry["started_at"] = _now()
    elif status == "completed":
        entry["finished_at"] = _now()
    if peak_rss_mb is not None:
        entry["peak_rss_mb"] = round(peak_rss_mb)
    stages[name] = entry
    pipeline["stages"] = stages
    state["pipeline"] = pipeline
    _write_sync_state(state)
    _push_pipeline_state(pipeline)


# ---------------------------------------------------------------------------
# notifications
# ---------------------------------------------------------------------------

def notify(event: str, payload: dict) -> None:
    """POST an event to WHEREWILD_NOTIFY_URL. Silently drops if URL unset or request fails."""
    if not NOTIFY_URL:
        return
    try:
        httpx.post(NOTIFY_URL, json={"event": event, **payload}, timeout=5)
    except Exception as exc:
        print(f"notify: failed to POST {event!r}: {exc}")


def _push_pipeline_state(pipeline: dict) -> None:
    """Push current pipeline state to the API status endpoint. Silently drops if URL unset."""
    if not STATUS_PUSH_URL:
        return
    try:
        url = STATUS_PUSH_URL.rstrip("/") + "/internal/pipeline-state"
        httpx.post(url, json=pipeline, timeout=5)
    except Exception as exc:
        print(f"status push: failed: {exc}")


# ---------------------------------------------------------------------------
# systemd-inhibit
# ---------------------------------------------------------------------------

def _acquire_shutdown_inhibitor() -> "subprocess.Popen | None":
    try:
        return subprocess.Popen(
            [
                "systemd-inhibit",
                "--what=shutdown",
                "--who=wherewild-rebuild",
                "--why=Taxonomy rebuild in progress",
                "--mode=delay",
                "sleep", "infinity",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return None


def _release_inhibitor(proc: "subprocess.Popen | None") -> None:
    if proc is not None:
        proc.terminate()
        proc.wait()


# ---------------------------------------------------------------------------
# data directory
# ---------------------------------------------------------------------------

def _push_stage() -> None:
    """Sync the full data/ directory to the production server via rclone."""
    dest = os.environ.get("WW_SYNC_DEST")
    if not dest:
        raise RuntimeError("WW_SYNC_DEST env var must be set (e.g. user@host:/path/to/data)")

    min_free_gb = float(os.environ.get("WW_PUSH_MIN_FREE_GB", "50"))
    check = subprocess.run(
        ["rclone", "about", "--json", dest.split(":")[0] + ":"],
        capture_output=True, text=True,
    )
    if check.returncode == 0:
        import json as _json
        info = _json.loads(check.stdout)
        free_gb = info.get("free", 0) / 1024 ** 3
        if free_gb < min_free_gb:
            raise RuntimeError(
                f"Destination has only {free_gb:.1f} GB free (minimum {min_free_gb} GB). "
                "Free up space before pushing."
            )
        print(f"  Destination free space: {free_gb:.1f} GB")

    tmp_dir = DATA_DIR / "tmp"
    if tmp_dir.exists():
        print(f"  Removing local {tmp_dir} (scratch/spill space — never meant to be pushed)")
        shutil.rmtree(tmp_dir)

    transfers = os.environ.get("WW_RCLONE_TRANSFERS", "16")
    flags = [
        "--exclude", "taxonomy/cache/**",
        "--exclude", "gis/temporal/**",
        # Copied separately below: sync deletes what isn't here, and a layer
        # missing here may well exist only on prod (WW_REMOTE_LAYERS).
        "--exclude", "gis/layers/**",
        # Source data and crops of other projects that share data/gis; the API
        # reads none of it.
        "--exclude", "gis/layers_utah/**",
        "--exclude", "gis/utah_*",
        "--exclude", "gis/utah_lidar/**",
        "--exclude", "gis/slco_lidar/**",
        "--exclude", "gis/elevation_slc.tif",
        "--exclude", "gis/macrostrat_*/**",
        # The whole basemap tile tree (basemap.pmtiles, styles/, fonts/,
        # _src/, _test/) is pushed by scripts/gis/build_basemap_tiles.py's
        # own _push_basemap_files, on its own cron — entirely separate from
        # this pipeline (see that module's docstring for why). Excluded
        # here so a taxonomy rebuild's push never touches it — deliberately
        # NOT paired with --delete-excluded below, since that would delete
        # the basemap pipeline's already-pushed files from the remote on
        # every taxonomy push instead of just leaving them alone.
        "--exclude", "gis/tiles/**",
        "--exclude", "tmp/**",
        # download_geomorphons' working tiles (tens of GB, kept locally only
        # so --force can rebuild the COG without days of recompute) — prod
        # only needs the final gis/layers/geomorphons.tif.
        "--exclude", "gis/geomorphons_equi7_tiles/**",
        "--exclude", "gis/geomorphons_1deg_tiles/**",
        "--exclude", "gis/geomorphons_scratch/**",
        # download_dem's raw downloads and fill_twi_gaps' working files.
        "--exclude", "gis/dem_raw/**",
        "--exclude", "gis/twi_fill/**",
        "--exclude", "gis/terrain_light_equi7_tiles/**",
        "--exclude", "gis/terrain_light_1deg_tiles/**",
        "--exclude", "gis/terrain_light_scratch/**",
        # pipeline_state.json/temporal_state.json/basemap_state.json are
        # each already kept current on prod via their own dedicated HTTP
        # push endpoints (_push_pipeline_state here, plus main.py's
        # /internal/temporal-state and /internal/basemap-state) — those
        # run *inside* the prod api container, which runs as root, so any
        # copy they write lands root-owned on the host. Syncing the local
        # copies here too meant this rclone sync (running as the deploy's
        # own unprivileged SFTP user, not root) would then fail outright
        # trying to overwrite a file it doesn't own — real incident, not
        # theoretical. /status's
        # _status_pipeline() already prefers the push-populated file over
        # a synced one anyway, so excluding these from the sync loses
        # nothing.
        "--exclude", "pipeline_state.json",
        "--exclude", "temporal_state.json",
        "--exclude", "basemap_state.json",
    ]
    common = [
        "--transfers", transfers,
        # rclone logs --stats at INFO by default, below its own default
        # NOTICE level, so without this the push printed no progress at all.
        "--stats-log-level", "NOTICE",
        "--stats-one-line", "--stats", "1m",
    ]
    print(f"  rclone sync {DATA_DIR} → {dest}")
    r = subprocess.run(["rclone", "sync", str(DATA_DIR), dest, *flags, *common])
    if r.returncode != 0:
        raise RuntimeError(f"rclone sync failed with exit code {r.returncode}")

    # GIS layers: new and changed files only, nothing is ever deleted on prod
    # (a retired layer has to be removed there by hand).
    layers_dir = DATA_DIR / "gis" / "layers"
    if layers_dir.is_dir():
        layers_dest = f"{dest.rstrip('/')}/gis/layers"
        print(f"  rclone copy {layers_dir} → {layers_dest}")
        r = subprocess.run([
            "rclone", "copy", str(layers_dir), layers_dest,
            # The largest layers live on prod's second disk (served from
            # WHEREWILD_EXTRA_LAYERS_DIRS), not
            # on its NVMe — pushed there separately, so they must stay out of
            # this copy or it would fill the NVMe.
            "--exclude", "elevation.tif",
            "--exclude", "twi.tif",
            "--exclude", "direct_sun.tif",
            *common,
        ])
        if r.returncode != 0:
            raise RuntimeError(f"rclone copy of the GIS layers failed with exit code {r.returncode}")

    if STATUS_PUSH_URL:
        import urllib.request
        reload_url = STATUS_PUSH_URL.rstrip("/") + "/internal/reload"
        try:
            req = urllib.request.Request(reload_url, method="POST", data=b"")
            with urllib.request.urlopen(req, timeout=10) as resp:
                print(f"  API reload: {resp.status} {resp.reason}")
        except Exception as exc:
            print(f"  WARNING: API reload failed — {exc} (restart the API manually)")


def _run_download_gis(gis_dir: Path | None = None) -> None:
    """Discover and run every scripts/gis/download_*.py."""
    if gis_dir is None:  # pragma: no cover
        gis_dir = Path(__file__).parent / "gis"
    for script in sorted(gis_dir.glob("download_*.py")):
        module_name = f"scripts.gis.{script.stem}"
        print(f"  [{script.stem}]")
        mod = importlib.import_module(module_name)
        mod.main()


TAXONOMY_CACHE_DIR = DATA_DIR / "taxonomy" / "cache"

# Directories under DATA_DIR that survive a wipe. data/gis/ is excluded from
# the loop directly; taxonomy/cache is backed up and restored so that ETag-
# cached downloads (inat_dwca.zip, gbif_vernacular.tsv) aren't re-fetched when
# the remote files haven't changed — the ETags live in sync_state.json (also
# preserved) and are useless without the matching local files.
def _preserve_old_tree() -> None:
    """Move data/taxonomy/occurrences.parquet to data/tmp/ so carry_forward can use it."""
    live_occurrences = DATA_DIR / "taxonomy" / "occurrences.parquet"
    if not live_occurrences.exists():
        return
    OLD_OCCURRENCES_STAGE.parent.mkdir(parents=True, exist_ok=True)
    OLD_OCCURRENCES_STAGE.unlink(missing_ok=True)
    shutil.move(str(live_occurrences), str(OLD_OCCURRENCES_STAGE))
    print(f"[rebuild] preserved old occurrences → {OLD_OCCURRENCES_STAGE}")


def wipe_data_dir() -> None:
    """Delete GBIF-derived data in DATA_DIR, preserving sync_state.json, data/gis/, data/tmp/, and data/taxonomy/cache/."""
    if not DATA_DIR.exists():
        return
    sync_state_backup = SYNC_STATE_PATH.read_bytes() if SYNC_STATE_PATH.exists() else None
    taxonomy_cache_backup: dict[str, bytes] = {}
    if TAXONOMY_CACHE_DIR.exists():
        for f in TAXONOMY_CACHE_DIR.iterdir():
            if f.is_file():
                taxonomy_cache_backup[f.name] = f.read_bytes()

    for child in DATA_DIR.iterdir():
        if child.name == "gis":
            continue
        if child.name == "tmp":
            # Preserved for carry_forward (old tree lives here across the wipe)
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()

    if sync_state_backup is not None:
        SYNC_STATE_PATH.write_bytes(sync_state_backup)
    if taxonomy_cache_backup:
        TAXONOMY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for name, data in taxonomy_cache_backup.items():
            (TAXONOMY_CACHE_DIR / name).write_bytes(data)
    print(f"Wiped {DATA_DIR}/ (sync_state.json, data/gis/, and data/taxonomy/cache/ preserved)")


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------


def _sync_gbif_stage() -> None:
    sync_gbif.sync_all()


STAGES: list[tuple[str, str, object]] = [
    ("sync_gbif",       "Syncing GBIF (taxonomy + occurrences)",              lambda: _sync_gbif_stage()),
    ("build_tree",      "Building tree (catalog + ID maps + names + images)", lambda: build_tree.main()),
    ("populate_tree",   "Populating tree (routing occurrences to parquet)",   lambda: populate_tree.main()),
    ("carry_forward",   "Carrying forward enrichment from prior tree",        lambda: carry_forward.main()),
    ("process_gadm",    "Processing GADM (download + location tables)",       lambda: process_gadm.main()),
    ("download_gis",    "Downloading GIS layers",                             lambda: _run_download_gis()),
    ("build_overviews", "Building COG overviews",                             lambda: build_overviews.main()),
    ("prop_metadata",   "Embedding /gis-editor metadata into GIS layers",     lambda: prop_metadata.main()),
    ("enrich_tree",     "Enriching tree (GIS sampling)",                      lambda: enrich_tree.main()),
    ("enrich_temporal", "Enriching tree (temporal ERA5 weather)",              lambda: enrich_temporal.main()),
    ("occurrence_tiles", "Building map-tile index of occurrences",            lambda: build_occurrence_tiles.main()),
    ("process_tree",             "Processing tree (summary stats + KDE)",    lambda: process_tree.run_stats()),
    ("process_tree_rankings",    "Processing tree (relative rankings)",       lambda: process_tree.run_rankings()),
    ("process_tree_consolidate", "Processing tree (global consolidation)",    lambda: process_tree.run_consolidation()),
    ("push",                     "Syncing data/ to production server",        lambda: _push_stage()),
]


class DiskEmergencyError(RuntimeError):
    pass


def _start_rebuild_disk_watchdog(stop: threading.Event, tripped: threading.Event) -> threading.Thread:
    """Kill the running stage if the data disk nearly fills (util.disk).

    Every stage runs in its own child process, so the watchdog kills the child
    and everything under it (aria2c, nested run_isolated children), then
    clears the temporal chunk cache, which is pure download cache. Stage
    outputs and data/tmp (the carry-forward copy of the old tree) are left
    alone, so `--stage <failed stage>` resumes once space is freed. The stage
    loop turns the kill into DiskEmergencyError, which sends the usual
    errored notification.
    """

    def _on_trip(_pct: float, _free: float) -> None:
        tripped.set()
        me = psutil.Process()
        procs = me.children(recursive=True)
        for proc in procs:
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(procs, timeout=30)
        chunks = Path(load_config("global").temporal_cache_dir) / "chunks"
        print(f"[EMERGENCY] killed {len(procs)} stage processes; clearing {chunks}", flush=True)
        shutil.rmtree(chunks, ignore_errors=True)

    return start_disk_watchdog(Path("data"), _on_trip, stop, interval_s=30.0, name="rebuild-disk-watchdog")


def _run_stage(stage_id: str) -> None:
    """Run one pipeline stage. Called in a spawned child, see main()."""
    fn = next(f for sid, _, f in STAGES if sid == stage_id)
    fn()



def main() -> None:
    stage_ids = [s[0] for s in STAGES]
    parser = argparse.ArgumentParser(description="WhereWild rebuild pipeline")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Skip the GBIF freshness check and run a full rebuild immediately.",
    )
    parser.add_argument(
        "--stage",
        metavar="STAGE",
        choices=stage_ids,
        help=f"Start the pipeline at this stage, skipping all prior stages. One of: {', '.join(stage_ids)}",
    )
    parser.add_argument(
        "--re-enrich",
        action="store_true",
        help=(
            "Skip carry-forward and force full re-enrichment of all observations. "
            "The old tree is not preserved before the wipe."
        ),
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help=(
            "After all pipeline stages complete, sync data/ to the production server. "
            "Destination set via WW_SYNC_DEST env var (required, e.g. server:/path/to/data). "
            "Transfer count via WW_RCLONE_TRANSFERS (default: 16)."
        ),
    )
    args = parser.parse_args()

    existing = _read_sync_state().get("pipeline", {})
    resuming = False

    if existing.get("status") == "in_progress":
        crashed_at = _now()
        _update_pipeline({"status": "crashed", "finished_at": crashed_at})
        print("WARNING: previous pipeline run did not finish — marked as crashed")
        notify("crashed", {
            "stage": existing.get("stage"),
            "started_at": existing.get("started_at"),
            "crashed_at": crashed_at,
        })
        resuming = True

    active_stages = STAGES
    active_stage_ids = [s[0] for s in active_stages]
    force_skip_stages: set[str] = {"carry_forward"} if args.re_enrich else set()

    if args.stage:
        # Jump directly to the given stage — no freshness check, no wipe.
        idx = stage_ids.index(args.stage)
        completed_stages = set(stage_ids[:idx])
        # Translate to active stage ids (handles split process_tree stages).
        completed_stages = {sid for sid in active_stage_ids if sid in completed_stages}
        print(f"--stage {args.stage}: skipping {sorted(completed_stages) or 'nothing'}")
    elif not resuming:
        if args.force:
            print("--force: skipping freshness check, running full rebuild")
        else:
            # Only check for new crawl data on a fresh (non-resume) run.
            print("Checking for new GBIF crawl...")
            crawl_ts = sync_gbif.latest_crawl_finished()
            state = sync_gbif.load_sync_state()
            taxonomy_current = state.get("gbif_taxonomy", {}).get("crawl_finished") == crawl_ts
            occurrences_current = state.get("gbif_occurrences", {}).get("crawl_finished") == crawl_ts
            if taxonomy_current and occurrences_current:
                print("Already up to date")
                return
            print(f"New crawl detected: {crawl_ts}")

    if not args.stage:
        completed_stages = set()
        if resuming:
            completed_stages = {
                name
                for name, info in existing.get("stages", {}).items()
                if isinstance(info, dict) and info.get("status") == "completed"
            }
            print(f"Resuming — skipping already-completed stages: {sorted(completed_stages)}\n")

    inhibitor = _acquire_shutdown_inhibitor()
    disk_stop, disk_tripped = threading.Event(), threading.Event()
    _start_rebuild_disk_watchdog(disk_stop, disk_tripped)
    try:
        started_at = (existing.get("started_at") if resuming else None) or _now()
        _update_pipeline({
            "status": "in_progress",
            "pid": os.getpid(),
            "stage": None,
            "started_at": started_at,
            "finished_at": None,
            "stages": existing.get("stages", {}) if resuming else {},
            "error": None,
        })

        if not resuming and not args.stage:
            if args.re_enrich:
                print("\n--- Wiping data directory (--re-enrich: skipping carry-forward) ---")
            else:
                print("\n--- Preserving old tree for carry-forward ---")
                _preserve_old_tree()
                print("\n--- Wiping data directory ---")
            wipe_data_dir()
            if args.force:
                # sync_state.json is preserved through the wipe, but its GBIF
                # crawl timestamps would cause sync_gbif to skip the download.
                # Clear them so it re-fetches.
                state = _read_sync_state()
                state.pop("gbif_taxonomy", None)
                state.pop("gbif_occurrences", None)
                _write_sync_state(state)

        for stage_id, label, fn in active_stages:
            if stage_id in completed_stages:
                print(f"\n--- Skipping {label} (already completed) ---")
                continue
            if stage_id in force_skip_stages:
                print(f"\n--- Skipping {label} (--re-enrich) ---")
                continue
            if stage_id in SKIPPABLE_REBUILD_STAGES:
                print(f"\n--- Skipping {label} (SKIPPABLE_REBUILD_STAGES) ---")
                continue
            if stage_id == "push" and not args.push and args.stage != "push":
                continue
            print(f"\n--- {label} ---", flush=True)
            _set_stage(stage_id, "in_progress")
            # Every stage runs in its own process (util.isolation), so the
            # memory a heavy stage keeps (glibc rarely returns it) is gone
            # before the next one starts. Running them all in this process
            # stacked one stage's leftovers on the next one's peak: Dec 2026,
            # carry_forward's ~30 GB + enrich_tree's sampling child OOM-killed.
            try:
                peak_mb = run_isolated(_run_stage, stage_id)
            except RuntimeError as exc:
                if disk_tripped.is_set():
                    raise DiskEmergencyError(
                        f"{stage_id} aborted: data disk nearly full; killed the stage and "
                        f"cleared the temporal chunk cache. Free space, then rerun with --stage {stage_id}"
                    ) from exc
                raise
            print(f"[memory] {stage_id}: peak RSS {peak_mb / 1024:.1f} GB", flush=True)
            _set_stage(stage_id, "completed", peak_mb)

        finished_at = _now()
        elapsed = int((datetime.fromisoformat(finished_at) - datetime.fromisoformat(started_at)).total_seconds())
        _update_pipeline({"status": "completed", "stage": None, "finished_at": finished_at, "duration_s": elapsed})
        final_state = _read_sync_state()
        notify("completed", {
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_s": elapsed,
            "stages": final_state.get("pipeline", {}).get("stages", {}),
        })
        print("\nRebuild complete.")

    except Exception as e:
        current_stage = _read_sync_state().get("pipeline", {}).get("stage")
        error = {
            "stage": current_stage,
            "message": str(e),
            "traceback": tb.format_exc(),
        }
        _update_pipeline({"status": "errored", "finished_at": _now(), "error": error})
        notify("errored", {"error": error})
        raise
    finally:
        disk_stop.set()
        _release_inhibitor(inhibitor)


if __name__ == "__main__":  # pragma: no cover
    main()
