# SPDX-FileCopyrightText: 2025-2026 The WhereWild Contributors (see CONTRIBUTORS)
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Build the taxonomy catalog, ID maps, and enriched name/image data.

Runs in three sequential phases after sync_gbif has produced species_list.csv:

Phase 1 — Catalog construction  (formerly build_tree.py)
  - Parse species_list.csv, build catalog + name index, write taxon_catalog.pkl

Phase 2 — ID mapping  (formerly build_id_maps.py)
  - Download iNat DWC-A zip (ETag-cached), extract taxa.csv
  - Match scientific names against GBIF catalog, write inat_gbif_mapping.csv
  - Apply inat_id to taxon_catalog.pkl

Phase 3 — Name & image enrichment  (formerly polish_tree.py)
  - iNat DWC-A VernacularNames-*.csv  (matched via inat_id, same zip as Phase 2)
  - COL XR vernacular names            (live GBIF species-search, scoped to
    each of CONFIG.taxonomy_roots' subtrees — see fetch_col_vernacular; each
    result's taxonID is already this catalog's own COL XR key, so no
    crosswalk is needed the way GBIF's legacy numeric-keyed Backbone
    vernacular file would have required)
  - iNat API /v1/taxa                 (preferred_common_name + default_photo)
  - GBIF occurrence DWCA multimedia   (backup images)

File sources are ETag-cached in data/taxonomy/cache/ via data/sync_state.json
(except COL XR vernacular names, fetched live each run — see fetch_col_vernacular).
"""

from __future__ import annotations

import csv
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import zipfile
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from config.config import load_config
from util.atomic import write_json_atomic

CONFIG = load_config("global")

CATALOG_DIR = Path("data/taxonomy/catalog")
CATALOG_PATH = CATALOG_DIR / "taxon_catalog.pkl"
MAPPING_PATH = CATALOG_DIR / "inat_gbif_mapping.csv"
CACHE_DIR = Path("data/taxonomy/cache")
INAT_DWCA_CACHE = CACHE_DIR / "inat_dwca.zip"
OCCURRENCE_PATH = Path("data/occurrences/occurrence.txt")
MULTIMEDIA_PATH = Path("data/occurrences/multimedia.txt")
SYNC_STATE_PATH = Path("data/sync_state.json")
SCAN_DIR = Path("data/tmp/occurrence_scan")

INAT_DWCA_URL = "https://www.inaturalist.org/taxa/inaturalist-taxonomy.dwca.zip"
INAT_TAXA_FILENAME = "taxa.csv"

HYBRID_MARKER = "×"
# A hybrid formula joins two epithets with × (or a plain lowercase x):
# "Cerastium arvense × tomentosum", "Carex demissa x lepidocarpa".
HYBRID_FORMULA_MARKERS = (HYBRID_MARKER, "x")
INFRASPECIFIC_MARKERS = ("var.", "subsp.", "f.", "nothosubsp.", "nothovar.")
TAXONOMY_LEVELS = ("kingdom", "phylum", "class", "order", "family", "genus", "species")
TSV_DELIMITER = "\t"

MAPPING_RANKS = frozenset({"SPECIES", "SUBSPECIES", "VARIETY", "FORM"})
NAME_MATCH_RANKS = MAPPING_RANKS | frozenset({"GENUS", "FAMILY", "ORDER", "CLASS", "PHYLUM", "KINGDOM"})
INFRA_RANKS = frozenset({"SUBSPECIES", "VARIETY", "FORM"})
INFRA_MARKERS = frozenset({"var.", "subsp.", "f.", "nothosubsp.", "nothovar."})

# Immediate-parent rank whose name is checked alongside (rank, name) to reject
# homonyms across unrelated lineages (e.g. genus Townsendia in Asteraceae vs.
# genus Townsendia in Asilidae — same name, same rank, different ancestry).
# Deliberately excludes SUBSPECIES/VARIETY/FORM/KINGDOM: infraspecific ranks
# already carry their genus+epithet in the name itself (a same-trinomial
# cross-kingdom collision is not a realistic risk), and KINGDOM has no parent.
RANK_PARENT_FIELD = {
    "PHYLUM": "kingdom",
    "CLASS": "phylum",
    "ORDER": "class",
    "FAMILY": "order",
    "GENUS": "family",
    "SPECIES": "genus",
}

_UA = "wherewild-build-tree/1.0"

csv.field_size_limit(sys.maxsize)


# ---------------------------------------------------------------------------
# Sync state
# ---------------------------------------------------------------------------

def _load_state() -> dict:
    return json.loads(SYNC_STATE_PATH.read_text()) if SYNC_STATE_PATH.exists() else {}


def _save_state(state: dict) -> None:
    SYNC_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(SYNC_STATE_PATH, state)


# ---------------------------------------------------------------------------
# Phase 1: Catalog construction
# ---------------------------------------------------------------------------

def _normalize_index_key(value: str) -> str:
    """Lowercase + collapse whitespace, used for name search index keys."""
    return " ".join(value.replace("_", " ").lower().split())


def normalize_name(value: str) -> str:
    """Normalize a scientific name for matching (also maps × to x)."""
    if not value:
        return ""
    cleaned = value.replace("_", " ").replace("×", "x").lower()
    return " ".join(cleaned.split())


_MARKER_RANKS = {
    "var.": "VARIETY",
    "nothovar.": "VARIETY",
    "subsp.": "SUBSPECIES",
    "nothosubsp.": "SUBSPECIES",
    "ssp.": "SUBSPECIES",
    "f.": "FORM",
    "forma": "FORM",
}


# Lowercase words that begin an author ("Sympetrum fonscolombii de Selys"), or
# otherwise aren't an epithet.
_NOT_EPITHETS = frozenset(
    "x and auct da das de del della den der des di do dos du el et ex f in la le nec non sensu ten ter und van vom von y zu zum zur".split()
)


def _is_epithet(word: str) -> bool:
    return word[:1].islower() and word.replace("-", "").isalpha() and word not in _NOT_EPITHETS


def strip_subgenus(name: str) -> str:
    """"Sciurus (Sciurus) carolinensis" -> "Sciurus carolinensis".

    COL writes many animal names with the subgenus. It isn't part of the species
    name, iNaturalist doesn't use it, and cut to two words it would give every
    species of the subgenus the same name."""
    parts = name.split()
    if len(parts) > 2 and parts[1].startswith("(") and parts[1].endswith(")") and parts[2][:1].islower():
        return " ".join([parts[0], *parts[2:]])
    return name


def name_rank(name: str, reported_rank: str) -> str:
    """The rank a scientific name actually has, from its infraspecific marker.

    Since Dec 2026 GBIF exports requested with a top-level checklistKey report
    a SYNONYM row's taxonRank as its *accepted* taxon's rank, not its own:
    "Trifolium pratense var. pratense" (synonym of the species) comes out as
    SPECIES, and "Opuntia tortispina" (synonym of a subspecies) as SUBSPECIES.
    clean_name then truncates the variety to a binomial that collides with
    the real species, the name index turns ambiguous, and populate_tree drops
    every occurrence of that species. Leaf ranks are always recoverable from
    the botanical name itself, so trust the name over the reported rank.

    Zoological names have no marker: "Apis mellifera ligustica" (synonym of the
    species, so reported as SPECIES) is a subspecies because of its third word.
    """
    if reported_rank != CONFIG.species_rank and reported_rank not in CONFIG.subspecies_equivalents:
        return reported_rank
    parts = strip_subgenus(name or "").split()
    epithet_end = _species_end(parts)
    # Case-sensitive on purpose: rank markers are always lowercase, while an
    # author initial right after the binomial ("Puccinia liberta F. Kern") isn't.
    marker = parts[epithet_end] if len(parts) > epithet_end + 1 else ""
    if marker in _MARKER_RANKS:
        return _MARKER_RANKS[marker]
    # No marker: an infra rank needs a bare lowercase epithet after the binomial
    # ("Genus species epithet"); a binomial followed by an author ("Opuntia
    # tortispina Engelm.", "Oxalis debilis d'Urv.") is a species.
    has_epithet = len(parts) > epithet_end and _is_epithet(parts[epithet_end])
    if reported_rank in CONFIG.subspecies_equivalents and len(parts) >= 2 and not has_epithet:
        return CONFIG.species_rank
    if reported_rank == CONFIG.species_rank and has_epithet:
        return "SUBSPECIES"
    return reported_rank


def _with_name_rank(row: dict) -> dict:
    """Species-list row with taxonRank replaced by name_rank (see there), and
    no subgenus in the names."""
    rank = row.get("taxonRank") or ""
    fixed = name_rank(row.get("scientificName") or "", rank)
    if rank in CONFIG.leaf_rank_set and "(" in (row.get("scientificName") or ""):
        row = {**row, "scientificName": strip_subgenus(row["scientificName"])}
    if fixed != rank:
        row = {**row, "taxonRank": fixed, "reportedTaxonRank": rank}
    return row


def _species_end(parts: list[str]) -> int:
    """Number of leading tokens that make up the species name.

    Hybrids carry extra tokens, and must keep them or they collide with a real
    species: "× Agropogon lutosus" (hybrid genus), "Mentha × piperita"
    (nothospecies), "Cerastium arvense × tomentosum" (hybrid formula).
    """
    start = 1 if parts and parts[0] == HYBRID_MARKER else 0
    end = start + 2
    if len(parts) > start + 2 and parts[start + 1] == HYBRID_MARKER:
        end += 1
    if (len(parts) > end + 1 and parts[end] in HYBRID_FORMULA_MARKERS
            and parts[end + 1][:1].islower() and parts[end + 1].replace("-", "").isalpha()):
        end += 2
    return end


def clean_name(name: str, rank: str) -> str:
    if not name:
        return ""
    if rank in CONFIG.leaf_rank_set:
        name = strip_subgenus(name)
    parts = name.split()

    if rank == CONFIG.species_rank:
        return "_".join(parts[:_species_end(parts)])

    if rank in CONFIG.subspecies_equivalents:
        end = _species_end(parts)
        if len(parts) > end and parts[end].lower() in INFRASPECIFIC_MARKERS:
            return "_".join(parts[:end + 2])
        return "_".join(parts[:end + 1])

    return name.replace(" ", "_")


def _collect_genus_synonymy(csv_path: Path) -> dict[str, set[str]]:
    """Single CSV pass: collect genus-level synonym names only.

    Returns genus_key → {old_genus_names} so that genus catalog nodes can be
    annotated (e.g. Pelecyphora gets genus_synonym_names=["Escobaria"]).
    All species/infra-specific synonym handling is now done directly in
    build_catalog by promoting every GBIF taxon key to its own entry.
    """
    genus_synonym_map: dict[str, set[str]] = defaultdict(set)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=TSV_DELIMITER):
            row = _with_name_rank(row)
            if not _csv_row_filters(row):
                continue
            if row["taxonRank"] != CONFIG.species_rank:
                continue
            sci_parts = row["scientificName"].split()
            accepted_genus = row["genus"]
            if sci_parts and sci_parts[0] != accepted_genus and row.get("genusKey"):
                genus_synonym_map[row["genusKey"]].add(sci_parts[0])
    return dict(genus_synonym_map)


def _missing_lineages(csv_path: Path) -> dict[str, dict]:
    """Species name -> its lineage columns, for the subspecies, varieties and
    forms whose own row has no species ("Anas platyrhynchos f. domesticus")."""
    lineage = [c for level in TAXONOMY_LEVELS for c in (level, level + "Key")]
    wanted: set[str] = set()
    found: dict[str, dict] = {}
    for collect in (False, True):
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter=TSV_DELIMITER):
                if not collect:
                    if not row.get("speciesKey") and name_rank(row["scientificName"], row["taxonRank"]) in INFRA_RANKS:
                        wanted.add(clean_name(row["scientificName"], CONFIG.species_rank))
                elif row.get("speciesKey") and row.get("genusKey"):
                    name = clean_name(row["species"], CONFIG.species_rank)
                    if name in wanted:
                        found.setdefault(name, {c: row.get(c, "") for c in lineage})
    return found


def _csv_row_filters(row: dict) -> bool:
    """Shared row-filter predicate used by both CSV passes in build_catalog."""
    if row["taxonRank"] not in CONFIG.leaf_rank_set:
        return False
    if row["taxonRank"] == CONFIG.species_rank and len(row["scientificName"].split()) < 2:
        return False
    if not row.get("genus") or not row.get("genusKey"):
        return False
    # Infra rows can have no species: SYNONYM ones whose accepted target is itself
    # infraspecific ("Escobaria sneedii var. sneedii" -> "Pelecyphora sneedii
    # subsp. sneedii") and some ACCEPTED ones. build_catalog looks the species up
    # by name (_missing_lineages) and otherwise places them directly under the
    # genus. Dropping them silently lost real occurrence data.
    return True


def build_catalog(csv_path: Path) -> tuple[dict, dict]:
    """Parse species list CSV and return (catalog, combined_name_index).

    SYNONYM species handling:
    - Same epithet, i.e. an across-genus rename (e.g. Escobaria vivipara → Pelecyphora vivipara)
      or the same name by another author:
      collapsed into the accepted entry; synonym taxon key goes into gbif_synonym_keys
      for occurrence routing, old name into gbif_synonym_names for search.
    - All other SYNONYM species (within-genus like Opuntia tortispina, or cross-taxon
      across-genus like Escobaria chlorantha): own catalog entry placed at GENUS level
      (sibling of the accepted species, not nested under it).
    Across-genus SYNONYM infra entries keep their own taxon key but are renamed to use
    the accepted genus so pages display the correct accepted name.
    """
    genus_synonym_map = _collect_genus_synonymy(csv_path)
    lineages = _missing_lineages(csv_path)

    catalog: dict = {}
    scientific_index: dict = {}
    common_index: defaultdict = defaultdict(set)

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=TSV_DELIMITER)
        for row in reader:
            row = _with_name_rank(row)
            if row["taxonRank"] in INFRA_RANKS and not row.get("speciesKey"):
                row = {**row, **lineages.get(clean_name(row["scientificName"], CONFIG.species_rank), {})}
            if not _csv_row_filters(row):
                continue

            sci_parts = row["scientificName"].split()
            accepted_genus = row["genus"]
            is_across_genus_synonym = (
                sci_parts and sci_parts[0] != accepted_genus
            )

            path_parts = []
            rel_path = ""
            for level in TAXONOMY_LEVELS:
                name = row.get(level)
                key = row.get(level + "Key")
                if name and key:
                    cleaned = clean_name(name, level.upper())
                    path_parts.append(f"{cleaned}_{key}")
                    rel_path = "/".join(path_parts)
                    if key not in catalog:
                        catalog[str(key)] = {
                            "taxon_key": str(key),
                            "path": rel_path,
                            "scientific_name": cleaned,
                            "common_name": "",
                            "rank": level.upper(),
                        }

            taxon_key = row["taxonKey"]
            species_key = row.get("speciesKey", "")
            accepted_species_parts = row.get("species", "").split()
            old_synonym_name: str = ""  # populated when a name is renamed for display
            same_epithet = (
                len(sci_parts) >= 2
                and len(accepted_species_parts) >= 2
                and sci_parts[1] == accepted_species_parts[1]
            )

            if row["taxonRank"] == CONFIG.species_rank:
                if taxon_key == species_key:
                    # ACCEPTED species: path already ends at this node from the loop.
                    cleaned_name = clean_name(row["scientificName"], row["taxonRank"])
                elif same_epithet:
                    # Pure genus-rename synonym (e.g. Escobaria vivipara → Pelecyphora vivipara),
                    # or the accepted name itself by another author (Fuligo septica):
                    # collapse into the accepted entry so there is one page, not two.
                    old_sci_name = clean_name(row["scientificName"], row["taxonRank"])
                    accepted_entry = catalog.get(str(species_key))
                    if accepted_entry is not None:
                        existing_keys: list = list(accepted_entry.get("gbif_synonym_keys") or [])
                        if taxon_key not in existing_keys:
                            existing_keys.append(taxon_key)
                        accepted_entry["gbif_synonym_keys"] = existing_keys
                        existing_names: list = list(accepted_entry.get("gbif_synonym_names") or [])
                        old_name_str = old_sci_name.replace("_", " ")
                        if old_name_str not in existing_names:
                            existing_names.append(old_name_str)
                        accepted_entry["gbif_synonym_names"] = existing_names
                    continue
                else:
                    # All other SYNONYM species: own page at GENUS level (sibling of
                    # accepted species, not nested under it). This covers within-genus
                    # synonyms (Opuntia tortispina) and cross-taxon across-genus synonyms
                    # (Escobaria chlorantha → Pelecyphora dasyacantha subsp. dasyacantha).
                    # Across-genus: rename to accepted genus; keep old name as searchable synonym.
                    if is_across_genus_synonym:
                        accepted_name = row["scientificName"].replace(sci_parts[0], accepted_genus, 1)
                        old_synonym_name = clean_name(row["scientificName"], row["taxonRank"]).replace("_", " ")
                    else:
                        accepted_name = row["scientificName"]
                    cleaned_name = clean_name(accepted_name, row["taxonRank"])
                    # path_parts currently ends at the accepted species node; back up to genus.
                    if species_key:
                        path_parts = path_parts[:-1]
                    path_parts.append(f"{cleaned_name}_{taxon_key}")
                    rel_path = "/".join(path_parts)

            elif row["taxonRank"] in CONFIG.subspecies_equivalents:
                if is_across_genus_synonym:
                    # Across-genus SYNONYM infra: keep own taxon key (obs land here)
                    # but rename to accepted genus so the page displays correctly.
                    accepted_name = row["scientificName"].replace(sci_parts[0], accepted_genus, 1)
                    cleaned_name = clean_name(accepted_name, row["taxonRank"])
                    old_synonym_name = clean_name(row["scientificName"], row["taxonRank"]).replace("_", " ")
                else:
                    cleaned_name = clean_name(row["scientificName"], row["taxonRank"])
                path_parts.append(f"{cleaned_name}_{taxon_key}")
                rel_path = "/".join(path_parts)

            common_name = row.get("commonName", "")
            entry_key = str(taxon_key)
            entry: dict = {
                "taxon_key": entry_key,
                "path": rel_path,
                "scientific_name": cleaned_name,
                "common_name": common_name,
                "rank": row["taxonRank"],
            }
            if old_synonym_name:
                entry["gbif_synonym_names"] = [old_synonym_name]
            catalog[entry_key] = entry

            scientific_name_key = _normalize_index_key(cleaned_name)
            if scientific_name_key:
                scientific_index[scientific_name_key] = taxon_key

            common_name_key = _normalize_index_key(common_name)
            if common_name_key:
                common_index[common_name_key].add(taxon_key)

    # Annotate genus nodes with old genus names (e.g. Pelecyphora ← Escobaria).
    for genus_key, old_names in genus_synonym_map.items():
        genus_entry = catalog.get(str(genus_key))
        if genus_entry:
            existing: set[str] = set(genus_entry.get("genus_synonym_names") or [])
            genus_entry["genus_synonym_names"] = sorted(existing | old_names)

    common_index_sorted = {k: sorted(v) for k, v in common_index.items()}
    combined_index: dict = {k: {v} for k, v in scientific_index.items()}
    for name, keys in common_index_sorted.items():
        combined_index.setdefault(name, set()).update(keys)
    combined_index = {k: sorted(v) for k, v in combined_index.items()}

    return catalog, combined_index


# ---------------------------------------------------------------------------
# iNat DWC-A download (shared by Phases 2 and 3)
# ---------------------------------------------------------------------------

# Distinct leaf taxa sharing one scientific name make that name ambiguous in
# the name index. Occurrences are filed by taxon key first (see TaxonRouter), so
# this no longer loses them, but many such names still mean that names are cut
# or ranked wrongly, and their pages can't be told apart. Healthy exports sit around 0.02-0.03% (Nov 2026: 63, Dec 2026 fixed: 43);
# the Dec 2026 synonym-rank change pushed it to 1.29% (2,561 names, ~10M
# occurrences lost) before name_rank existed.
MAX_LEAF_NAME_COLLISION_FRACTION = 0.0025


def check_leaf_name_collisions(catalog: dict) -> None:
    """Abort before the catalog is written if too many leaf taxa share a name."""
    leaf_ranks = CONFIG.leaf_rank_set
    by_name: defaultdict[str, list[str]] = defaultdict(list)
    for key, taxon in catalog.items():
        if taxon.get("rank") in leaf_ranks:
            by_name[normalize_name(taxon.get("scientific_name") or "")].append(key)
    leaves = sum(len(v) for v in by_name.values())
    dupes = {name: keys for name, keys in by_name.items() if name and len(keys) > 1}
    fraction = len(dupes) / leaves if leaves else 0.0
    print(f"[catalog] {len(dupes):,} leaf names shared by >1 taxon ({fraction:.3%} of {leaves:,} leaves)")
    if fraction > MAX_LEAF_NAME_COLLISION_FRACTION:
        sample = ", ".join(f"{n} {k}" for n, k in list(dupes.items())[:10])
        raise RuntimeError(
            f"{len(dupes):,} leaf scientific names map to more than one taxon "
            f"({fraction:.2%} > {MAX_LEAF_NAME_COLLISION_FRACTION:.2%}). Likely a GBIF export format change (check taxonRank vs "
            f"scientificName in species_list.csv). Examples: {sample}"
        )


def _dwca_zip_is_valid(path: Path) -> bool:
    """True if `path` is a readable zip with an uncorrupted INAT_TAXA_FILENAME.

    unzip -l style listing only reads the central directory, which can be
    self-consistent even when a file's *local* header offset is wrong (e.g.
    from a byte dropped mid-transfer) — only actually opening the member
    catches that.
    """
    try:
        with zipfile.ZipFile(path) as zf, zf.open(INAT_TAXA_FILENAME) as f:
            f.read(1)
        return True
    except (zipfile.BadZipFile, KeyError, OSError):
        return False


def fetch_inat_dwca() -> bytes:
    state = _load_state()
    cached_etag = state.get("inat_taxonomy", {}).get("etag", "")

    print(f"Checking {INAT_DWCA_URL} ...")
    req = Request(INAT_DWCA_URL, method="HEAD", headers={"User-Agent": _UA})
    with urlopen(req, timeout=30) as r:
        remote_etag = r.headers.get("ETag", "")

    if remote_etag and remote_etag == cached_etag and INAT_DWCA_CACHE.exists():
        if _dwca_zip_is_valid(INAT_DWCA_CACHE):
            print("  iNat DWC-A: cache up to date")
            return INAT_DWCA_CACHE.read_bytes()
        print("  iNat DWC-A: cached file failed validation — re-downloading")

    print(f"Downloading {INAT_DWCA_URL} ...")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        # Delete first: --continue=true would otherwise resume onto (and
        # perpetuate corruption in) a torn leftover file from a prior attempt.
        INAT_DWCA_CACHE.unlink(missing_ok=True)
        subprocess.run(
            [
                "aria2c",
                "--split=8",
                "--max-connection-per-server=8",
                "--continue=true",
                "--max-tries=12",
                "--retry-wait=15",
                "--connect-timeout=60",
                f"--dir={INAT_DWCA_CACHE.parent}",
                f"--out={INAT_DWCA_CACHE.name}",
                INAT_DWCA_URL,
            ],
            check=True,
        )
        if _dwca_zip_is_valid(INAT_DWCA_CACHE):
            break
        print(f"  Downloaded file failed validation (attempt {attempt}/{max_attempts})")
    else:
        raise RuntimeError(
            f"iNat DWC-A download repeatedly corrupt after {max_attempts} attempts: {INAT_DWCA_URL}"
        )

    data = INAT_DWCA_CACHE.read_bytes()
    print(f"  Downloaded {len(data) / 1_048_576:.1f} MB")

    if remote_etag:
        state.setdefault("inat_taxonomy", {})["etag"] = remote_etag
        _save_state(state)

    return data


# ---------------------------------------------------------------------------
# Phase 2: ID mapping (DWC-A taxa.csv → inat_id on each catalog entry)
# ---------------------------------------------------------------------------

def strip_infra_markers(value: str) -> str:
    tokens = [t for t in value.split() if t not in INFRA_MARKERS]
    return " ".join(tokens)


def _immediate_parent_name(path: str) -> str:
    """Name of the path segment directly above the last one, normalized.

    Path segments are "Cleaned_Name_taxonKey" (taxonKey is numeric), so the
    parent's name is everything before the final "_<digits>".
    """
    parts = path.split("/")
    if len(parts) < 2:
        return ""
    parent_name, _, _key = parts[-2].rpartition("_")
    return normalize_name(parent_name.replace("_", " "))


def build_gbif_indexes(
    catalog: dict,
) -> tuple[dict[tuple[str, str, str], list[str]], dict[tuple[str, str], list[str]]]:
    exact: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    stripped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for taxon_key, taxon in catalog.items():
        rank = (taxon.get("rank") or "").strip().upper()
        name = normalize_name(taxon.get("scientific_name") or "")
        if not name or not rank:
            continue
        parent_name = _immediate_parent_name(taxon.get("path") or "") if rank in RANK_PARENT_FIELD else ""
        exact[(rank, name, parent_name)].append(taxon_key)
        s = strip_infra_markers(name)
        if s:
            stripped[(rank, s)].append(taxon_key)
    return exact, stripped


def extract_taxa_csv(dwca_bytes: bytes) -> io.TextIOWrapper:
    zf = zipfile.ZipFile(io.BytesIO(dwca_bytes))
    return io.TextIOWrapper(zf.open(INAT_TAXA_FILENAME), encoding="utf-8", newline="")


def build_mapping(catalog: dict, dwca_bytes: bytes) -> None:
    exact_index, stripped_index = build_gbif_indexes(catalog)
    print(f"  GBIF catalog taxa: {len(catalog):,}")

    CATALOG_DIR.mkdir(parents=True, exist_ok=True)

    gbif_totals: Counter[str] = Counter()
    for taxon in catalog.values():
        rank = (taxon.get("rank") or "").strip().upper()
        if rank in MAPPING_RANKS:
            gbif_totals[rank] += 1

    matched: Counter[str] = Counter()
    conflicts: Counter[str] = Counter()
    used_gbif: dict[str, str] = {}

    fieldnames = [
        "gbif_taxon_key", "inat_id", "inat_taxon_url", "rank", "scientific_name", "match_type",
    ]

    with open(MAPPING_PATH, "w", encoding="utf-8", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()

        reader = csv.DictReader(extract_taxa_csv(dwca_bytes))
        for row in reader:
            rank = (row.get("taxonRank") or "").strip().upper()
            if rank not in NAME_MATCH_RANKS:
                continue

            name = normalize_name(row.get("scientificName") or "")
            if not name:
                continue

            parent_field = RANK_PARENT_FIELD.get(rank)
            parent_name = normalize_name(row.get(parent_field) or "") if parent_field else ""

            gbif_keys = exact_index.get((rank, name, parent_name), [])
            match_type = "exact"

            if not gbif_keys and rank in INFRA_RANKS:
                s = strip_infra_markers(name)
                if s:
                    gbif_keys = stripped_index.get((rank, s), [])
                    match_type = "stripped"

            if len(gbif_keys) == 1:
                gbif_key = gbif_keys[0]
                inat_id = str(row.get("id") or "").strip()
                inat_taxon_url = str(row.get("taxonID") or "").strip()
                if not inat_id:
                    continue
                existing = used_gbif.get(gbif_key)
                if existing and existing != inat_id:
                    conflicts[rank] += 1
                    continue
                used_gbif[gbif_key] = inat_id
                matched[rank] += 1
                writer.writerow({
                    "gbif_taxon_key": gbif_key,
                    "inat_id": inat_id,
                    "inat_taxon_url": inat_taxon_url,
                    "rank": rank,
                    "scientific_name": name,
                    "match_type": match_type,
                })

    print(f"\nSaved mapping to {MAPPING_PATH}")
    print("\nMatch summary (GBIF catalog coverage):")
    for rank in sorted(gbif_totals):
        total = gbif_totals[rank]
        rate = matched[rank] / total * 100 if total else 0
        missing = total - matched[rank] - conflicts[rank]
        print(
            f"  {rank:<12} catalog={total:>9,}  matched={matched[rank]:>9,} "
            f"conflicts={conflicts[rank]:>9,}  missing={missing:>9,}  rate={rate:5.1f}%"
        )


def apply_mapping(catalog: dict) -> int:
    updated = 0
    with open(MAPPING_PATH, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            gbif_key = str(row.get("gbif_taxon_key") or "").strip()
            inat_id = str(row.get("inat_id") or "").strip()
            if not gbif_key or not inat_id:
                continue
            taxon = catalog.get(gbif_key)
            if not taxon:
                continue
            taxon["inat_id"] = inat_id
            inat_taxon_url = str(row.get("inat_taxon_url") or "").strip()
            if inat_taxon_url:
                taxon["inat_taxon_url"] = inat_taxon_url
            updated += 1
    return updated


def infer_species_inat_ids(catalog: dict, dwca_bytes: bytes) -> int:
    """Infer missing inat_id for species whose children all agree on an iNat parent.

    Handles genus-synonym mismatches (e.g. GBIF Pelecyphora vivipara vs iNat
    Escobaria vivipara) where exact name matching in build_mapping fails but the
    child varieties/subspecies were already matched and share a common iNat parent.
    """
    # Build iNat child -> parent ID map from DWC-A parentNameUsageID
    inat_parent: dict[str, str] = {}
    zf = zipfile.ZipFile(io.BytesIO(dwca_bytes))
    with io.TextIOWrapper(zf.open(INAT_TAXA_FILENAME), encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            child_id = (row.get("id") or "").strip()
            parent_url = (row.get("parentNameUsageID") or "").strip()
            if child_id and parent_url:
                inat_parent[child_id] = parent_url.rsplit("/", 1)[-1]

    # Build GBIF parent path -> list of child catalog keys
    path_to_key = {taxon["path"]: key for key, taxon in catalog.items()}
    parent_to_children: dict[str, list[str]] = defaultdict(list)
    for key, taxon in catalog.items():
        path = taxon["path"]
        if "/" in path:
            parent_path = path.rsplit("/", 1)[0]
            parent_key = path_to_key.get(parent_path)
            if parent_key:
                parent_to_children[parent_key].append(key)

    updated = 0
    for parent_key, child_keys in parent_to_children.items():
        parent_entry = catalog.get(parent_key)
        if not parent_entry or _clean(parent_entry.get("inat_id")):
            continue  # Already has inat_id or doesn't exist

        inferred: set[str] = set()
        for child_key in child_keys:
            child = catalog.get(child_key)
            if not child:
                continue
            child_inat_id = _clean(child.get("inat_id"))
            if not child_inat_id:
                continue
            parent_inat_id = inat_parent.get(child_inat_id)
            if parent_inat_id:
                inferred.add(parent_inat_id)

        if len(inferred) == 1:
            parent_entry["inat_id"] = inferred.pop()
            parent_entry["inat_taxon_url"] = f"https://www.inaturalist.org/taxa/{parent_entry['inat_id']}"
            updated += 1

    return updated


# ---------------------------------------------------------------------------
# Phase 2b: Genus synonym iNat ID resolution
# ---------------------------------------------------------------------------

def resolve_genus_synonym_ids(catalog: dict, dwca_bytes: bytes) -> int:
    """For genus nodes with genus_synonym_names, find iNat IDs for synonym genera.

    Stored as inat_synonym_ids (not inat_id) so the primary iNat page is always
    preferred for names/images, with synonym IDs used only to pull additional
    vernacular names and as fallback preferred data.
    """
    inat_genus_ids: dict[str, str] = {}
    zf = zipfile.ZipFile(io.BytesIO(dwca_bytes))
    with io.TextIOWrapper(zf.open(INAT_TAXA_FILENAME), encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("taxonRank") or "").strip().upper() != "GENUS":
                continue
            name = normalize_name(row.get("scientificName") or "")
            inat_id = (row.get("id") or "").strip()
            if name and inat_id:
                inat_genus_ids[name] = inat_id

    updated = 0
    for taxon_key, taxon in catalog.items():
        syn_names = taxon.get("genus_synonym_names") or []
        if not syn_names:
            continue
        primary_inat_id = _clean(taxon.get("inat_id"))
        existing_syn_ids: set[str] = set(taxon.get("inat_synonym_ids") or [])
        for syn_name in syn_names:
            syn_inat_id = inat_genus_ids.get(normalize_name(syn_name))
            if syn_inat_id and syn_inat_id != primary_inat_id and syn_inat_id not in existing_syn_ids:
                existing_syn_ids.add(syn_inat_id)
                updated += 1
        if existing_syn_ids:
            taxon["inat_synonym_ids"] = sorted(existing_syn_ids)
    return updated


# ---------------------------------------------------------------------------
# Phase 2c: Observation-based iNat ID mapping
# ---------------------------------------------------------------------------

def _extract_observation_id(values: list) -> str | None:
    """Return first valid iNat observation ID from a list of catalogNumber values."""
    import re as _re
    for value in values:
        if value is None:
            continue
        if isinstance(value, int) and value >= 0:
            return str(value)
        if isinstance(value, float) and value.is_integer() and value >= 0:
            return str(int(value))
        text = str(value).strip()
        if not text:
            continue
        if text.isdigit():
            return text
        if text.endswith(".0") and text[:-2].isdigit():
            return text[:-2]
        matches = _re.findall(r"\d+", text)
        if len(matches) == 1:
            return matches[0]
    return None


def _resolve_obs_inat_ids(catalog: dict, obs_by_taxon: dict[str, str]) -> int:
    """Given taxon_key → obs_id, batch-query iNat observations API and apply inat_ids."""
    if not obs_by_taxon:
        return 0
    obs_to_taxon = {obs_id: taxon_key for taxon_key, obs_id in obs_by_taxon.items()}
    obs_ids = list(obs_to_taxon.keys())
    updated = 0
    errors = 0
    for i in range(0, len(obs_ids), INAT_BATCH_SIZE):
        batch = obs_ids[i: i + INAT_BATCH_SIZE]
        try:
            params = {"id": ",".join(batch), "per_page": str(len(batch))}
            url = f"{INAT_OBS_ENDPOINT}?{urlencode(params)}"
            req = Request(url, headers={"User-Agent": _UA})
            with urlopen(req, timeout=30) as r:
                payload = json.loads(r.read().decode("utf-8"))
            results = payload.get("results") or []
        except Exception as exc:
            print(f"  Batch error: {exc}", flush=True)
            errors += 1
            time.sleep(1.0 / INAT_RATE_LIMIT)
            continue
        for obs in results:
            obs_id = str(obs.get("id") or "").strip()
            inat_taxon = obs.get("taxon") or {}
            inat_id = str(inat_taxon.get("id") or "").strip()
            if not obs_id or not inat_id:
                continue
            gbif_key = obs_to_taxon.get(obs_id)
            entry = catalog.get(gbif_key) if gbif_key else None
            if not entry:
                continue
            entry["inat_id"] = inat_id
            entry["inat_taxon_url"] = f"https://www.inaturalist.org/taxa/{inat_id}"
            updated += 1
        time.sleep(1.0 / INAT_RATE_LIMIT)
    print(f"  Observation mapping: {updated:,} resolved, {errors:,} errors", flush=True)
    return updated


# ---------------------------------------------------------------------------
# COL XR vernacular names, fetched live and pre-matched to our own taxon_key
# ---------------------------------------------------------------------------

# Fetching this live (rather than from a static COL XR dump) is a slow,
# somewhat-adjacent-to-the-core-pipeline step (~700 requests, ~15 min, plus
# GBIF's offset cap and transient network drops to work around) — set this
# to skip it entirely until a COL XR dump keyed to match our current catalog
# is available to source vernacular names from instead.
SKIP_COL_VERNACULAR_FETCH = os.environ.get("SKIP_COL_VERNACULAR_FETCH", "").lower() in ("1", "true", "yes")

# Same checklist as scripts/sync_gbif.py's COL_XR_CHECKLIST_KEY — this
# catalog's taxon_key values are COL XR's own alphanumeric taxonIDs.
COL_XR_CHECKLIST_KEY = "7ddf754f-d193-4cc9-b351-99906754a03b"
GBIF_SPECIES_SEARCH_URL = "https://api.gbif.org/v1/species/search"
COL_VERNACULAR_PAGE_SIZE = 1000
COL_API_RATE_LIMIT = 1.0  # requests per second
# GBIF's /v1/species/search hard-rejects offset > 100,000 ("Max offset of
# 100000 exceeded", HTTP 400) — confirmed directly against the live API.
# Any highertaxonKey subtree with more accepted usages than this needs to be
# split into per-child requests (see _fetch_col_vernacular_subtree) instead
# of paginated as one flat scan.
COL_SAFE_SUBTREE_LIMIT = 90_000
# A full-Plantae vernacular fetch is ~700 requests over ~15 min — long enough
# that a single transient connection drop (seen in practice: SSLEOFError mid-
# handshake) shouldn't kill the whole run. HTTPError (a real response, e.g.
# our own 400s) is not retried; only network-level failures are.
COL_API_MAX_RETRIES = 5
COL_API_RETRY_BACKOFF_S = 3.0


def _gbif_species_search(params: dict) -> dict:
    url = f"{GBIF_SPECIES_SEARCH_URL}?{urlencode(params)}"
    req = Request(url, headers={"User-Agent": _UA})
    for attempt in range(COL_API_MAX_RETRIES):
        try:
            with urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except HTTPError:
            # A real response (e.g. our own 400 from exceeding the offset
            # cap) — not transient, retrying won't help.
            raise
        except URLError:
            if attempt == COL_API_MAX_RETRIES - 1:
                raise
            wait = COL_API_RETRY_BACKOFF_S * (2 ** attempt)
            print(f"  GBIF request failed (attempt {attempt + 1}/{COL_API_MAX_RETRIES}), retrying in {wait:.0f}s...", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")  # loop always returns or raises


def _resolve_col_highertaxon_key(name: str, taxon_id: str) -> int | None:
    """Resolve a COL XR taxonID (our own taxon_key format, e.g. "P") to
    GBIF's internal numeric usage key for that same record in the COL XR
    checklist — needed as highertaxonKey below, since GBIF's species-search
    API scopes subtrees by its own internal key, not the source checklist's
    taxonID.
    """
    payload = _gbif_species_search({
        "q": name,
        "datasetKey": COL_XR_CHECKLIST_KEY,
        "limit": 50,
    })
    for result in payload.get("results", []):
        if result.get("taxonID") == taxon_id:
            return result.get("key")
    return None


def _build_catalog_children_index(catalog: dict) -> dict[str, list[str]]:
    """taxon_key -> direct child taxon_keys, derived from each entry's
    "path" (an ancestor chain of Name_Key segments set by build_catalog)
    since catalog entries don't carry an explicit parent pointer."""
    children: dict[str, list[str]] = defaultdict(list)
    for key, entry in catalog.items():
        segments = entry.get("path", "").split("/")
        if len(segments) < 2:
            continue
        parent_key = segments[-2].rsplit("_", 1)[-1]
        children[parent_key].append(key)
    return children


def _fetch_col_vernacular_subtree(
    name: str,
    taxon_id: str,
    catalog: dict,
    children_index: dict[str, list[str]],
    result: dict[str, list[str]],
) -> None:
    """Page through one highertaxonKey subtree into result, splitting into
    per-child subtrees (via our own catalog tree) whenever a subtree's
    accepted-usage count exceeds COL_SAFE_SUBTREE_LIMIT — GBIF's
    /v1/species/search rejects offset > 100,000 outright, so a single flat
    scan only works up to that ceiling. Most subtrees never come close and
    resolve in one pass; only oversized branches (e.g. Tracheophyta) recurse.
    """
    highertaxon_key = _resolve_col_highertaxon_key(name, taxon_id)
    if highertaxon_key is None:
        print(f"  Could not resolve a GBIF/COL XR usage key for {name!r}, skipping.")
        return

    offset = 0
    total = None
    while total is None or offset < total:
        payload = _gbif_species_search({
            "highertaxonKey": highertaxon_key,
            "datasetKey": COL_XR_CHECKLIST_KEY,
            "status": "ACCEPTED",
            "limit": COL_VERNACULAR_PAGE_SIZE,
            "offset": offset,
        })
        total = payload.get("count", 0)

        if offset == 0 and total > COL_SAFE_SUBTREE_LIMIT:
            children = children_index.get(taxon_id, [])
            if not children:
                print(
                    f"  {name!r} has {total:,} accepted usages and no catalog "
                    "children to split by — scanning anyway, may hit GBIF's offset cap."
                )
            else:
                print(f"  {name!r} has {total:,} accepted usages — splitting into {len(children):,} children")
                for child_key in children:
                    child = catalog[child_key]
                    child_name = str(child.get("scientific_name") or "").replace("_", " ")
                    time.sleep(1.0 / COL_API_RATE_LIMIT)
                    _fetch_col_vernacular_subtree(child_name, child_key, catalog, children_index, result)
                return

        for entry in payload.get("results", []):
            taxon_id_result = entry.get("taxonID")
            if not taxon_id_result:
                continue
            names = [
                v["vernacularName"]
                for v in (entry.get("vernacularNames") or [])
                if (v.get("language") or "").strip().lower() in ("en", "eng")
            ]
            if names:
                result[taxon_id_result] = names
        offset += COL_VERNACULAR_PAGE_SIZE
        print(f"  [{name}] [{min(offset, total):,}/{total:,}] scanned, {len(result):,} taxa with vernacular names total...", flush=True)
        if payload.get("endOfRecords"):
            break
        time.sleep(1.0 / COL_API_RATE_LIMIT)


def fetch_col_vernacular(catalog: dict) -> dict[str, list[str]]:
    """Return taxon_key -> all English vernacular names, fetched live from
    GBIF's COL XR-backed species search, scoped to each of
    CONFIG.taxonomy_roots' subtrees (merged — roots are disjoint kingdom
    trees by construction, so there's no collision risk), accepted usages
    only.

    Not GBIF's legacy Backbone VernacularName.tsv (the old approach): its own
    taxonID is a legacy numeric GBIF Backbone key, not one of this catalog's
    COL XR keys, so it can never join directly — and bridging the two via a
    numeric-ID-to-name crosswalk (from the backbone's ~2.3GB Taxon.tsv) isn't
    guaranteed to be a clean 1:1 mapping either. Querying COL XR directly by
    our own root's subtree returns each result's taxonID pre-matched to our
    catalog's own key format, with vernacularNames already inline — no
    crosswalk needed.

    Scoped + paginated (not per-taxon): a single highertaxonKey covers each
    configured subtree, ~5 requests for the current Cactaceae-only catalog,
    ~660 requests (~11 min at COL_API_RATE_LIMIT) for a full-Plantae catalog
    — vs. one request per taxon (thousands) or per genus (hundreds). Subtrees
    over GBIF's 100,000-offset cap are split further; see
    _fetch_col_vernacular_subtree.
    """
    children_index = _build_catalog_children_index(catalog)
    result: dict[str, list[str]] = {}
    for root_key in CONFIG.taxonomy_roots:
        root = catalog.get(root_key)
        if root is None:
            print(f"  taxonomy root {root_key!r} not found in catalog, skipping COL vernacular fetch.")
            continue
        root_name = str(root.get("scientific_name") or "").replace("_", " ")
        _fetch_col_vernacular_subtree(root_name, root_key, catalog, children_index, result)
    return result


# ---------------------------------------------------------------------------
# Phase 3: Name loading
# ---------------------------------------------------------------------------

def load_inat_vernacular(dwca_bytes: bytes) -> dict[str, list[str]]:
    """Return inat_id -> all English vernacular names found."""
    result: dict[str, list[str]] = {}
    seen: dict[str, set[str]] = {}
    zf = zipfile.ZipFile(io.BytesIO(dwca_bytes))
    for entry in sorted(zf.namelist()):
        if not (entry.startswith("VernacularNames") and entry.endswith(".csv")):
            continue
        with io.TextIOWrapper(zf.open(entry), encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                taxon_id = (row.get("id") or "").strip()
                name = (row.get("vernacularName") or "").strip()
                lang = (row.get("language") or "").strip().lower()
                if not taxon_id or not name or lang not in ("en", "eng"):
                    continue
                if name not in seen.setdefault(taxon_id, set()):
                    result.setdefault(taxon_id, []).append(name)
                    seen[taxon_id].add(name)
    return result


# ---------------------------------------------------------------------------
# Catalog update
# ---------------------------------------------------------------------------

def apply_names(
    catalog: dict,
    inat_map: dict[str, list[str]],
    gbif_map: dict[str, list[str]],
) -> int:
    updated = 0
    for taxon_key, taxon in catalog.items():
        inat_id = str(taxon.get("inat_id") or "").strip()
        inat_names = (inat_map.get(inat_id) if inat_id else None) or []
        # Also pull vernacular names from synonym iNat IDs (e.g. Escobaria names
        # for a genus node whose primary iNat page is Pelecyphora).
        for syn_inat_id in (taxon.get("inat_synonym_ids") or []):
            for name in (inat_map.get(syn_inat_id) or []):
                if name not in inat_names:
                    inat_names = list(inat_names) + [name]
        # Look up COL XR vernacular under the primary key AND any synonym
        # keys (e.g. a reclassified species still carries its old COL XR
        # taxon key in gbif_synonym_keys) — gbif_map is keyed by taxon_key
        # directly (see fetch_col_vernacular), since each result's taxonID
        # already matches this catalog's own key format.
        gbif_keys = [taxon_key, *(taxon.get("gbif_synonym_keys") or [])]
        seen_gbif: set[str] = set()
        gbif_names: list[str] = []
        for gk in gbif_keys:
            for name in (gbif_map.get(gk) or []):
                if name not in seen_gbif:
                    gbif_names.append(name)
                    seen_gbif.add(name)
        seen = set(inat_names)
        merged = list(inat_names) + [n for n in gbif_names if n not in seen]
        if merged:
            taxon["common_name"] = merged[0]
            taxon["vernacular_names"] = merged
            updated += 1
    return updated


# ---------------------------------------------------------------------------
# iNat preferred names and images
# ---------------------------------------------------------------------------

INAT_TAXA_ENDPOINT = "https://api.inaturalist.org/v1/taxa"
INAT_OBS_ENDPOINT = "https://api.inaturalist.org/v1/observations"
INAT_PHOTO_BASE_URL = "https://www.inaturalist.org/photos"
INAT_BATCH_SIZE = 200
INAT_RATE_LIMIT = 1.0  # requests per second
INAT_ATTEMPTS = 3
OCCURRENCE_PARQUET_FILENAME = "occurrence.parquet"


def fetch_taxa_batch(ids: list[str], timeout: int = 30) -> list[dict]:
    params = {"id": ",".join(ids), "locale": "en", "per_page": str(len(ids))}
    url = f"{INAT_TAXA_ENDPOINT}?{urlencode(params)}"
    req = Request(url, headers={"User-Agent": _UA})
    with urlopen(req, timeout=timeout) as r:
        payload = json.loads(r.read().decode("utf-8"))
    results = payload.get("results") or []
    return results if isinstance(results, list) else []


def _clean(value: object) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in {"none", "null"} else text


_INAT_LICENSE_URLS: dict[str, str] = {
    "cc0":          "https://creativecommons.org/publicdomain/zero/1.0/",
    "pd":           "https://creativecommons.org/publicdomain/zero/1.0/",
    "cc-by":        "https://creativecommons.org/licenses/by/4.0/",
    "cc-by-sa":     "https://creativecommons.org/licenses/by-sa/4.0/",
    "cc-by-nd":     "https://creativecommons.org/licenses/by-nd/4.0/",
    "cc-by-nc":     "https://creativecommons.org/licenses/by-nc/4.0/",
    "cc-by-nc-sa":  "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "cc-by-nc-nd":  "https://creativecommons.org/licenses/by-nc-nd/4.0/",
}


def _normalize_license_url(raw: str) -> str:
    """Normalize a license code or URL to a canonical https CC URL.

    iNat short codes (e.g. "cc-by-nc") are mapped to their canonical URL.
    Existing URLs are normalized from http to https.
    Returns empty string if the input is empty.
    """
    if not raw:
        return ""
    canonical = _INAT_LICENSE_URLS.get(raw.strip().lower())
    if canonical:
        return canonical
    # Already a URL — normalize http → https
    return raw.strip().replace("http://", "https://", 1)


def extract_preferred_image_metadata(taxon_payload: dict) -> dict[str, str]:
    default_photo = taxon_payload.get("default_photo")
    if not isinstance(default_photo, dict):
        return {}
    license_code = _clean(default_photo.get("license_code"))
    if not _is_usable_license(license_code):
        return {}
    image_url = ""
    for field in ("original_url", "large_url", "medium_url", "url", "square_url"):
        v = _clean(default_photo.get(field))
        if v:
            image_url = v
            break
    if not image_url:
        return {}
    photo_id = _clean(default_photo.get("id"))
    return {
        "inat_preferred_image": image_url,
        "inat_preferred_image_license": _normalize_license_url(license_code),
        "inat_preferred_image_creator": _clean(default_photo.get("attribution_name")),
        "inat_preferred_image_attribution": _clean(default_photo.get("attribution")),
        "inat_preferred_image_references": f"{INAT_PHOTO_BASE_URL}/{photo_id}" if photo_id else "",
    }


def apply_inat_preferred(
    catalog: dict,
    inat_to_taxa: dict[str, list[str]],
    results: list[dict],
) -> tuple[int, int]:
    names_updated = 0
    images_updated = 0
    for taxon in results:
        inat_id = _clean(taxon.get("id"))
        preferred_name = _clean(taxon.get("preferred_common_name"))
        image_meta = extract_preferred_image_metadata(taxon)
        if not inat_id:
            continue
        for taxon_key in inat_to_taxa.get(inat_id, []):
            entry = catalog.get(taxon_key)
            if not entry:
                continue
            if preferred_name and not _clean(entry.get("inat_preferred_common_name")):
                entry["inat_preferred_common_name"] = preferred_name
                names_updated += 1
            if image_meta and not _clean(entry.get("inat_preferred_image")):
                entry.update(image_meta)
                images_updated += 1
    return names_updated, images_updated


def run_inat_preferred(catalog: dict) -> tuple[int, int]:
    # Primary pass: taxa with a direct inat_id missing name or image.
    inat_to_taxa: dict[str, list[str]] = {}
    for taxon_key, taxon in catalog.items():
        inat_id = _clean(taxon.get("inat_id"))
        if not inat_id:
            continue
        has_name = bool(_clean(taxon.get("inat_preferred_common_name")))
        has_image = bool(_clean(taxon.get("inat_preferred_image")))
        if has_name and has_image:
            continue
        inat_to_taxa.setdefault(inat_id, []).append(taxon_key)

    # Synonym fallback pass: taxa with inat_synonym_ids still missing name or image
    # after the primary pass (e.g. Pelecyphora genus has an image from its own iNat
    # page but no preferred name — fall back to Escobaria's iNat page).
    inat_synonym_to_taxa: dict[str, list[str]] = {}
    for taxon_key, taxon in catalog.items():
        syn_ids = taxon.get("inat_synonym_ids") or []
        if not syn_ids:
            continue
        has_name = bool(_clean(taxon.get("inat_preferred_common_name")))
        has_image = bool(_clean(taxon.get("inat_preferred_image")))
        if has_name and has_image:
            continue
        for syn_id in syn_ids:
            inat_synonym_to_taxa.setdefault(syn_id, []).append(taxon_key)

    all_ids = list(dict.fromkeys(list(inat_to_taxa.keys()) + list(inat_synonym_to_taxa.keys())))
    combined_map = {**inat_synonym_to_taxa, **inat_to_taxa}  # primary takes precedence

    total_batches = (len(all_ids) + INAT_BATCH_SIZE - 1) // INAT_BATCH_SIZE
    eta_min = total_batches / INAT_RATE_LIMIT / 60
    print(
        f"  Taxa needing iNat preferred metadata: {len(inat_to_taxa):,} primary + "
        f"{len(inat_synonym_to_taxa):,} synonym fallback "
        f"({total_batches} batches, ~{eta_min:.0f} min)",
        flush=True,
    )
    if not all_ids:
        print("  Nothing to do.")
        return 0, 0

    names_updated = 0
    images_updated = 0
    errors = 0

    for i in range(0, len(all_ids), INAT_BATCH_SIZE):
        batch = all_ids[i : i + INAT_BATCH_SIZE]
        results = None
        for attempt in range(INAT_ATTEMPTS):
            started = time.monotonic()
            try:
                results = fetch_taxa_batch(batch)
                break
            except Exception as exc:
                print(f"  Batch error: {exc}", flush=True)
                time.sleep(2**attempt * 5 / INAT_RATE_LIMIT if attempt < INAT_ATTEMPTS - 1 else 1.0 / INAT_RATE_LIMIT)
        if results is None:
            errors += 1
            continue
        n, im = apply_inat_preferred(catalog, combined_map, results)
        names_updated += n
        images_updated += im
        request_num = i // INAT_BATCH_SIZE + 1
        if request_num % 10 == 0:
            remaining = max(total_batches - request_num, 0)
            print(
                f"  [{request_num:,}/{total_batches:,}] names={names_updated:,} "
                f"images={images_updated:,} errors={errors:,} remaining={remaining:,}",
                flush=True,
            )
        time.sleep(max(0.0, 1.0 / INAT_RATE_LIMIT - (time.monotonic() - started)))

    return names_updated, images_updated


def update_name_index(payload: dict) -> int:
    """Add all vernacular/preferred name entries missing from the index."""
    catalog = payload["catalog"]
    index = payload["combined_name_index"]
    added = 0
    for taxon_key, taxon in catalog.items():
        candidates: list[str] = []
        # Scientific name must always be searchable, including for non-leaf taxa
        # (genera, families, etc.) that build_catalog never adds to the index.
        sci = str(taxon.get("scientific_name") or "").replace("_", " ").strip()
        if sci:
            candidates.append(sci)
        for field in ("common_name", "inat_preferred_common_name"):
            raw = str(taxon.get(field) or "").strip()
            if raw:
                candidates.append(raw)
        for name in taxon.get("vernacular_names") or []:
            raw = str(name).strip()
            if raw:
                candidates.append(raw)
        # Old names must be searchable (genus synonyms and collapsed species/infra synonyms).
        for name in (taxon.get("genus_synonym_names") or []) + (taxon.get("gbif_synonym_names") or []):
            raw = str(name).replace("_", " ").strip()
            if raw:
                candidates.append(raw)
        for raw in candidates:
            key = _normalize_index_key(raw)
            if not key:
                continue
            existing = set(index.get(key, []))
            if taxon_key not in existing:
                existing.add(taxon_key)
                index[key] = sorted(existing)
                added += 1
    return added


# ---------------------------------------------------------------------------
# GBIF backup images from occurrence DWCA
# ---------------------------------------------------------------------------

_LICENSE_PRIORITY = [
    ("publicdomain", 0), ("cc0", 0),
    ("/by/4", 1), ("/by/3", 1), ("/by/2", 1), ("cc by ", 1),
    ("/by-sa/", 2), ("cc by-sa", 2),
    ("/by-nc/", 3), ("cc by-nc ", 3),
    ("/by-nc-sa/", 4), ("cc by-nc-sa", 4),
]
_USABLE_LICENSES = {
    "cc0", "cc by", "cc-by", "/by/", "/by-nd/", "/by-sa/", "/by-nc/", "/by-nc-sa/", "/by-nc-nd/",
    "publicdomain", "public domain",
}
_BAD_EVIDENCE = {"track", "scat", "feather", "bone", "molt", "hair"}
_OKAY_EVIDENCE = {"gall", "egg", "construction", "leafmine"}
_SUBSPECIES_RANKS = {"SUBSPECIES", "VARIETY", "FORM"}


def _license_score(s: str) -> int:
    n = s.strip().lower()
    for pattern, score in _LICENSE_PRIORITY:
        if pattern in n:
            return score
    return 99


def _is_usable_license(s: str) -> bool:
    n = s.strip().lower()
    # "pd" is iNat's code for public domain; check exact match before substring scan
    # to avoid false-positive on e.g. "updated".
    return n == "pd" or any(p in n for p in _USABLE_LICENSES)


def _occurrence_quality(vitality: str, evidence: str, rcs: str) -> int:
    """How well an observation shows its taxon, lower is better: alive first,
    then by evidence, then by phenology."""
    v = 0 if vitality == "alive" else (2 if vitality == "dead" else 1)
    if evidence == "organism":
        e = 0
    elif not evidence:
        e = 1
    elif any(b in evidence for b in _BAD_EVIDENCE):
        e = 3
    elif any(o in evidence for o in _OKAY_EVIDENCE):
        e = 2
    else:
        e = 1
    r = (0 if rcs == "flowers" else
         1 if rcs in {"fruits or seeds", "fruits", "seeds"} else
         2 if rcs == "flower buds" else 3)
    return v * 16 + e * 4 + r


# occurrence.txt has a row per observation with ~220 columns (240 GB at 178M rows),
# so both files are parsed by several processes, each a stretch of bytes at a time.
PARSE_WORKERS = int(os.environ.get("WW_PARSE_WORKERS") or min(8, max(1, (os.cpu_count() or 2) // 2)))
_PART_BYTES = 1 << 30


def file_parts(path: Path) -> list[tuple[int, int]]:
    size = path.stat().st_size
    return [(start, min(start + _PART_BYTES, size)) for start in range(0, size, _PART_BYTES)]


def read_export(path: Path, columns: tuple[str, ...], part: tuple[int, int] | None = None):
    """(byte position, values of the given columns) of every row of a GBIF text
    file that begins within `part`. Columns the file doesn't have are "".

    These files have no quoting: a value may begin with a quotation mark, which a
    csv reader would take as the start of a value that spans rows. Rows with the
    wrong number of columns are left out and counted."""
    start, end = part or (0, path.stat().st_size)
    malformed = 0
    with open(path, "rb", buffering=1 << 22) as f:
        header = f.readline()
        names = header.decode("utf-8").rstrip("\r\n").split("\t")
        width = len(names)
        at = [names.index(c) if c in names else -1 for c in columns]
        if start > len(header):
            f.seek(start - 1)
            position = start - 1 + len(f.readline())  # the rest of a row of the part before
        else:
            position = len(header)
        while position < end:
            line = f.readline()
            if not line:
                break
            fields = line.rstrip(b"\r\n").split(b"\t")
            if len(fields) == width:
                yield position, [fields[i].decode("utf-8").strip() if i >= 0 else "" for i in at]
            else:
                malformed += 1
            position += len(line)
    if malformed:
        print(f"  {path.name} [{start:,}, {end:,}): {malformed:,} malformed rows left out", flush=True)


@contextmanager
def parse_pool(initializer, *args):
    """A map that keeps the order, over PARSE_WORKERS processes which each ran initializer(*args)."""
    if PARSE_WORKERS <= 1:
        initializer(*args)
        yield map
        return
    with ProcessPoolExecutor(
        PARSE_WORKERS, mp_context=get_context("spawn"), initializer=initializer, initargs=args,
    ) as pool:
        yield pool.map


class TaxonRouter:
    """The catalog taxon that an occurrence belongs to.

    By taxonKey: since Dec 2026 the exports have it in this catalog's own keys
    (sync_gbif asks for them with a top-level checklistKey), which is exact. A
    name isn't: homonyms exist, and the name index has common names too, some of
    which are another species' scientific name ("Boa constrictor").

    By name when the key is not in the catalog, as in older exports, whose keys
    are of the GBIF Backbone. Several matches are not guessed between.
    """

    AMBIGUOUS = ""

    def __init__(self, catalog: dict, name_index: dict[str, list[str]]) -> None:
        self._names = name_index
        self._keys = {key: key for key in catalog}
        for key, taxon in catalog.items():
            for synonym in taxon.get("gbif_synonym_keys") or []:
                self._keys.setdefault(str(synonym), key)
        self._known: dict[tuple[str, str, str], tuple[str, str | None]] = {}

    def route(self, taxon_key: str, name: str, reported_rank: str) -> tuple[str, str | None]:
        """(rank of the name, catalog key), the key None without a match and
        AMBIGUOUS with several."""
        query = (taxon_key, name, reported_rank)
        known = self._known.get(query)
        if known is None:
            known = self._known[query] = self._route(*query)
        return known

    def _route(self, taxon_key: str, name: str, reported_rank: str) -> tuple[str, str | None]:
        rank = name_rank(name, reported_rank)
        key = self._keys.get(taxon_key)
        if key is not None:
            return rank, key
        matches = [m for m in self._names.get(normalize_name(clean_name(name, rank)), []) if m in self._keys]
        if len(matches) > 1:
            return rank, self.AMBIGUOUS
        return rank, matches[0] if matches else None


def _build_scientific_name_index(catalog: dict) -> dict[str, list[str]]:
    """normalize_name(scientific/synonym name) -> [taxon_key, ...].

    Self-contained rather than reusing payload["combined_name_index"]: this
    runs (via run_gbif_backup, in Phase 3 of main()) before update_name_index
    has folded gbif_synonym_names into that index, so at this point in the
    pipeline it wouldn't yet cover synonyms.
    """
    index: dict[str, list[str]] = defaultdict(list)
    for taxon_key, taxon in catalog.items():
        name_key = normalize_name(str(taxon.get("scientific_name") or ""))
        if name_key:
            index[name_key].append(taxon_key)
        for old_name in taxon.get("gbif_synonym_names") or []:
            key = normalize_name(str(old_name))
            if key:
                index[key].append(taxon_key)
    return dict(index)


_SCAN_COLUMNS = (
    "gbifID", "scientificName", "taxonRank", "taxonKey", "catalogNumber", "vitality", "reproductiveCondition", "dynamicProperties",
)
_IMAGE_COLUMNS = ("gbifID", "license", "type", "format", "identifier", "creator", "rightsHolder", "references")
_IMAGE_BATCH = 200_000

_scan: dict = {}


def _start_scan(path: Path, catalog_names: dict, unmatched: set[str]) -> None:
    _scan.update(
        path=path, router=TaxonRouter(catalog_names, _build_scientific_name_index(catalog_names)),
        numbers={key: i for i, key in enumerate(catalog_names)}, unmatched=unmatched,
    )


def _evidence(dynamic_properties: str) -> str:
    if not dynamic_properties:
        return ""
    try:
        evidence = json.loads(dynamic_properties).get("evidenceOfPresence", "")
    except (json.JSONDecodeError, TypeError, AttributeError):
        return ""
    return (",".join(evidence) if isinstance(evidence, list) else (evidence or "")).lower()


def _scan_part(part: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    """gbifID, catalog position and quality of every routable occurrence of a part,
    and an observation id for each of the unmatched taxa it has."""
    router, numbers, unmatched = _scan["router"], _scan["numbers"], _scan["unmatched"]
    ids, taxa, quality, observations = array("q"), array("i"), array("B"), {}
    for _, (gbif_id, name, rank, taxon_key, catalog_number, vitality, rcs, properties) in read_export(_scan["path"], _SCAN_COLUMNS, part):
        if not gbif_id or not name:
            continue
        _, key = router.route(taxon_key, name, rank)
        if not key:
            continue
        if key in unmatched and key not in observations:
            observation = _extract_observation_id([catalog_number])
            if observation:
                observations[key] = observation
        ids.append(int(gbif_id))
        taxa.append(numbers[key])
        quality.append(_occurrence_quality(vitality.lower(), _evidence(properties), rcs.lower()))
    return np.array(ids, dtype=np.int64), np.array(taxa, dtype=np.int32), np.array(quality, dtype=np.uint8), observations


def _scan_occurrences(catalog: dict, unmatched: set[str], folder: Path) -> dict[str, str]:
    """Write which taxon each gbifID is of, and how good its photo would be, to
    sorted arrays in `folder` (13 bytes per observation; a dict took ~400).
    Returns {taxon key: observation id} for the unmatched taxa."""
    names = {k: {f: t[f] for f in ("scientific_name", "gbif_synonym_names", "gbif_synonym_keys") if f in t} for k, t in catalog.items()}
    observations: dict[str, str] = {}
    parts = file_parts(OCCURRENCE_PATH)
    found = []
    with parse_pool(_start_scan, OCCURRENCE_PATH, names, unmatched) as run:
        for i, (*arrays, first_seen) in enumerate(run(_scan_part, parts), 1):
            found.append(arrays)
            observations = first_seen | observations
            if i % 10 == 0 or i == len(parts):
                print(f"  {i}/{len(parts)} parts, {sum(len(a[0]) for a in found):,} gbifIDs mapped", flush=True)
    ids, taxa, quality = (np.concatenate(column) for column in zip(*found))
    del found
    order = np.argsort(ids, kind="stable")
    for name, values in (("ids", ids), ("taxa", taxa), ("quality", quality)):
        np.save(folder / f"{name}.npy", values[order])
    return observations


def _start_images(path: Path, folder: Path) -> None:
    _scan.update(path=path, **{name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in ("ids", "taxa", "quality")})


def _images_part(part: tuple[int, int]) -> dict[int, tuple]:
    """catalog position: (quality, license, byte position, image fields) of the
    best image of each taxon in a part of multimedia.txt."""
    ids, taxa, quality = _scan["ids"], _scan["taxa"], _scan["quality"]
    best: dict[int, tuple] = {}

    def choose(rows: list) -> None:
        wanted = np.array([row[0] for row in rows], dtype=np.int64)
        at = np.minimum(np.searchsorted(ids, wanted), len(ids) - 1)
        hits = np.flatnonzero(ids[at] == wanted)
        for i, taxon, q in zip(hits.tolist(), taxa[at[hits]].tolist(), quality[at[hits]].tolist()):
            _, position, (_, license_str, _, _, url, creator, holder, references) = rows[i]
            score = (q, _license_score(license_str), position)
            if taxon in best and score >= best[taxon][:3]:
                continue
            best[taxon] = (*score, {
                "gbif_backup_image": url,
                "gbif_backup_image_license": _normalize_license_url(license_str),
                "gbif_backup_image_creator": _clean(creator),
                "gbif_backup_image_attribution": _clean(holder),
                "gbif_backup_image_references": _clean(references),
            })

    rows: list = []
    for position, fields in read_export(_scan["path"], _IMAGE_COLUMNS, part):
        gbif_id, license_str, media_type, media_format, url, *_ = fields
        if not gbif_id or not url or not _is_usable_license(license_str):
            continue
        if not (media_type.lower() in {"stillimage", "image"} or media_format.lower().startswith("image/")):
            continue
        rows.append((int(gbif_id), position, fields))
        if len(rows) >= _IMAGE_BATCH:
            choose(rows)
            rows = []
    if rows and len(ids):
        choose(rows)
    return best


def _build_gbif_images(folder: Path) -> dict[int, dict]:
    """catalog position: best image record, from the arrays of _scan_occurrences.
    The first of equally good images wins."""
    best: dict[int, tuple] = {}
    with parse_pool(_start_images, MULTIMEDIA_PATH, folder) as run:
        for found in run(_images_part, file_parts(MULTIMEDIA_PATH)):
            for taxon, image in found.items():
                if taxon not in best or image[:3] < best[taxon][:3]:
                    best[taxon] = image
    print(f"  {len(best):,} taxa with images", flush=True)
    return {taxon: image[3] for taxon, image in best.items()}


def run_gbif_backup(catalog: dict) -> tuple[int, int]:
    """Stream occurrence.txt once: collect backup image candidates AND obs IDs for
    any taxa still lacking inat_id, then apply both results.

    Returns (images_updated, obs_ids_resolved).
    """
    if not OCCURRENCE_PATH.exists() or not MULTIMEDIA_PATH.exists():
        print("  Occurrence data not yet downloaded, skipping.", flush=True)
        return 0, 0
    # Taxa that still need an inat_id resolved via an observation lookup.
    unmatched_inat_keys: set[str] = {
        key for key, taxon in catalog.items()
        if not _clean(taxon.get("inat_id"))
        and (taxon.get("rank") or "").upper() in MAPPING_RANKS
    }
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    try:
        obs_ids = _scan_occurrences(catalog, unmatched_inat_keys, SCAN_DIR)
        print(f"  Collected obs IDs for {len(obs_ids):,} unmatched taxa", flush=True)
        taxon_images = _build_gbif_images(SCAN_DIR)
    finally:
        shutil.rmtree(SCAN_DIR, ignore_errors=True)
    obs_resolved = _resolve_obs_inat_ids(catalog, obs_ids)
    entries = list(catalog.values())
    for position, fields in taxon_images.items():
        entries[position].update(fields)
    return len(taxon_images), obs_resolved


# ---------------------------------------------------------------------------
# Image propagation
# ---------------------------------------------------------------------------

def propagate_images(catalog: dict) -> int:
    """Bottom-up pass: give imageless ancestor nodes an image from a direct child.

    Processes deepest nodes first so each parent can inherit from a child that
    may itself have just inherited from its own children — one row at a time up
    the tree. Prefers inat_preferred_image over gbif_backup_image.
    """
    path_to_key = {taxon["path"]: key for key, taxon in catalog.items()}
    children: dict[str, list[str]] = defaultdict(list)
    for key, taxon in catalog.items():
        path = taxon["path"]
        if "/" in path:
            parent_path = path.rsplit("/", 1)[0]
            parent_key = path_to_key.get(parent_path)
            if parent_key:
                children[parent_key].append(key)

    by_depth = sorted(catalog.keys(), key=lambda k: catalog[k]["path"].count("/"), reverse=True)

    inat_img_fields = (
        "inat_preferred_image",
        "inat_preferred_image_license",
        "inat_preferred_image_creator",
        "inat_preferred_image_attribution",
        "inat_preferred_image_references",
    )
    gbif_img_fields = (
        "gbif_backup_image",
        "gbif_backup_image_license",
        "gbif_backup_image_creator",
        "gbif_backup_image_attribution",
        "gbif_backup_image_references",
    )

    updated = 0
    for key in by_depth:
        taxon = catalog[key]
        if _clean(taxon.get("inat_preferred_image")) or _clean(taxon.get("gbif_backup_image")):
            continue
        inherited: dict | None = None
        child_keys = children.get(key, [])
        for child_key in child_keys:
            child = catalog[child_key]
            if _clean(child.get("inat_preferred_image")) and _is_usable_license(
                _clean(child.get("inat_preferred_image_license"))
            ):
                inherited = {f: child.get(f, "") for f in inat_img_fields}
                break
        if inherited is None:
            for child_key in child_keys:
                child = catalog[child_key]
                if _clean(child.get("gbif_backup_image")):
                    inherited = {f: child.get(f, "") for f in gbif_img_fields}
                    break
        if inherited:
            taxon.update(inherited)
            updated += 1
    return updated


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    # Phase 1: Build catalog from GBIF species list
    csv_path = CATALOG_DIR / "species_list.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Species list not found: {csv_path} — run sync_gbif first")
    print(f"Building catalog from {csv_path}...")
    catalog, combined_index = build_catalog(csv_path)
    missing_roots = [r for r in CONFIG.taxonomy_roots if str(r) not in catalog]
    if missing_roots:
        raise RuntimeError(
            f"Configured taxonomy roots {missing_roots} are missing from the built "
            f"catalog — species_list.csv is keyed by a different taxonomy."
        )
    check_leaf_name_collisions(catalog)
    payload: dict = {"catalog": catalog, "combined_name_index": combined_index}
    with open(CATALOG_PATH, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Wrote {len(catalog)} taxa to {CATALOG_PATH}")

    # Phase 2: ID mapping — download DWC-A once, reuse in Phase 3
    print("\nBuilding iNat ID mapping...")
    dwca_bytes = fetch_inat_dwca()
    build_mapping(catalog, dwca_bytes)
    id_updated = apply_mapping(catalog)
    print(f"Applied inat_id to {id_updated:,} catalog entries.")
    MAPPING_PATH.unlink(missing_ok=True)
    inferred = infer_species_inat_ids(catalog, dwca_bytes)
    print(f"Inferred inat_id for {inferred:,} additional species from children.")
    syn_ids_resolved = resolve_genus_synonym_ids(catalog, dwca_bytes)
    print(f"Resolved {syn_ids_resolved:,} inat_synonym_ids for genus nodes with synonym genera.")

    # Phase 3: Common names, preferred images, GBIF backup images.
    # run_gbif_backup also streams occurrence.txt to collect obs IDs for any taxa
    # still lacking inat_id, resolving them via the iNat observations API in the
    # same pass — no extra file scan needed.
    # Load vernacular name maps now (no inat_id dependency), but defer apply_names
    # until after run_gbif_backup so that obs-based inat_id resolutions also get
    # their iNat vernacular names applied.
    print("Loading iNat vernacular names...")
    inat_map = load_inat_vernacular(dwca_bytes)
    print(f"  iNat: {len(inat_map):,} English names")
    print("\nFetching COL XR vernacular names...")
    if SKIP_COL_VERNACULAR_FETCH:
        print("  Skipped (SKIP_COL_VERNACULAR_FETCH set)")
        gbif_map: dict[str, list[str]] = {}
    else:
        gbif_map = fetch_col_vernacular(catalog)
    print(f"  COL XR: {len(gbif_map):,} taxa with English names")
    print(f"  Catalog: {len(catalog):,} taxa")

    print("\nFetching GBIF backup images from occurrence data...")
    backup_n, obs_resolved = run_gbif_backup(catalog)
    print(f"  Resolved inat_id for {obs_resolved:,} additional taxa via observations.")

    updated = apply_names(catalog, inat_map, gbif_map)

    # Now that observation mapping is done, fetch iNat preferred names and images
    # for any newly resolved taxa (plus anything still pending).
    print("\nFetching iNat preferred names and images...")
    names_n, images_n = run_inat_preferred(catalog)

    print("\nPropagating images to imageless ancestor nodes...")
    inherited_n = propagate_images(catalog)
    print(f"  Propagated images to {inherited_n:,} ancestor nodes.")

    index_added = update_name_index(payload)
    print(f"Added {index_added:,} new entries to name search index.")

    with open(CATALOG_PATH, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Updated {updated:,} catalog entries with common names.")
    print(
        f"Updated {names_n:,} preferred common names, "
        f"{images_n:,} preferred images, {backup_n:,} GBIF backup images."
    )
    # Deferred until everything above succeeds — deleting it right after Phase 1
    # meant any crash in Phase 2/3 stranded a re-run with no way to resume
    # without re-fetching the species list from sync_gbif.
    csv_path.unlink(missing_ok=True)


def rebuild_index() -> None:
    with open(CATALOG_PATH, "rb") as f:
        payload = pickle.load(f)
    added = update_name_index(payload)
    with open(CATALOG_PATH, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Added {added:,} new entries to name search index.")


if __name__ == "__main__":  # pragma: no cover
    main()
