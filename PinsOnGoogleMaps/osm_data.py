"""Stage 2a: Download Geofabrik OSM PBF data and extract POIs per query."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import osmium
import requests
from tqdm import tqdm

from config import ALL_RELEVANT_KEYS, QUERY_SPECS, REGIONS


def resolve_pbf_path(
    data_dir: Path,
    region: str = "japan",
    pbf_path: Path | None = None,
    force_download: bool = False,
) -> Path:
    """Resolve or download the target .osm.pbf file."""
    data_dir.mkdir(parents=True, exist_ok=True)
    if pbf_path is not None:
        if not pbf_path.exists():
            raise FileNotFoundError(f"Custom PBF file not found: {pbf_path}")
        return pbf_path

    if region not in REGIONS:
        raise ValueError(f"Unknown region {region!r}. Choices: {', '.join(REGIONS)}")

    url = REGIONS[region]
    target = data_dir / f"{region}-latest.osm.pbf"
    if target.exists() and not force_download:
        return target

    download_with_resume(url, target)
    return target


def download_with_resume(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    """Stream-download a file with HTTP Range resume support and atomic rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    existing = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "PinsOnGoogleMaps/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        if resp.status_code == 416:
            # Range not satisfiable (likely already complete)
            part.replace(dest)
            return
        resp.raise_for_status()

        is_resume = resp.status_code == 206 and existing > 0
        mode = "ab" if is_resume else "wb"
        initial = existing if is_resume else 0

        content_len = resp.headers.get("Content-Length")
        total = initial + int(content_len) if content_len is not None else None

        desc = f"Downloading {dest.name}"
        with open(part, mode) as f, tqdm(
            total=total,
            initial=initial,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=desc,
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    part.replace(dest)


def _deduplicate_coords(coords: np.ndarray, precision: float = 20000.0) -> np.ndarray:
    """Deduplicate (N, 2) lat/lng points within ~5m using vectorized int64 hashing."""
    if len(coords) <= 1:
        return coords.astype(np.float32)
    ilat = np.round(coords[:, 0].astype(np.float64) * precision).astype(np.int64)
    ilng = np.round(coords[:, 1].astype(np.float64) * precision).astype(np.int64)
    keys = (ilat << 32) ^ (ilng & 0xFFFFFFFF)
    _, first_idx = np.unique(keys, return_index=True)
    first_idx.sort()
    return coords[first_idx].astype(np.float32)


def extract_pois_from_pbf(
    pbf_path: Path,
    out_npz_path: Path,
    force: bool = False,
) -> dict[str, int]:
    """Extract (lat, lng) coordinates for all QUERY_SPECS from a .osm.pbf file."""
    if out_npz_path.exists() and not force:
        with np.load(out_npz_path) as data:
            return {spec.key: int(len(data[spec.key])) for spec in QUERY_SPECS if spec.key in data}

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[tuple[float, float]]] = {spec.key: [] for spec in QUERY_SPECS}

    # Index specs by relevant tag keys so each object only checks candidate predicates
    key_to_specs: dict[str, list] = {}
    for spec in QUERY_SPECS:
        for k in spec.relevant_keys:
            key_to_specs.setdefault(k, []).append(spec)

    file_size = pbf_path.stat().st_size
    print(f"Extracting POIs from {pbf_path.name} ({file_size / 1e6:.1f} MB)...")

    fp = (
        osmium.FileProcessor(str(pbf_path))
        .with_locations("flex_mem")
        .with_filter(osmium.filter.EmptyTagFilter())
        .with_filter(osmium.filter.KeyFilter(*ALL_RELEVANT_KEYS))
    )

    processed = 0
    for obj in fp:
        if obj.is_relation():
            continue

        tags = obj.tags
        # Collect candidate specs matching at least one present relevant key
        seen_keys: set[str] | None = None
        candidates = []
        for tag in tags:
            specs_for_key = key_to_specs.get(tag.k)
            if specs_for_key:
                if seen_keys is None:
                    seen_keys = set()
                for s in specs_for_key:
                    if s.key not in seen_keys:
                        seen_keys.add(s.key)
                        candidates.append(s)

        if not candidates:
            continue

        matched_keys = [s.key for s in candidates if s.predicate(tags)]
        if not matched_keys:
            continue

        lat: float | None = None
        lng: float | None = None
        if obj.is_node():
            loc = obj.location
            if loc.valid():
                lat, lng = loc.lat, loc.lon
        elif obj.is_way():
            sum_lat = 0.0
            sum_lng = 0.0
            cnt = 0
            for nd in obj.nodes:
                loc = nd.location
                if loc.valid():
                    sum_lat += loc.lat
                    sum_lng += loc.lon
                    cnt += 1
            if cnt > 0:
                lat = sum_lat / cnt
                lng = sum_lng / cnt

        if lat is None or lng is None:
            continue

        for k in matched_keys:
            buckets[k].append((lat, lng))

        processed += 1
        if processed % 200000 == 0:
            print(f"  matched {processed:,} OSM objects...")

    arrays: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for spec in QUERY_SPECS:
        pts = buckets[spec.key]
        if pts:
            arr = np.asarray(pts, dtype=np.float32)
            arr = _deduplicate_coords(arr)
        else:
            arr = np.zeros((0, 2), dtype=np.float32)
        arrays[spec.key] = arr
        counts[spec.key] = int(len(arr))

    tmp_npz = out_npz_path.with_name(out_npz_path.stem + ".tmp.npz")
    np.savez_compressed(tmp_npz, **arrays)
    os.replace(tmp_npz, out_npz_path)

    summary_path = out_npz_path.with_suffix(".counts.json")
    summary = {
        "pbf": str(pbf_path),
        "counts": {spec.query: counts[spec.key] for spec in QUERY_SPECS},
        "counts_by_key": counts,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return counts


def prepare_osm_pois(
    data_dir: Path,
    region: str = "japan",
    pbf_path: Path | None = None,
    force_download: bool = False,
    force_extract: bool = False,
) -> tuple[Path, dict[str, int]]:
    """Ensure PBF is downloaded and POIs are extracted into <stem>_pois.npz."""
    resolved_pbf = resolve_pbf_path(
        data_dir=data_dir,
        region=region,
        pbf_path=pbf_path,
        force_download=force_download,
    )
    stem = region if pbf_path is None else pbf_path.stem.replace(".osm", "")
    pois_npz = data_dir / f"{stem}_pois.npz"
    counts = extract_pois_from_pbf(resolved_pbf, pois_npz, force=force_extract)
    return pois_npz, counts
