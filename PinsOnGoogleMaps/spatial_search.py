"""Stage 2b: GPU-accelerated multi-scale sliding-window search over OSM POIs."""

from __future__ import annotations

import os

# Must be set before importing torch/numpy on Windows Anaconda to avoid libiomp5md.dll conflict
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import math
from pathlib import Path

import numpy as np
import torch

from config import (
    CELL_PX,
    DEFAULT_ZOOMS,
    EMPTY_MAP_COORDS,
    GRID_H,
    GRID_W,
    QUERY_SPECS,
)

BLOCK_SIZE = 256
COARSE_STRIDE = 4

# Upward-biased 3x3 teardrop pin footprint kernel (center at [1, 1])
PIN_KERNEL = np.array(
    [
        [0.20, 0.55, 0.20],
        [0.25, 1.00, 0.25],
        [0.05, 0.10, 0.05],
    ],
    dtype=np.float32,
)


def latlon_to_world_px(lat: np.ndarray | float, lng: np.ndarray | float, zoom: int):
    """Convert WGS84 (lat, lng) to Web Mercator CSS pixels at zoom."""
    world_px = 256.0 * (2.0 ** zoom)
    lat_clipped = np.clip(lat, -85.05112878, 85.05112878)
    x_norm = (np.asarray(lng, dtype=np.float64) + 180.0) / 360.0
    sin_lat = np.sin(np.radians(lat_clipped))
    y_norm = 0.5 - np.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * np.pi)
    return x_norm * world_px, y_norm * world_px


def world_px_to_latlon(px: np.ndarray | float, py: np.ndarray | float, zoom: int) -> tuple[float, float]:
    """Convert Web Mercator CSS pixels at zoom back to WGS84 (lat, lng)."""
    world_px = 256.0 * (2.0 ** zoom)
    x_norm = float(px) / world_px
    y_norm = float(py) / world_px
    lng = x_norm * 360.0 - 180.0
    n = math.pi * (1.0 - 2.0 * y_norm)
    lat = math.degrees(math.atan(math.sinh(n)))
    return lat, lng


def window_to_center_latlon(wx: int, wy: int, zoom: int) -> tuple[float, float]:
    """Return center (lat, lng) of a GRID_W x GRID_H cell window starting at (wx, wy)."""
    center_px = (wx + GRID_W * 0.5) * CELL_PX
    center_py = (wy + GRID_H * 0.5) * CELL_PX
    return world_px_to_latlon(center_px, center_py, zoom)


def center_latlon_to_window_origin(lat: float, lng: float, zoom: int) -> tuple[int, int]:
    """Return nearest top-left cell (wx, wy) for a viewport centered at (lat, lng)."""
    px, py = latlon_to_world_px(lat, lng, zoom)
    wx = int(round(float(px) / CELL_PX - GRID_W * 0.5))
    wy = int(round(float(py) / CELL_PX - GRID_H * 0.5))
    return wx, wy


def _convolve_pin_footprint(raw_count: np.ndarray) -> np.ndarray:
    """Convert raw POI count grid (H, W) into clipped [0, 1] visual pin coverage."""
    present = (1.0 - np.exp(-1.5 * raw_count)).astype(np.float32)
    h, w = present.shape
    padded = np.pad(present, 1, mode="constant", constant_values=0.0)
    vis = np.zeros((h, w), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            weight = float(PIN_KERNEL[ky, kx])
            if weight > 0.0:
                vis += weight * padded[ky : ky + h, kx : kx + w]
    return np.clip(vis, 0.0, 1.0)


def _compute_count_penalty(poi_counts: np.ndarray) -> np.ndarray:
    """Penalty discouraging overly sparse (<15) or overly crowded (>250) pin counts."""
    c = poi_counts.astype(np.float32)
    penalty = np.zeros_like(c)
    low = c < 15.0
    penalty[low] = 0.02 * (15.0 - c[low]) / 9.0
    high = c > 250.0
    penalty[high] = np.minimum(0.06, 0.04 * (c[high] - 250.0) / 350.0)
    return penalty


def _is_diverse(cand: dict, existing: list[dict]) -> bool:
    """Spatial NMS: reject candidates with same query & zoom within half a viewport."""
    for kept in existing:
        if kept["query_key"] == cand["query_key"] and kept["zoom"] == cand["zoom"]:
            if (
                abs(kept["wx"] - cand["wx"]) < GRID_W * 0.5
                and abs(kept["wy"] - cand["wy"]) < GRID_H * 0.5
            ):
                return False
    return True


def _insert_candidate(pool: list[dict], cand: dict, keep_limit: int) -> None:
    """Insert candidate into sorted pool while preserving spatial diversity."""
    if len(pool) >= keep_limit and cand["predicted_score"] <= pool[-1]["predicted_score"]:
        return

    # Replace same-location duplicate if new score is higher
    for idx, kept in enumerate(pool):
        if kept["query_key"] == cand["query_key"] and kept["zoom"] == cand["zoom"]:
            if (
                abs(kept["wx"] - cand["wx"]) < GRID_W * 0.5
                and abs(kept["wy"] - cand["wy"]) < GRID_H * 0.5
            ):
                if cand["predicted_score"] > kept["predicted_score"]:
                    pool[idx] = cand
                    pool.sort(key=lambda x: x["predicted_score"], reverse=True)
                return

    pool.append(cand)
    pool.sort(key=lambda x: x["predicted_score"], reverse=True)
    if len(pool) > keep_limit:
        del pool[keep_limit:]


def _score_block_and_update(
    patches_np: np.ndarray,
    win_xs: np.ndarray,
    win_ys: np.ndarray,
    poi_counts_np: np.ndarray,
    query_key: str,
    query_str: str,
    zoom: int,
    targets_t: torch.Tensor,
    target_sums_t: torch.Tensor,
    dense_frame_mask_t: torch.Tensor,
    max_pois: int,
    device: torch.device,
    dtype: torch.dtype,
    frame_pools: list[list[dict]],
    pool_limit: int,
    batch_size: int = 2048,
) -> None:
    """Evaluate candidate patches in batches on GPU/CPU and update per-frame pools."""
    d_cells = float(GRID_W * GRID_H)
    eps = 1e-4
    penalties_all = _compute_count_penalty(poi_counts_np)
    n_patches = len(patches_np)
    u_frames = targets_t.shape[0]
    top_per_batch = min(4, n_patches)

    for start in range(0, n_patches, batch_size):
        end = min(start + batch_size, n_patches)
        c_t = torch.from_numpy(patches_np[start:end]).to(device=device, dtype=dtype)
        sc_t = c_t.float().sum(dim=1, keepdim=True)  # (B, 1)
        m_t = torch.matmul(c_t, targets_t.T).float()  # (B, U)

        dice1 = (2.0 * m_t + eps) / (target_sums_t + sc_t + eps)
        dice0 = (2.0 * (d_cells - target_sums_t - sc_t + m_t) + eps) / (
            (d_cells - target_sums_t) + (d_cells - sc_t) + eps
        )
        pen_t = torch.from_numpy(penalties_all[start:end]).to(device=device).unsqueeze(1)
        scores = 0.5 * (dice1 + dice0) - pen_t

        # Mask out >max_pois windows for non-dense frames
        cnt_t = torch.from_numpy(poi_counts_np[start:end]).to(device=device).unsqueeze(1)
        over_max = (cnt_t > max_pois) & (~dense_frame_mask_t)
        if over_max.any():
            scores = scores.masked_fill(over_max, -1.0)

        k_cur = min(top_per_batch, end - start)
        top_vals, top_idxs = torch.topk(scores, k=k_cur, dim=0)  # (k_cur, U)
        vals_np = top_vals.detach().cpu().numpy()
        idxs_np = top_idxs.detach().cpu().numpy()

        # Quick vectorized threshold check: find frames where best batch score > pool worst
        min_needed = np.array(
            [p[-1]["predicted_score"] if len(p) >= pool_limit else -1.0 for p in frame_pools],
            dtype=np.float32,
        )
        improved_frames = np.nonzero(vals_np[0] > min_needed)[0]
        for u in improved_frames:
            pool = frame_pools[int(u)]
            for rank in range(k_cur):
                sc = float(vals_np[rank, u])
                if sc <= -0.5:
                    break
                if len(pool) >= pool_limit and sc <= pool[-1]["predicted_score"]:
                    break
                p_idx = start + int(idxs_np[rank, u])
                wx = int(win_xs[p_idx])
                wy = int(win_ys[p_idx])
                lat, lng = window_to_center_latlon(wx, wy, zoom)
                cand = {
                    "mode": "search",
                    "query_key": query_key,
                    "query": query_str,
                    "zoom": int(zoom),
                    "wx": wx,
                    "wy": wy,
                    "lat": round(lat, 6),
                    "lng": round(lng, 6),
                    "poi_count": int(poi_counts_np[p_idx]),
                    "predicted_score": round(sc, 5),
                }
                _insert_candidate(pool, cand, pool_limit)


def _search_query_zoom(
    coords: np.ndarray,
    query_key: str,
    query_str: str,
    zoom: int,
    targets_t: torch.Tensor,
    target_sums_t: torch.Tensor,
    dense_frame_mask_t: torch.Tensor,
    has_dense_frames: bool,
    min_pois: int,
    max_pois: int,
    stride: int,
    device: torch.device,
    dtype: torch.dtype,
    frame_pools: list[list[dict]],
    pool_limit: int,
) -> int:
    """Slide windows over sparse 256x256 blocks for one (query, zoom). Returns windows evaluated."""
    if len(coords) < min_pois:
        return 0

    px, py = latlon_to_world_px(coords[:, 0], coords[:, 1], zoom)
    gx = np.floor(px / CELL_PX).astype(np.int64)
    gy = np.floor(py / CELL_PX).astype(np.int64)

    # Assign POIs to primary blocks (and adjacent left/top blocks via halo check)
    # To guarantee zero boundary artifacts, group by block index of every point, plus check
    # halo overlaps by building a sorted index or iterating active primary blocks.
    bx_pts = gx // BLOCK_SIZE
    by_pts = gy // BLOCK_SIZE

    # Any point within [bx*B - 1, (bx+1)*B + GRID_W + 1) can affect windows in block (bx, by).
    # For efficiency, collect unique (bx, by) from primary blocks AND blocks shifted by -1 in x/y
    # when point is near the left/top border of its block.
    active_blocks: set[tuple[int, int]] = set()
    for bx_v, by_v in zip(bx_pts.tolist(), by_pts.tolist()):
        active_blocks.add((bx_v, by_v))

    # Build fast spatial lookup by sorting points lexicographically by (by_pts, bx_pts)
    # Actually dictionary of (bx, by) -> slice of points is fast and tiny!
    block_points: dict[tuple[int, int], list[int]] = {}
    for idx, (bx_v, by_v) in enumerate(zip(bx_pts.tolist(), by_pts.tolist())):
        block_points.setdefault((bx_v, by_v), []).append(idx)

    # Convert lists to index arrays
    block_arrs = {k: np.asarray(v, dtype=np.int64) for k, v in block_points.items()}
    total_windows = 0
    upper_pois = 2000 if has_dense_frames else max_pois

    grid_h_pad = BLOCK_SIZE + GRID_H + 2
    grid_w_pad = BLOCK_SIZE + GRID_W + 2

    for bx, by in sorted(active_blocks):
        # Gather points in 2x2 neighborhood (plus -1 edge) that fall inside halo
        x0 = bx * BLOCK_SIZE - 1
        y0 = by * BLOCK_SIZE - 1
        x1 = (bx + 1) * BLOCK_SIZE + GRID_W + 1
        y1 = (by + 1) * BLOCK_SIZE + GRID_H + 1

        sub_indices = []
        for dy_b in (-1, 0, 1):
            for dx_b in (-1, 0, 1):
                arr = block_arrs.get((bx + dx_b, by + dy_b))
                if arr is not None:
                    sub_indices.append(arr)
        if not sub_indices:
            continue
        cand_idx = np.concatenate(sub_indices)
        if len(cand_idx) < min_pois:
            continue

        px_b = gx[cand_idx]
        py_b = gy[cand_idx]
        in_box = (px_b >= x0) & (px_b < x1) & (py_b >= y0) & (py_b < y1)
        px_b = px_b[in_box] - x0
        py_b = py_b[in_box] - y0
        if len(px_b) < min_pois:
            continue

        raw = np.zeros((grid_h_pad, grid_w_pad), dtype=np.float32)
        np.add.at(raw, (py_b, px_b), 1.0)

        # 2D summed-area table on interior raw[1:, 1:] (where window origin (wy, wx) sits at +1,+1)
        sat = np.pad(raw, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        ys = np.arange(0, BLOCK_SIZE, stride, dtype=np.int64)
        xs = np.arange(0, BLOCK_SIZE, stride, dtype=np.int64)
        wy_grid, wx_grid = np.meshgrid(ys, xs, indexing="ij")
        # Offset +1 because raw index 1 corresponds to cell bx*BLOCK_SIZE / by*BLOCK_SIZE
        ry = wy_grid + 1
        rx = wx_grid + 1
        counts = (
            sat[ry + GRID_H, rx + GRID_W]
            - sat[ry, rx + GRID_W]
            - sat[ry + GRID_H, rx]
            + sat[ry, rx]
        )

        valid_mask = (counts >= min_pois) & (counts <= upper_pois)
        if not valid_mask.any():
            continue

        v_wy = wy_grid[valid_mask]
        v_wx = wx_grid[valid_mask]
        v_counts = counts[valid_mask].astype(np.int32)

        vis = _convolve_pin_footprint(raw)
        # Extract 24x32 patches vectorized
        dy_off = np.arange(GRID_H, dtype=np.int64)[None, :, None]
        dx_off = np.arange(GRID_W, dtype=np.int64)[None, None, :]
        py_idx = (v_wy + 1)[:, None, None] + dy_off
        px_idx = (v_wx + 1)[:, None, None] + dx_off
        patches = vis[py_idx, px_idx].reshape(len(v_wy), GRID_H * GRID_W)

        global_wx = bx * BLOCK_SIZE + v_wx
        global_wy = by * BLOCK_SIZE + v_wy
        total_windows += len(patches)

        _score_block_and_update(
            patches_np=patches,
            win_xs=global_wx,
            win_ys=global_wy,
            poi_counts_np=v_counts,
            query_key=query_key,
            query_str=query_str,
            zoom=zoom,
            targets_t=targets_t,
            target_sums_t=target_sums_t,
            dense_frame_mask_t=dense_frame_mask_t,
            max_pois=max_pois,
            device=device,
            dtype=dtype,
            frame_pools=frame_pools,
            pool_limit=pool_limit,
        )

    return total_windows


def _refine_candidates(
    pois_by_key: dict[str, np.ndarray],
    targets_np: np.ndarray,
    frame_pools: list[list[dict]],
    top_k: int,
    min_pois: int,
    max_pois: int,
) -> list[list[dict]]:
    """Fine 1-cell local search in [-3, +3] around each coarse candidate."""
    # Group refinement tasks by (query_key, zoom) so Mercator projection runs once per pair
    tasks_by_qz: dict[tuple[str, int], list[tuple[int, dict]]] = {}
    for u, pool in enumerate(frame_pools):
        for cand in pool:
            if cand["mode"] != "search":
                continue
            tasks_by_qz.setdefault((cand["query_key"], cand["zoom"]), []).append((u, cand))

    shift_range = range(-COARSE_STRIDE + 1, COARSE_STRIDE)  # -3..+3
    d_cells = float(GRID_W * GRID_H)
    eps = 1e-4

    refined_pools: list[list[dict]] = [[] for _ in frame_pools]

    for (q_key, zoom), items in tasks_by_qz.items():
        coords = pois_by_key[q_key]
        px, py = latlon_to_world_px(coords[:, 0], coords[:, 1], zoom)
        gx = np.floor(px / CELL_PX).astype(np.int64)
        gy = np.floor(py / CELL_PX).astype(np.int64)

        for u, cand in items:
            target = targets_np[u].reshape(-1)
            sf = float(target.sum())
            fill = sf / d_cells
            upper = 2000 if fill > 0.85 else max_pois

            wx0 = int(cand["wx"])
            wy0 = int(cand["wy"])
            pad = COARSE_STRIDE
            x_min = wx0 - pad - 1
            y_min = wy0 - pad - 1
            w_sub = GRID_W + 2 * pad + 2
            h_sub = GRID_H + 2 * pad + 2

            in_sub = (
                (gx >= x_min)
                & (gx < x_min + w_sub)
                & (gy >= y_min)
                & (gy < y_min + h_sub)
            )
            sx = gx[in_sub] - x_min
            sy = gy[in_sub] - y_min

            raw = np.zeros((h_sub, w_sub), dtype=np.float32)
            np.add.at(raw, (sy, sx), 1.0)
            vis = _convolve_pin_footprint(raw)

            best_score = -1.0
            best_cand = cand

            for dy in shift_range:
                for dx in shift_range:
                    rx = (wx0 + dx) - x_min
                    ry = (wy0 + dy) - y_min
                    cnt = int(raw[ry : ry + GRID_H, rx : rx + GRID_W].sum())
                    if cnt < min_pois or cnt > upper:
                        continue
                    patch = vis[ry : ry + GRID_H, rx : rx + GRID_W].reshape(-1)
                    sc = float(patch.sum())
                    m = float(np.dot(patch, target))
                    dice1 = (2.0 * m + eps) / (sf + sc + eps)
                    dice0 = (2.0 * (d_cells - sf - sc + m) + eps) / (
                        (d_cells - sf) + (d_cells - sc) + eps
                    )
                    pen = float(_compute_count_penalty(np.array([cnt]))[0])
                    score = 0.5 * (dice1 + dice0) - pen
                    if score > best_score:
                        best_score = score
                        nwx = wx0 + dx
                        nwy = wy0 + dy
                        lat, lng = window_to_center_latlon(nwx, nwy, zoom)
                        best_cand = {
                            "mode": "search",
                            "query_key": cand["query_key"],
                            "query": cand["query"],
                            "zoom": int(zoom),
                            "wx": int(nwx),
                            "wy": int(nwy),
                            "lat": round(lat, 6),
                            "lng": round(lng, 6),
                            "poi_count": cnt,
                            "predicted_score": round(score, 5),
                        }

            refined_pools[u].append(best_cand)

    # Final spatial NMS and Top-K trim per frame
    final_pools: list[list[dict]] = []
    for pool in refined_pools:
        pool.sort(key=lambda x: x["predicted_score"], reverse=True)
        kept: list[dict] = []
        for cand in pool:
            if _is_diverse(cand, kept):
                kept.append(cand)
                if len(kept) >= top_k:
                    break
        final_pools.append(kept)
    return final_pools


def search_best_locations(
    work_dir: Path,
    pois_npz_path: Path,
    zooms: list[int] | None = None,
    top_k: int = 10,
    min_pois: int = 6,
    max_pois: int = 600,
    stride: int = COARSE_STRIDE,
    use_gpu: bool = True,
) -> dict:
    """Find Top-K Google Maps (query, lat, lng, zoom) candidates per unique Bad Apple frame."""
    if zooms is None:
        zooms = list(DEFAULT_ZOOMS)

    with np.load(work_dir / "frames.npz") as fdata:
        targets_np = fdata["targets"].astype(np.float32)  # (U, 24, 32)
        fills_np = fdata["fills"].astype(np.float32)

    u_frames = len(targets_np)
    empty_mask = fills_np < 0.01
    non_empty_indices = np.nonzero(~empty_mask)[0]

    cuda_ok = use_gpu and torch.cuda.is_available()
    device = torch.device("cuda" if cuda_ok else "cpu")
    dtype = torch.float16 if cuda_ok else torch.float32
    print(
        f"Spatial search on {device} ({dtype}), {u_frames} unique frames, "
        f"{len(QUERY_SPECS)} queries x zooms {zooms}"
    )

    frame_pools: list[list[dict]] = [[] for _ in range(u_frames)]
    pool_limit = max(top_k * 2, 16)

    with np.load(pois_npz_path) as pdata:
        pois_by_key = {spec.key: pdata[spec.key] for spec in QUERY_SPECS if spec.key in pdata}

    if len(non_empty_indices) > 0:
        targets_flat = targets_np[non_empty_indices].reshape(len(non_empty_indices), -1)
        targets_t = torch.from_numpy(targets_flat).to(device=device, dtype=dtype)
        target_sums_t = targets_t.float().sum(dim=1).unsqueeze(0)  # (1, U_ne)
        dense_mask_np = fills_np[non_empty_indices] > 0.85
        has_dense = bool(dense_mask_np.any())
        dense_mask_t = torch.from_numpy(dense_mask_np).to(device=device).unsqueeze(0)

        ne_pools: list[list[dict]] = [[] for _ in range(len(non_empty_indices))]

        total_windows = 0
        for spec in QUERY_SPECS:
            coords = pois_by_key.get(spec.key)
            if coords is None or len(coords) < min_pois:
                continue
            for z in zooms:
                w_cnt = _search_query_zoom(
                    coords=coords,
                    query_key=spec.key,
                    query_str=spec.query,
                    zoom=z,
                    targets_t=targets_t,
                    target_sums_t=target_sums_t,
                    dense_frame_mask_t=dense_mask_t,
                    has_dense_frames=has_dense,
                    min_pois=min_pois,
                    max_pois=max_pois,
                    stride=stride,
                    device=device,
                    dtype=dtype,
                    frame_pools=ne_pools,
                    pool_limit=pool_limit,
                )
                total_windows += w_cnt
        print(f"Coarse search evaluated {total_windows:,} candidate windows.")

        refined_ne = _refine_candidates(
            pois_by_key=pois_by_key,
            targets_np=targets_np[non_empty_indices],
            frame_pools=ne_pools,
            top_k=top_k,
            min_pois=min_pois,
            max_pois=max_pois,
        )
        for local_i, u_idx in enumerate(non_empty_indices.tolist()):
            frame_pools[u_idx] = refined_ne[local_i]

    # Populate pure-empty frames with Pacific Ocean blank map
    empty_lat, empty_lng, empty_zoom = EMPTY_MAP_COORDS
    for u_idx in np.nonzero(empty_mask)[0].tolist():
        frame_pools[u_idx] = [
            {
                "mode": "empty_map",
                "query_key": "empty",
                "query": "",
                "zoom": int(empty_zoom),
                "wx": 0,
                "wy": 0,
                "lat": empty_lat,
                "lng": empty_lng,
                "poi_count": 0,
                "predicted_score": 1.0,
            }
        ]

    best_scores = [
        pool[0]["predicted_score"] if pool else 0.0 for pool in frame_pools
    ]
    mean_score = float(np.mean(best_scores)) if best_scores else 0.0
    print(f"Refined mean predicted score: {mean_score:.4f} (min={min(best_scores):.4f}, max={max(best_scores):.4f})")

    output = {
        "pois_npz": str(pois_npz_path),
        "zooms": zooms,
        "top_k": top_k,
        "mean_predicted_score": round(mean_score, 5),
        "frames": [
            {
                "unique_id": u,
                "fill": round(float(fills_np[u]), 4),
                "candidates": frame_pools[u],
            }
            for u in range(u_frames)
        ],
    }

    matches_path = work_dir / "matches.json"
    tmp_path = work_dir / "matches.tmp.json"
    tmp_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, matches_path)
    return output
