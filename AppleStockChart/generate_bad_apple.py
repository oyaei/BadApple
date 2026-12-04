"""Generate a Bad Apple!! line-art video made from Apple (AAPL) daily candlestick charts.

Each frame is divided into an H x W grid of rectangular cells. Cells with contour
edges are matched to normalized slices of real AAPL daily OHLC data from chart.csv,
preserving horizontal, vertical, and diagonal continuity across cell boundaries,
with a faint date-range label in an uncluttered corner. Pure black cells remain
completely empty (no chart, no text, no border).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm


COLOR_SCHEMES: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    # Stored as RGB tuples; converted to BGR when assembling OpenCV frames.
    "stock": {
        "bull_body": (36, 224, 130),
        "bull_wick": (27, 184, 106),
        "bear_body": (255, 82, 82),
        "bear_wick": (217, 65, 65),
        "text": (92, 92, 98),
    },
    "jp": {
        "bull_body": (255, 82, 82),
        "bull_wick": (217, 65, 65),
        "bear_body": (56, 189, 248),
        "bear_wick": (42, 150, 198),
        "text": (92, 92, 98),
    },
    "mono": {
        "bull_body": (255, 255, 255),
        "bull_wick": (210, 210, 210),
        "bear_body": (185, 185, 192),
        "bear_wick": (145, 145, 152),
        "text": (86, 86, 92),
    },
}


@dataclasses.dataclass(frozen=True)
class StockData:
    """Sorted daily OHLC arrays and compact date strings."""

    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    short_dates: List[str]


@dataclasses.dataclass
class SliceBank:
    """Precomputed candlestick slices and evaluation descriptors."""

    slices: List[Tuple[int, int]]
    masks: np.ndarray          # (K, eval_h, eval_w) float32
    masks_flat: np.ndarray     # (K, eval_h * eval_w) float32
    masks_t: np.ndarray        # (eval_h * eval_w, K) contiguous float32
    mask_mass: np.ndarray      # (K,) float32
    inv_mass_fp: np.ndarray    # (K,) float32 = 0.35 / mask_mass
    left_prof: np.ndarray      # (K, eval_h) float32
    right_prof: np.ndarray     # (K, eval_h) float32
    top_prof: np.ndarray       # (K, eval_w) float32
    bot_prof: np.ndarray       # (K, eval_w) float32
    corner_tl: np.ndarray      # (K,) float32
    corner_tr: np.ndarray      # (K,) float32
    corner_bl: np.ndarray      # (K,) float32
    corner_br: np.ndarray      # (K,) float32
    eval_h: int
    eval_w: int


def load_stock_data(csv_path: Path) -> StockData:
    """Load daily OHLC stock CSV supporting UTF-8 and Shift-JIS/CP932."""
    df: Optional[pd.DataFrame] = None
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis"):
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            break
        except UnicodeDecodeError as exc:
            last_err = exc
    if df is None:
        raise RuntimeError(f"Failed to decode CSV {csv_path}: {last_err}")

    col_map = {
        "日付": "date",
        "Date": "date",
        "始値": "open",
        "Open": "open",
        "高値": "high",
        "High": "high",
        "安値": "low",
        "Low": "low",
        "終値": "close",
        "Close": "close",
    }
    df = df.rename(columns={c: col_map.get(c, c) for c in df.columns})
    required = ["date", "open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns {missing}; found {df.columns.tolist()}")

    df["dt"] = pd.to_datetime(df["date"])
    df = df.sort_values("dt").reset_index(drop=True)

    short_dates = [f"{dt.year % 100:02d}/{dt.month:02d}/{dt.day:02d}" for dt in df["dt"]]
    return StockData(
        opens=df["open"].to_numpy(dtype=np.float64),
        highs=df["high"].to_numpy(dtype=np.float64),
        lows=df["low"].to_numpy(dtype=np.float64),
        closes=df["close"].to_numpy(dtype=np.float64),
        short_dates=short_dates,
    )


def compute_eval_grid(cell_w: int, cell_h: int, target_w: int = 16) -> Tuple[int, int]:
    """Compute evaluation grid dimensions matching the cell aspect ratio."""
    eval_w = max(8, target_w)
    eval_h = max(8, int(round(eval_w * (cell_h / cell_w))))
    return eval_h, eval_w


def render_eval_mask(
    stock: StockData,
    s: int,
    e: int,
    eval_h: int,
    eval_w: int,
) -> Optional[np.ndarray]:
    """Render a normalized candlestick evaluation mask in [0, 1] of shape (eval_h, eval_w)."""
    oh = stock.highs[s : e + 1]
    ol = stock.lows[s : e + 1]
    oo = stock.opens[s : e + 1]
    oc = stock.closes[s : e + 1]

    y_min = float(ol.min())
    y_max = float(oh.max())
    span = y_max - y_min
    if span <= 1e-9:
        return None

    mask = np.zeros((eval_h, eval_w), dtype=np.float32)
    cnt = e - s + 1
    body_hi_arr = np.maximum(oo, oc)
    body_lo_arr = np.minimum(oo, oc)

    for px in range(eval_w):
        i0 = int(px * cnt / eval_w)
        i1 = max(i0 + 1, int((px + 1) * cnt / eval_w))
        i1 = min(i1, cnt)

        hi_norm = (float(oh[i0:i1].max()) - y_min) / span
        lo_norm = (float(ol[i0:i1].min()) - y_min) / span
        r_top = int(round((1.0 - hi_norm) * (eval_h - 1)))
        r_bot = int(round((1.0 - lo_norm) * (eval_h - 1)))
        r_top = max(0, min(eval_h - 1, r_top))
        r_bot = max(r_top, min(eval_h - 1, r_bot))
        mask[r_top : r_bot + 1, px] = np.maximum(mask[r_top : r_bot + 1, px], 0.55)

        b_hi_norm = (float(body_hi_arr[i0:i1].max()) - y_min) / span
        b_lo_norm = (float(body_lo_arr[i0:i1].min()) - y_min) / span
        rb_top = int(round((1.0 - b_hi_norm) * (eval_h - 1)))
        rb_bot = int(round((1.0 - b_lo_norm) * (eval_h - 1)))
        rb_top = max(0, min(eval_h - 1, rb_top))
        rb_bot = max(rb_top, min(eval_h - 1, rb_bot))
        mask[rb_top : rb_bot + 1, px] = 1.0

    return mask


def _normalize_profile(vec: np.ndarray) -> np.ndarray:
    """Smooth a 1D border profile slightly and L2-normalize for dot-product alignment."""
    smoothed = gaussian_filter1d(vec.astype(np.float32), sigma=0.7, mode="nearest")
    norm = float(np.linalg.norm(smoothed))
    if norm > 1e-6:
        return smoothed / norm
    return smoothed


def build_slice_bank(
    stock: StockData,
    eval_h: int,
    eval_w: int,
    min_days: int,
    max_days: int,
) -> SliceBank:
    """Enumerate multi-scale contiguous slices from stock history and precompute masks."""
    n = len(stock.opens)
    max_days = min(max_days, n)
    min_days = max(2, min(min_days, max_days))

    length_specs: List[Tuple[int, int]] = []
    for length in range(min_days, min(13, max_days + 1)):
        length_specs.append((length, 1))
    for length in range(max(14, min_days), min(22, max_days + 1), 2):
        length_specs.append((length, 2))
    for length in range(max(24, min_days), min(45, max_days + 1), 4):
        length_specs.append((length, 3))
    for length in range(max(50, min_days), max_days + 1, 8):
        length_specs.append((length, 4))

    slices: List[Tuple[int, int]] = []
    masks: List[np.ndarray] = []

    for length, start_step in length_specs:
        for s in range(0, n - length + 1, start_step):
            e = s + length - 1
            mask = render_eval_mask(stock, s, e, eval_h, eval_w)
            if mask is not None and float(mask.sum()) > 0.0:
                slices.append((s, e))
                masks.append(mask)

    if not slices:
        raise RuntimeError("No valid candlestick slices could be constructed from CSV.")

    masks_arr = np.stack(masks, axis=0).astype(np.float32)
    k_count = masks_arr.shape[0]
    masks_flat = np.ascontiguousarray(masks_arr.reshape(k_count, -1))
    masks_t = np.ascontiguousarray(masks_flat.T)
    mask_mass = masks_flat.sum(axis=1)
    inv_mass_fp = (0.35 / (mask_mass + 1e-6)).astype(np.float32)

    left_prof = np.stack([_normalize_profile(m[:, 0]) for m in masks_arr], axis=0)
    right_prof = np.stack([_normalize_profile(m[:, -1]) for m in masks_arr], axis=0)
    top_prof = np.stack([_normalize_profile(m[0, :]) for m in masks_arr], axis=0)
    bot_prof = np.stack([_normalize_profile(m[-1, :]) for m in masks_arr], axis=0)

    corner_tl = masks_arr[:, :2, :2].mean(axis=(1, 2))
    corner_tr = masks_arr[:, :2, -2:].mean(axis=(1, 2))
    corner_bl = masks_arr[:, -2:, :2].mean(axis=(1, 2))
    corner_br = masks_arr[:, -2:, -2:].mean(axis=(1, 2))

    return SliceBank(
        slices=slices,
        masks=masks_arr,
        masks_flat=masks_flat,
        masks_t=masks_t,
        mask_mass=mask_mass,
        inv_mass_fp=inv_mass_fp,
        left_prof=left_prof,
        right_prof=right_prof,
        top_prof=top_prof,
        bot_prof=bot_prof,
        corner_tl=corner_tl,
        corner_tr=corner_tr,
        corner_bl=corner_bl,
        corner_br=corner_br,
        eval_h=eval_h,
        eval_w=eval_w,
    )


def _refine_seams(
    chosen: np.ndarray,
    top_idx: np.ndarray,
    top_scores: np.ndarray,
    edge_cells: np.ndarray,
    bank: SliceBank,
    rows: int,
    cols: int,
    seam_weight: float,
) -> np.ndarray:
    """Run a 2-pass Gauss-Seidel refinement over top-K candidates for cross-cell continuity."""
    if seam_weight <= 0.0:
        return chosen

    active_positions = np.argwhere(chosen >= 0)
    if len(active_positions) == 0:
        return chosen

    # Precompute border/corner edge activity per cell to weight only true contour crossings.
    has_left = edge_cells[:, :, :, :2].any(axis=(2, 3))
    has_right = edge_cells[:, :, :, -2:].any(axis=(2, 3))
    has_top = edge_cells[:, :, :2, :].any(axis=(2, 3))
    has_bot = edge_cells[:, :, -2:, :].any(axis=(2, 3))
    has_tl = edge_cells[:, :, :2, :2].any(axis=(2, 3))
    has_tr = edge_cells[:, :, :2, -2:].any(axis=(2, 3))
    has_bl = edge_cells[:, :, -2:, :2].any(axis=(2, 3))
    has_br = edge_cells[:, :, -2:, -2:].any(axis=(2, 3))

    for _ in range(2):
        for r, c in active_positions:
            cands = top_idx[r, c]
            cand_scores = top_scores[r, c].copy()

            # Horizontal & vertical 4-neighbors
            if c > 0 and chosen[r, c - 1] >= 0 and has_left[r, c] and has_right[r, c - 1]:
                nb = chosen[r, c - 1]
                cand_scores += seam_weight * (bank.left_prof[cands] @ bank.right_prof[nb])
            if c + 1 < cols and chosen[r, c + 1] >= 0 and has_right[r, c] and has_left[r, c + 1]:
                nb = chosen[r, c + 1]
                cand_scores += seam_weight * (bank.right_prof[cands] @ bank.left_prof[nb])
            if r > 0 and chosen[r - 1, c] >= 0 and has_top[r, c] and has_bot[r - 1, c]:
                nb = chosen[r - 1, c]
                cand_scores += seam_weight * (bank.top_prof[cands] @ bank.bot_prof[nb])
            if r + 1 < rows and chosen[r + 1, c] >= 0 and has_bot[r, c] and has_top[r + 1, c]:
                nb = chosen[r + 1, c]
                cand_scores += seam_weight * (bank.bot_prof[cands] @ bank.top_prof[nb])

            # Diagonal 4-neighbors
            diag_w = seam_weight * 0.75
            if r > 0 and c > 0 and chosen[r - 1, c - 1] >= 0 and has_tl[r, c] and has_br[r - 1, c - 1]:
                nb = chosen[r - 1, c - 1]
                cand_scores += diag_w * np.minimum(bank.corner_tl[cands], bank.corner_br[nb])
            if r > 0 and c + 1 < cols and chosen[r - 1, c + 1] >= 0 and has_tr[r, c] and has_bl[r - 1, c + 1]:
                nb = chosen[r - 1, c + 1]
                cand_scores += diag_w * np.minimum(bank.corner_tr[cands], bank.corner_bl[nb])
            if r + 1 < rows and c > 0 and chosen[r + 1, c - 1] >= 0 and has_bl[r, c] and has_tr[r + 1, c - 1]:
                nb = chosen[r + 1, c - 1]
                cand_scores += diag_w * np.minimum(bank.corner_bl[cands], bank.corner_tr[nb])
            if r + 1 < rows and c + 1 < cols and chosen[r + 1, c + 1] >= 0 and has_br[r, c] and has_tl[r + 1, c + 1]:
                nb = chosen[r + 1, c + 1]
                cand_scores += diag_w * np.minimum(bank.corner_br[cands], bank.corner_tl[nb])

            chosen[r, c] = int(cands[int(np.argmax(cand_scores))])

    return chosen


def match_frame(
    frame_bgr: np.ndarray,
    rows: int,
    cols: int,
    bank: SliceBank,
    prev_chosen: Optional[np.ndarray],
    prev_edges: Optional[np.ndarray],
    canny_low: int,
    canny_high: int,
    min_edge_pixels: int,
    hysteresis: float,
    seam_weight: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract frame line art and match each active cell to the best candlestick slice."""
    eval_h, eval_w = bank.eval_h, bank.eval_w
    target_w = cols * eval_w
    target_h = rows * eval_h

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (3, 3), 0.8)
    edges = cv2.Canny(blurred, canny_low, canny_high)

    if prev_edges is not None and prev_chosen is not None and np.array_equal(edges, prev_edges):
        return prev_chosen.copy(), edges

    chosen = np.full((rows, cols), -1, dtype=np.int32)
    if not np.any(edges):
        return chosen, edges

    # Full-frame distance transform keeps cross-cell contour continuity near borders.
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
    reward = np.exp(-(dist ** 2) / (2.0 * (1.15 ** 2))).astype(np.float32)
    penalty = (1.0 - np.exp(-(dist ** 2) / (2.0 * (2.0 ** 2)))).astype(np.float32)

    edge_cells = (
        edges.reshape(rows, eval_h, cols, eval_w)
        .transpose(0, 2, 1, 3)
        > 0
    )
    edge_counts = edge_cells.sum(axis=(2, 3))
    active_mask = edge_counts >= min_edge_pixels
    if not np.any(active_mask):
        return chosen, edges

    reward_cells = reward.reshape(rows, eval_h, cols, eval_w).transpose(0, 2, 1, 3).copy()
    # Pin candlesticks cleanly to cell borders where contours cross boundaries.
    reward_cells[:, :, 0, :] *= 1.75
    reward_cells[:, :, -1, :] *= 1.75
    reward_cells[:, :, 1:-1, 0] *= 1.75
    reward_cells[:, :, 1:-1, -1] *= 1.75

    penalty_cells = penalty.reshape(rows, eval_h, cols, eval_w).transpose(0, 2, 1, 3)

    active_rc = np.argwhere(active_mask)
    r_act = np.ascontiguousarray(reward_cells[active_mask].reshape(len(active_rc), -1))
    p_act = np.ascontiguousarray(penalty_cells[active_mask].reshape(len(active_rc), -1))
    r_mass = r_act.sum(axis=1, keepdims=True)

    # Vectorized Dice-style overlap minus false-positive penalty with minimal allocations.
    scores = r_act @ bank.masks_t
    scores *= 2.0
    denom = bank.mask_mass[None, :] + r_mass + 1e-6
    scores /= denom
    fp = p_act @ bank.masks_t
    fp *= bank.inv_mass_fp[None, :]
    scores -= fp

    if prev_chosen is not None and hysteresis > 0.0:
        for i, (r, c) in enumerate(active_rc):
            prev_k = int(prev_chosen[r, c])
            if prev_k >= 0:
                scores[i, prev_k] += hysteresis

    top_k = min(16, bank.masks.shape[0])
    # Negate in-place for fast argpartition of largest scores.
    scores *= -1.0
    top_idx_act = np.argpartition(scores, top_k - 1, axis=1)[:, :top_k]
    top_scores_act = -np.take_along_axis(scores, top_idx_act, axis=1)

    order = np.argsort(-top_scores_act, axis=1)
    top_idx_act = np.take_along_axis(top_idx_act, order, axis=1)
    top_scores_act = np.take_along_axis(top_scores_act, order, axis=1)

    top_idx = np.zeros((rows, cols, top_k), dtype=np.int32)
    top_scores = np.zeros((rows, cols, top_k), dtype=np.float32)

    for i, (r, c) in enumerate(active_rc):
        chosen[r, c] = int(top_idx_act[i, 0])
        top_idx[r, c] = top_idx_act[i]
        top_scores[r, c] = top_scores_act[i]

    refined = _refine_seams(
        chosen=chosen,
        top_idx=top_idx,
        top_scores=top_scores,
        edge_cells=edge_cells,
        bank=bank,
        rows=rows,
        cols=cols,
        seam_weight=seam_weight,
    )
    return refined, edges


def _load_compact_font(font_size: int) -> ImageFont.ImageFont:
    """Load a crisp narrow font for tiny corner date labels."""
    candidates = [
        r"C:\Windows\Fonts\ARIALN.TTF",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "DejaVuSans.ttf",
        "arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path) or not os.path.isabs(path):
            try:
                return ImageFont.truetype(path, font_size)
            except OSError:
                continue
    return ImageFont.load_default()


class TileRenderer:
    """LRU-free cached renderer for individual (cell_h, cell_w) candlestick tiles."""

    def __init__(
        self,
        stock: StockData,
        bank: SliceBank,
        cell_w: int,
        cell_h: int,
        color_mode: str,
        grid_border: int,
    ) -> None:
        self.stock = stock
        self.bank = bank
        self.cell_w = cell_w
        self.cell_h = cell_h
        self.scheme = COLOR_SCHEMES[color_mode]
        self.grid_border = max(0, min(255, grid_border))
        self.cache: Dict[int, np.ndarray] = {}
        self._base_canvas_cache: Dict[Tuple[int, int], np.ndarray] = {}

        base_size = max(7, min(14, int(round(cell_h * 0.21))))
        self.fonts: Dict[int, ImageFont.ImageFont] = {
            sz: _load_compact_font(sz) for sz in range(5, base_size + 1)
        }
        self.base_font_size = base_size

    def _pick_corner(self, k: int) -> str:
        """Pick the least crowded corner of the candlestick mask for the date label."""
        mask = self.bank.masks[k]
        h, w = mask.shape
        rh = max(2, h // 3)
        rw = max(4, (w * 2) // 3)
        masses = {
            "br": float(mask[h - rh :, w - rw :].sum()),
            "tl": float(mask[:rh, :rw].sum()),
            "bl": float(mask[h - rh :, :rw].sum()),
            "tr": float(mask[:rh, w - rw :].sum()),
        }
        return min(masses, key=masses.get)  # type: ignore[arg-type]

    def _draw_date_label(self, img: Image.Image, s: int, e: int, corner: str) -> None:
        """Render faint range label (e.g. '26/01/05 ~ 26/02/15') in the chosen corner."""
        label = f"{self.stock.short_dates[s]} ~ {self.stock.short_dates[e]}"
        draw = ImageDraw.Draw(img)

        chosen_font = self.fonts[5]
        tw = th = 0
        bbox = (0, 0, 0, 0)
        for sz in range(self.base_font_size, 4, -1):
            font = self.fonts[sz]
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            if tw <= self.cell_w - 4:
                chosen_font = font
                break

        pad_x = 2
        pad_y = 1
        if corner in ("tl", "bl"):
            x = pad_x - bbox[0]
        else:
            x = self.cell_w - pad_x - tw - bbox[0]

        if corner in ("tl", "tr"):
            y = pad_y - bbox[1]
        else:
            y = self.cell_h - pad_y - th - bbox[1]

        draw.text((x, y), label, fill=self.scheme["text"], font=chosen_font)

    def get_tile_bgr(self, k: int) -> np.ndarray:
        """Return cached (cell_h, cell_w, 3) uint8 BGR tile for slice index k."""
        cached = self.cache.get(k)
        if cached is not None:
            return cached

        s, e = self.bank.slices[k]
        img = Image.new("RGB", (self.cell_w, self.cell_h), (0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Draw top & left 1px cell grid lines before labels/candles for uniform 1px grid.
        if self.grid_border > 0:
            b = self.grid_border
            grid_rgb = (b, b, min(255, b + 8))
            draw.line([(0, 0), (self.cell_w - 1, 0)], fill=grid_rgb, width=1)
            draw.line([(0, 0), (0, self.cell_h - 1)], fill=grid_rgb, width=1)

        corner = self._pick_corner(k)
        self._draw_date_label(img, s, e, corner)

        # Draw real candlesticks strictly scaled from slice low.min() to high.max().
        oo = self.stock.opens[s : e + 1]
        oh = self.stock.highs[s : e + 1]
        ol = self.stock.lows[s : e + 1]
        oc = self.stock.closes[s : e + 1]

        y_min = float(ol.min())
        y_max = float(oh.max())
        span = max(y_max - y_min, 1e-9)
        cnt = e - s + 1
        h_max_idx = self.cell_h - 1

        def price_to_y(p: float) -> int:
            norm = (p - y_min) / span
            y = int(round((1.0 - norm) * h_max_idx))
            return max(0, min(h_max_idx, y))

        if cnt <= self.cell_w:
            slot_w = self.cell_w / cnt
            for idx in range(cnt):
                x0_slot = idx * slot_w
                x1_slot = (idx + 1) * slot_w
                x_center = int(round(0.5 * (x0_slot + x1_slot - 1.0)))
                x_center = max(0, min(self.cell_w - 1, x_center))

                body_w = max(1, int(round(slot_w * 0.72)))
                bx0 = max(0, x_center - body_w // 2)
                bx1 = min(self.cell_w - 1, bx0 + body_w - 1)

                bull = oc[idx] >= oo[idx]
                wick_col = self.scheme["bull_wick"] if bull else self.scheme["bear_wick"]
                body_col = self.scheme["bull_body"] if bull else self.scheme["bear_body"]

                y_hi = price_to_y(float(oh[idx]))
                y_lo = price_to_y(float(ol[idx]))
                draw.line([(x_center, y_hi), (x_center, y_lo)], fill=wick_col, width=1)

                y_b0 = price_to_y(float(max(oo[idx], oc[idx])))
                y_b1 = price_to_y(float(min(oo[idx], oc[idx])))
                draw.rectangle([bx0, y_b0, bx1, max(y_b0, y_b1)], fill=body_col)
        else:
            # Aggregate candles per horizontal pixel column when cnt > cell_w.
            for px in range(self.cell_w):
                i0 = int(px * cnt / self.cell_w)
                i1 = max(i0 + 1, int((px + 1) * cnt / self.cell_w))
                i1 = min(i1, cnt)

                o_val = float(oo[i0])
                c_val = float(oc[i1 - 1])
                h_val = float(oh[i0:i1].max())
                l_val = float(ol[i0:i1].min())

                bull = c_val >= o_val
                wick_col = self.scheme["bull_wick"] if bull else self.scheme["bear_wick"]
                body_col = self.scheme["bull_body"] if bull else self.scheme["bear_body"]

                y_hi = price_to_y(h_val)
                y_lo = price_to_y(l_val)
                draw.line([(px, y_hi), (px, y_lo)], fill=wick_col, width=1)

                y_b0 = price_to_y(max(o_val, c_val))
                y_b1 = price_to_y(min(o_val, c_val))
                draw.line([(px, y_b0), (px, max(y_b0, y_b1))], fill=body_col, width=1)

        tile_bgr = cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        self.cache[k] = tile_bgr
        return tile_bgr

    def _get_base_canvas(self, out_h: int, out_w: int) -> np.ndarray:
        """Build or return cached pure-black canvas with optional full-frame 1px cell grid."""
        key = (out_h, out_w)
        cached = self._base_canvas_cache.get(key)
        if cached is not None:
            return cached

        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        if self.grid_border > 0:
            b = self.grid_border
            grid_bgr = (min(255, b + 8), b, b)
            canvas[0:out_h:self.cell_h, :] = grid_bgr
            canvas[out_h - 1, :] = grid_bgr
            canvas[:, 0:out_w:self.cell_w] = grid_bgr
            canvas[:, out_w - 1] = grid_bgr

        self._base_canvas_cache[key] = canvas
        return canvas

    def compose_frame(self, chosen: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        """Assemble the full BGR canvas; -1 cells remain pure black (plus optional grid)."""
        canvas = self._get_base_canvas(out_h, out_w).copy()
        active = np.argwhere(chosen >= 0)
        for r, c in active:
            k = int(chosen[r, c])
            y0 = r * self.cell_h
            x0 = c * self.cell_w
            canvas[y0 : y0 + self.cell_h, x0 : x0 + self.cell_w] = self.get_tile_bgr(k)
        return canvas


def resolve_default_input(script_dir: Path) -> Path:
    """Resolve badapple.webm from parent directory or current working directory."""
    parent_candidate = script_dir.parent / "badapple.webm"
    if parent_candidate.exists():
        return parent_candidate
    cwd_candidate = Path.cwd() / "badapple.webm"
    if cwd_candidate.exists():
        return cwd_candidate
    return parent_candidate


def parse_preview_frames(spec: str) -> set[int]:
    """Parse comma-separated frame indices."""
    result: set[int] = set()
    if not spec.strip():
        return result
    for part in spec.split(","):
        part = part.strip()
        if part:
            result.add(int(part))
    return result


def build_arg_parser(script_dir: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render Bad Apple!! line art using Apple (AAPL) daily candlestick chart slices."
    )
    parser.add_argument("--input", type=Path, default=resolve_default_input(script_dir),
                        help="Input Bad Apple video path (default: ../badapple.webm)")
    parser.add_argument("--csv", type=Path, default=script_dir / "chart.csv",
                        help="Stock OHLC CSV path (default: AppleStockChart/chart.csv)")
    parser.add_argument("--output", type=Path, default=script_dir / "bad_apple_aapl.mp4",
                        help="Output MP4 path (default: AppleStockChart/bad_apple_aapl.mp4)")
    parser.add_argument("-H", "--rows", type=int, default=24,
                        help="Vertical grid divisions H (default: 24)")
    parser.add_argument("-W", "--cols", type=int, default=18,
                        help="Horizontal grid divisions W (default: 18)")
    parser.add_argument("--width", type=int, default=1440,
                        help="Target output video width (default: 1440)")
    parser.add_argument("--height", type=int, default=1080,
                        help="Target output video height (default: 1080)")
    parser.add_argument("--min-days", type=int, default=5,
                        help="Minimum days in a candlestick slice (default: 5)")
    parser.add_argument("--max-days", type=int, default=160,
                        help="Maximum days in a candlestick slice (default: 160)")
    parser.add_argument("--color-mode", choices=sorted(COLOR_SCHEMES.keys()), default="stock",
                        help="Candle color scheme: stock (green/red), jp (red/blue), mono (default: stock)")
    parser.add_argument("--grid-border", type=int, default=44,
                        help="Full-frame 1px cell grid intensity (0-255); 0 disables (default: 44)")
    parser.add_argument("--canny-low", type=int, default=45,
                        help="Canny lower threshold (default: 45)")
    parser.add_argument("--canny-high", type=int, default=130,
                        help="Canny upper threshold (default: 130)")
    parser.add_argument("--min-edge-pixels", type=int, default=2,
                        help="Minimum edge pixels in a cell to draw a chart (default: 2)")
    parser.add_argument("--hysteresis", type=float, default=0.025,
                        help="Temporal stability bonus for previous frame's slice (default: 0.025)")
    parser.add_argument("--seam-weight", type=float, default=0.20,
                        help="Cross-cell border/diagonal continuity weight (default: 0.20)")
    parser.add_argument("--fps", type=float, default=0.0,
                        help="Output FPS; 0 inherits input video FPS (default: 0)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Process at most N frames; 0 processes full video (default: 0)")
    parser.add_argument("--preview-frames", type=str, default="",
                        help="Comma-separated frame indices to save as PNGs")
    parser.add_argument("--preview-dir", type=Path, default=None,
                        help="Directory for preview PNGs (default: <output_dir>/preview)")
    parser.add_argument("--preview-only", action="store_true",
                        help="Only render preview frames and skip MP4 encoding")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    script_dir = Path(__file__).resolve().parent
    args = build_arg_parser(script_dir).parse_args(argv)

    if not args.input.exists():
        print(f"Error: input video not found: {args.input}", file=sys.stderr)
        return 1
    if not args.csv.exists():
        print(f"Error: stock CSV not found: {args.csv}", file=sys.stderr)
        return 1

    cell_w = max(16, args.width // args.cols)
    cell_h = max(12, args.height // args.rows)
    # H.264 yuv420p requires even width and height.
    if (cell_w * args.cols) % 2 != 0:
        cell_w = cell_w - 1 if cell_w > 16 else cell_w + 1
    if (cell_h * args.rows) % 2 != 0:
        cell_h = cell_h - 1 if cell_h > 12 else cell_h + 1
    out_w = cell_w * args.cols
    out_h = cell_h * args.rows

    stock = load_stock_data(args.csv)
    eval_h, eval_w = compute_eval_grid(cell_w, cell_h)
    bank = build_slice_bank(stock, eval_h, eval_w, args.min_days, args.max_days)

    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        print(f"Error: failed to open video {args.input}", file=sys.stderr)
        return 1

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_fps = args.fps if args.fps > 0 else src_fps
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_frames = min(total_src_frames, args.max_frames) if args.max_frames > 0 and total_src_frames > 0 else (
        args.max_frames if args.max_frames > 0 else total_src_frames
    )

    preview_set = parse_preview_frames(args.preview_frames)
    preview_dir = args.preview_dir or (args.output.parent / "preview")
    if preview_set:
        preview_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Grid: H={args.rows} x W={args.cols} | Cell: {cell_w}x{cell_h}px | Output: {out_w}x{out_h} @ {out_fps:.3f}fps\n"
        f"Stock: {len(stock.opens)} days ({stock.short_dates[0]}~{stock.short_dates[-1]}) | "
        f"Slice bank: {len(bank.slices)} slices (eval grid {eval_w}x{eval_h})"
    )

    renderer = TileRenderer(
        stock=stock,
        bank=bank,
        cell_w=cell_w,
        cell_h=cell_h,
        color_mode=args.color_mode,
        grid_border=args.grid_border,
    )

    ffmpeg_proc: Optional[subprocess.Popen] = None
    ffmpeg_log_path: Optional[Path] = None
    ffmpeg_log_file = None

    if not args.preview_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        ffmpeg_log_path = args.output.with_suffix(".ffmpeg.log")
        ffmpeg_log_file = open(ffmpeg_log_path, "w", encoding="utf-8")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{out_w}x{out_h}",
            "-r", f"{out_fps:.6f}",
            "-i", "-",
            "-i", str(args.input),
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(args.output),
        ]
        ffmpeg_proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=ffmpeg_log_file,
        )

    prev_chosen: Optional[np.ndarray] = None
    prev_edges: Optional[np.ndarray] = None
    max_preview_idx = max(preview_set) if preview_set else -1
    frame_idx = 0

    try:
        pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="Rendering", unit="frame")
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
            if args.preview_only and preview_set and frame_idx > max_preview_idx:
                break

            ok, frame_bgr = cap.read()
            if not ok:
                break

            if args.preview_only:
                need_match = (frame_idx in preview_set) or ((frame_idx + 1) in preview_set)
            else:
                need_match = True

            if need_match:
                chosen, edges = match_frame(
                    frame_bgr=frame_bgr,
                    rows=args.rows,
                    cols=args.cols,
                    bank=bank,
                    prev_chosen=prev_chosen,
                    prev_edges=prev_edges,
                    canny_low=args.canny_low,
                    canny_high=args.canny_high,
                    min_edge_pixels=args.min_edge_pixels,
                    hysteresis=args.hysteresis,
                    seam_weight=args.seam_weight,
                )
                prev_chosen = chosen
                prev_edges = edges

                if (not args.preview_only) or (frame_idx in preview_set):
                    out_frame = renderer.compose_frame(chosen, out_h, out_w)

                    if frame_idx in preview_set:
                        png_path = preview_dir / f"frame_{frame_idx:05d}.png"
                        cv2.imwrite(str(png_path), out_frame)

                    if ffmpeg_proc is not None and ffmpeg_proc.stdin is not None:
                        ffmpeg_proc.stdin.write(out_frame.tobytes())
            else:
                prev_chosen = None
                prev_edges = None

            frame_idx += 1
            pbar.update(1)
        pbar.close()
    finally:
        cap.release()
        if ffmpeg_proc is not None:
            if ffmpeg_proc.stdin is not None:
                ffmpeg_proc.stdin.close()
            ret = ffmpeg_proc.wait()
            if ffmpeg_log_file is not None:
                ffmpeg_log_file.close()
            if ret != 0:
                err_txt = ffmpeg_log_path.read_text(encoding="utf-8", errors="replace") if ffmpeg_log_path else ""
                print(f"ffmpeg failed with exit code {ret}:\n{err_txt}", file=sys.stderr)
                return ret
            if ffmpeg_log_path is not None and ffmpeg_log_path.exists():
                ffmpeg_log_path.unlink()

    print(f"Done. Processed {frame_idx} frames. Unique cached chart tiles: {len(renderer.cache)}")
    if not args.preview_only:
        print(f"Saved video: {args.output}")
    if preview_set:
        print(f"Saved preview PNGs in: {preview_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
