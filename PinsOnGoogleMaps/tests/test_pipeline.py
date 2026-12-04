"""Unit tests for PinsOnGoogleMaps."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import torch

from config import DEFAULT_VIDEO_PATH, GRID_H, GRID_W, SIDEBAR_W, VIEWPORT_H, VIEWPORT_W, WINDOW_H, WINDOW_W
from frames import binarize_frames, deduplicate_frames, prepare_frames
from gmaps_capture import compute_nav_center_for_sidebar, compute_pin_dice_score, extract_red_pin_mask
from spatial_search import (
    _score_block_and_update,
    center_latlon_to_window_origin,
    latlon_to_world_px,
    window_to_center_latlon,
    world_px_to_latlon,
)


class TestMercator(unittest.TestCase):
    def test_round_trip(self) -> None:
        for zoom in (10, 12, 14, 16):
            lat, lng = 35.681236, 139.767125  # Tokyo Station
            px, py = latlon_to_world_px(lat, lng, zoom)
            lat2, lng2 = world_px_to_latlon(px, py, zoom)
            self.assertAlmostEqual(lat, lat2, places=6)
            self.assertAlmostEqual(lng, lng2, places=6)

    def test_window_center_round_trip(self) -> None:
        wx, wy = 1234, 567
        lat, lng = window_to_center_latlon(wx, wy, zoom=13)
        wx2, wy2 = center_latlon_to_window_origin(lat, lng, zoom=13)
        self.assertEqual((wx, wy), (wx2, wy2))

    def test_compute_nav_center_for_sidebar(self) -> None:
        lat, lng, zoom = 35.681236, 139.767125, 13
        self.assertEqual(compute_nav_center_for_sidebar(lat, lng, zoom, sidebar_w=0), (lat, lng))
        nav_lat, nav_lng = compute_nav_center_for_sidebar(lat, lng, zoom, sidebar_w=SIDEBAR_W)
        self.assertEqual(nav_lat, lat)
        nav_px, _ = latlon_to_world_px(nav_lat, nav_lng, zoom)
        tgt_px, _ = latlon_to_world_px(lat, lng, zoom)
        # Target point sits at x = SIDEBAR_W + VIEWPORT_W/2 when window center is at x = WINDOW_W/2
        self.assertAlmostEqual(tgt_px - nav_px, SIDEBAR_W * 0.5, places=4)


class TestScoringAndRedPinDetector(unittest.TestCase):
    def test_symmetric_dice(self) -> None:
        rng = np.random.default_rng(42)
        a = (rng.random((GRID_H, GRID_W)) > 0.5).astype(np.float32)
        self.assertAlmostEqual(compute_pin_dice_score(a, a), 1.0, places=5)
        self.assertLess(compute_pin_dice_score(a, 1.0 - a), 0.1)

        sparse = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        sparse[5:8, 10:13] = 1.0
        self.assertAlmostEqual(compute_pin_dice_score(sparse, sparse), 1.0, places=5)
        self.assertLess(compute_pin_dice_score(np.zeros_like(sparse), sparse), 0.55)

    def test_torch_block_scorer_prefers_exact_match(self) -> None:
        target = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        target[4:18, 8:24] = 1.0
        other = np.zeros((GRID_H, GRID_W), dtype=np.float32)
        other[0:4, 0:4] = 1.0

        patches = np.stack([other.reshape(-1), target.reshape(-1)], axis=0)
        targets_t = torch.from_numpy(target.reshape(1, -1))
        target_sums_t = targets_t.sum(dim=1, keepdim=True)
        dense_mask_t = torch.zeros((1, 1), dtype=torch.bool)
        pools: list[list[dict]] = [[]]

        _score_block_and_update(
            patches_np=patches,
            win_xs=np.array([100, 200]),
            win_ys=np.array([100, 200]),
            poi_counts_np=np.array([20, 80]),
            query_key="park",
            query_str="公園",
            zoom=13,
            targets_t=targets_t,
            target_sums_t=target_sums_t,
            dense_frame_mask_t=dense_mask_t,
            max_pois=600,
            device=torch.device("cpu"),
            dtype=torch.float32,
            frame_pools=pools,
            pool_limit=5,
        )
        self.assertEqual(pools[0][0]["wx"], 200)
        self.assertGreater(pools[0][0]["predicted_score"], 0.99)

    def test_red_pin_detector_accepts_red_and_rejects_noise(self) -> None:
        img = np.full((VIEWPORT_H, VIEWPORT_W, 3), 240, dtype=np.uint8)
        # Ocean blue block
        img[300:400, 300:400] = (170, 218, 255)
        # Yellow/orange road/restaurant icon
        img[200:220, 200:220] = (242, 153, 0)
        # Pink/magenta icon
        img[250:270, 250:270] = (233, 30, 99)
        # Red inside top-left UI search box (must be masked out)
        img[20:40, 20:40] = (234, 67, 53)
        # Real Google Maps red pin inside cell (row=10, col=20) -> y in [300..330), x in [600..630)
        img[305:317, 608:620] = (234, 67, 53)
        # Real dark-red pin inside cell (row=15, col=10) -> y in [450..480), x in [300..330)
        img[456:466, 310:320] = (197, 34, 31)

        mask = extract_red_pin_mask(img)
        self.assertEqual(mask.shape, (GRID_H, GRID_W))
        self.assertEqual(mask[10, 20], 1.0)
        self.assertEqual(mask[15, 10], 1.0)
        self.assertEqual(mask[0, 0], 0.0)  # UI chrome masked
        self.assertEqual(float(mask.sum()), 2.0)

    def test_red_pin_detector_full_window_with_sidebar(self) -> None:
        img = np.full((WINDOW_H, WINDOW_W, 3), 240, dtype=np.uint8)
        # Red pixels inside left sidebar (x < SIDEBAR_W) must be ignored
        img[100:200, 100:300] = (234, 67, 53)
        # Real red pin inside right map canvas at cell (row=8, col=16) -> x = SIDEBAR_W + 16*30 + 10
        x_pin = SIDEBAR_W + 16 * 30 + 10
        y_pin = 8 * 30 + 10
        img[y_pin : y_pin + 10, x_pin : x_pin + 10] = (234, 67, 53)

        mask = extract_red_pin_mask(img)
        self.assertEqual(mask.shape, (GRID_H, GRID_W))
        self.assertEqual(mask[8, 16], 1.0)
        self.assertEqual(float(mask.sum()), 1.0)


class TestFrameExtraction(unittest.TestCase):
    def test_binarize_and_dedup(self) -> None:
        g1 = np.zeros((4, GRID_H, GRID_W), dtype=np.uint8)
        g1[1] = 255
        g1[2] = 255
        g1[3, 5:15, 5:15] = 255
        b = binarize_frames(g1, polarity="white")
        u, f2u, fills = deduplicate_frames(b, dedup_threshold=0.005)
        self.assertEqual(len(u), 3)
        self.assertEqual(f2u[1], f2u[2])
        self.assertLess(fills[f2u[0]], 0.01)
        self.assertGreater(fills[f2u[1]], 0.99)

    def test_extract_real_video_slice(self) -> None:
        if not DEFAULT_VIDEO_PATH.exists():
            self.skipTest("badapple.webm not found")
        with tempfile.TemporaryDirectory() as tmp:
            meta = prepare_frames(
                video_path=DEFAULT_VIDEO_PATH,
                work_dir=Path(tmp),
                fps=5.0,
                polarity="white",
                start_sec=44.0,
                duration=2.0,
            )
            self.assertEqual(meta["total_frames"], 10)
            self.assertGreater(meta["unique_frames"], 0)
            self.assertLessEqual(meta["unique_frames"], 10)


if __name__ == "__main__":
    unittest.main()
