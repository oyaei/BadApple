"""Stage 3: Capture real PC Web Google Maps screenshots and verify red-pin distribution."""

from __future__ import annotations

import io
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import Locator, Page, sync_playwright

from config import (
    CELL_PX,
    EMPTY_MAP_COORDS,
    GRID_H,
    GRID_W,
    SIDEBAR_W,
    VIEWPORT_H,
    VIEWPORT_W,
    WINDOW_H,
    WINDOW_W,
)

CAPTCHA_PATTERNS = (
    "通常とは異なるトラフィック",
    "unusual traffic",
    "ロボットではありません",
    "i'm not a robot",
    "recaptcha",
)

CONSENT_SELECTORS = (
    'button:has-text("すべて同意")',
    'button:has-text("同意する")',
    'button:has-text("Accept all")',
    'button:has-text("I agree")',
)

SEARCH_INPUT_SELECTORS = (
    'input[name="q"]',
    "input#searchboxinput",
    'input[role="combobox"]',
)

SEARCH_BUTTON_SELECTORS = (
    'button[aria-label="検索"]',
    "button#searchbox-searchbutton",
    'button[aria-label="Search"]',
)

SIDEBAR_CLOSE_SELECTORS = (
    'button[aria-label*="サイドパネルを閉じる"]',
    'button[aria-label*="サイドパネルを折りたたむ"]',
    'button[aria-label*="Collapse side panel"]',
    'button[aria-label*="パネルを閉じる"]',
    'button[jsaction*="drawer.close"]',
    'button[aria-label*="Close side panel"]',
)

SEARCH_THIS_AREA_SELECTORS = (
    'button:has-text("このエリアを検索")',
    'button:has-text("Search this area")',
)


def compute_nav_center_for_sidebar(
    lat: float,
    lng: float,
    zoom: int,
    sidebar_w: int = SIDEBAR_W,
) -> tuple[float, float]:
    """Shift navigation center WEST by sidebar_w/2 CSS px so (lat, lng) lands at map pane center."""
    if sidebar_w == 0:
        return float(lat), float(lng)
    world_px = 256.0 * (2.0 ** zoom)
    nav_lng = float(lng) - (float(sidebar_w) * 0.5 / world_px) * 360.0
    nav_lng = ((nav_lng + 180.0) % 360.0) - 180.0
    return float(lat), nav_lng


def extract_red_pin_mask(
    rgb_image: np.ndarray | Image.Image,
    min_pixels_per_cell: int = 3,
    map_x_offset: int | None = None,
) -> np.ndarray:
    """Detect Google Maps red pins in the 960x720 map region and pool onto 32x24 grid.

    Supports both full-window captures (1448x720 with 488px left sidebar) and
    map-only captures (960x720).

    Returns:
        (GRID_H, GRID_W) float32 array in [0.0, 1.0].
    """
    if isinstance(rgb_image, Image.Image):
        arr = np.asarray(rgb_image.convert("RGB"), dtype=np.int16)
    else:
        arr = np.asarray(rgb_image, dtype=np.int16)

    h, w = arr.shape[:2]
    if map_x_offset is None:
        if w == WINDOW_W and h == WINDOW_H:
            effective_offset = SIDEBAR_W
        else:
            effective_offset = 0
    else:
        effective_offset = int(map_x_offset)

    sidebar_open = effective_offset > 0
    if effective_offset > 0 and w >= effective_offset + VIEWPORT_W:
        arr = arr[:, effective_offset : effective_offset + VIEWPORT_W, :]
    elif w != VIEWPORT_W or h != VIEWPORT_H:
        pil = Image.fromarray(arr.astype(np.uint8)).resize(
            (VIEWPORT_W, VIEWPORT_H), Image.Resampling.BILINEAR
        )
        arr = np.asarray(pil, dtype=np.int16)

    if arr.shape[:2] != (VIEWPORT_H, VIEWPORT_W):
        pil = Image.fromarray(arr.astype(np.uint8)).resize(
            (VIEWPORT_W, VIEWPORT_H), Image.Resampling.BILINEAR
        )
        arr = np.asarray(pil, dtype=np.int16)

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    red_mask = (
        (r >= 160)
        & ((r - g) >= 60)
        & ((r - b) >= 60)
        & (g <= 125)
        & (b <= 115)
        & (np.abs(g - b) <= 45)
    )

    # Mask out Google Maps UI chrome overlays inside the 960x720 map region
    if sidebar_open:
        red_mask[:60, :240] = False  # Top-left filter chips
        red_mask[615:, 880:] = False  # Bottom-right zoom / pegman
    else:
        red_mask[:78, :450] = False  # Top-left search bar & action chips
        red_mask[615:, 830:] = False  # Bottom-right zoom / layers / pegman

    red_mask[:64, 830:] = False  # Top-right sign-in / account chrome
    red_mask[615:, :110] = False  # Bottom-left layers thumbnail
    red_mask[688:, :] = False  # Bottom copyright / scale bar

    # Pool (720, 960) -> (24, 30, 32, 30) pixel counts per 30x30 cell
    cell_counts = red_mask.reshape(GRID_H, CELL_PX, GRID_W, CELL_PX).sum(axis=(1, 3))
    return (cell_counts >= min_pixels_per_cell).astype(np.float32)


def compute_pin_dice_score(observed_grid: np.ndarray, target_grid: np.ndarray) -> float:
    """Compute Symmetric Soft-Dice (Macro-F1) between observed pin mask and target frame."""
    obs = np.asarray(observed_grid, dtype=np.float32).reshape(-1)
    tgt = np.asarray(target_grid, dtype=np.float32).reshape(-1)
    d_cells = float(len(tgt))
    eps = 1e-4

    sc = float(obs.sum())
    sf = float(tgt.sum())
    m = float(np.dot(obs, tgt))

    dice1 = (2.0 * m + eps) / (sf + sc + eps)
    dice0 = (2.0 * (d_cells - sf - sc + m) + eps) / (
        (d_cells - sf) + (d_cells - sc) + eps
    )
    return 0.5 * (dice1 + dice0)


def _check_and_wait_captcha(page: Page) -> None:
    """Detect CAPTCHA / unusual traffic blocks and wait for manual user resolution."""
    while True:
        url_low = page.url.lower()
        is_blocked = "/sorry/" in url_low
        if not is_blocked:
            try:
                has_recaptcha = page.locator('iframe[src*="recaptcha"], .g-recaptcha').count() > 0
                body_text = page.locator("body").inner_text(timeout=1500).lower()
                is_blocked = has_recaptcha or any(p in body_text for p in CAPTCHA_PATTERNS)
            except Exception:
                is_blocked = False

        if not is_blocked:
            return

        print("\a")
        print("=" * 60)
        print("GoogleからCAPTCHA / 異常トラフィック確認が表示されました。")
        print("開いているブラウザ画面で手動で認証を完了したあと、Enterを押してください。")
        print("=" * 60)
        input("手動解除が完了したら Enter を押してください > ")
        time.sleep(1.5)


def _handle_consent(page: Page) -> None:
    """Dismiss Google consent screen if present."""
    for sel in CONSENT_SELECTORS:
        try:
            btn = page.locator(sel).first
            if btn.is_visible(timeout=500):
                btn.click()
                page.wait_for_load_state("domcontentloaded", timeout=5000)
                time.sleep(1.0)
                return
        except Exception:
            continue


def _find_search_input(page: Page, timeout_ms: int = 10000) -> Locator:
    """Wait for and return the visible Google Maps search input element."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        for sel in SEARCH_INPUT_SELECTORS:
            try:
                loc = page.locator(sel).first
                if loc.is_visible(timeout=200):
                    return loc
            except Exception:
                continue
        time.sleep(0.15)
    raise RuntimeError("Google Maps search input box did not become visible.")


def _collapse_sidebar(page: Page) -> bool:
    """Collapse the left search-results sidebar when collapse mode is requested."""
    for sel in SIDEBAR_CLOSE_SELECTORS:
        try:
            btn = page.locator(sel).first
            if btn.is_visible(timeout=400):
                btn.click()
                time.sleep(0.5)
                return True
        except Exception:
            continue
    return False


def _wait_for_results_or_pins(page: Page, timeout_ms: int = 8000) -> None:
    """Wait for Google Maps search response/results DOM to finish loading."""
    try:
        page.wait_for_function(
            """() => {
                const feed = document.querySelector('[role="feed"]');
                if (feed && feed.children.length > 0) return true;
                const main = document.querySelector('[role="main"]');
                if (main && main.innerText.length > 20) return true;
                const txt = document.body ? document.body.innerText : '';
                if (txt.includes('見つかりませんでした') || txt.includes('No results')) return true;
                return false;
            }""",
            timeout=timeout_ms,
        )
    except Exception:
        pass


def _dismiss_transient_tooltips(page: Page) -> None:
    """Blur active focus and park cursor on the far-left rail to avoid hover tooltips."""
    try:
        page.evaluate("() => document.activeElement?.blur?.()")
    except Exception:
        pass
    try:
        page.mouse.move(20, 680)
    except Exception:
        pass


def _navigate_and_capture(
    page: Page,
    cand: dict,
    settle_sec: float = 2.0,
    keep_sidebar: bool = True,
) -> bytes:
    """Open map center, run search via UI search box, settle, and return PNG bytes."""
    mode = cand.get("mode", "search")
    lat = float(cand["lat"])
    lng = float(cand["lng"])
    zoom = int(cand["zoom"])

    if mode == "empty_map":
        url = f"https://www.google.com/maps/@{lat:.6f},{lng:.6f},{zoom}z?hl=ja"
        page.goto(url, wait_until="domcontentloaded", timeout=30000)
        _check_and_wait_captcha(page)
        _handle_consent(page)
        if not keep_sidebar:
            _collapse_sidebar(page)
        else:
            _dismiss_transient_tooltips(page)
        time.sleep(settle_sec)
        return page.screenshot(type="png")

    query = str(cand["query"])
    nav_lat, nav_lng = compute_nav_center_for_sidebar(
        lat, lng, zoom, SIDEBAR_W if keep_sidebar else 0
    )
    anchor_url = f"https://www.google.com/maps/@{nav_lat:.6f},{nav_lng:.6f},{zoom}z?hl=ja"
    page.goto(anchor_url, wait_until="domcontentloaded", timeout=30000)
    _check_and_wait_captcha(page)
    _handle_consent(page)

    box = _find_search_input(page, timeout_ms=10000)
    time.sleep(0.8)  # Let map viewport lock onto (nav_lat, nav_lng, zoom)

    box.click(timeout=3000)
    box.fill("")
    box.fill(query)
    box.press("Enter")

    _wait_for_results_or_pins(page, timeout_ms=8000)
    _check_and_wait_captcha(page)

    if not keep_sidebar:
        if _collapse_sidebar(page):
            time.sleep(0.4)
    else:
        _dismiss_transient_tooltips(page)

    # If Google Maps shows "このエリアを検索" button without auto-refreshing, click it
    for sel in SEARCH_THIS_AREA_SELECTORS:
        try:
            btn = page.locator(sel).first
            if btn.is_visible(timeout=250):
                btn.click()
                time.sleep(0.8)
                break
        except Exception:
            continue

    time.sleep(settle_sec)
    return page.screenshot(type="png")


def _load_manifest(manifest_path: Path) -> dict:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"frames": {}}


def _save_manifest_atomic(manifest_path: Path, data: dict) -> None:
    tmp = manifest_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, manifest_path)


def capture_all_frames(
    work_dir: Path,
    max_retries: int = 3,
    accept_score: float = 0.50,
    delay_sec: float = 1.2,
    settle_sec: float = 2.0,
    headless: bool = False,
    limit: int | None = None,
    keep_sidebar: bool = True,
) -> dict:
    """Capture screenshots for all unique frames in work/matches.json with closed-loop verification."""
    matches = json.loads((work_dir / "matches.json").read_text(encoding="utf-8"))
    with np.load(work_dir / "frames.npz") as fdata:
        targets = fdata["targets"].astype(np.float32)

    captures_dir = work_dir / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "capture_manifest.json"
    manifest = _load_manifest(manifest_path)

    profile_dir = work_dir / "chrome_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)

    win_w = WINDOW_W if keep_sidebar else VIEWPORT_W
    win_h = WINDOW_H if keep_sidebar else VIEWPORT_H
    map_x_offset = SIDEBAR_W if keep_sidebar else 0

    frames_list = matches["frames"]
    total_unique = len(frames_list)
    captured_this_run = 0

    with sync_playwright() as p:
        launch_kwargs = dict(
            user_data_dir=str(profile_dir),
            headless=headless,
            viewport={"width": win_w, "height": win_h},
            device_scale_factor=1,
            locale="ja-JP",
            timezone_id="Asia/Tokyo",
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-first-run",
                "--no-default-browser-check",
            ],
        )
        try:
            context = p.chromium.launch_persistent_context(channel="chrome", **launch_kwargs)
        except Exception:
            context = p.chromium.launch_persistent_context(**launch_kwargs)

        page = context.pages[0] if context.pages else context.new_page()
        page.set_viewport_size({"width": win_w, "height": win_h})

        try:
            for item in frames_list:
                u = int(item["unique_id"])
                u_key = str(u)
                out_png = captures_dir / f"u_{u:05d}.png"

                if u_key in manifest["frames"] and out_png.exists():
                    continue

                if limit is not None and captured_this_run >= limit:
                    break

                candidates = item.get("candidates") or [
                    {
                        "mode": "empty_map",
                        "query_key": "empty",
                        "query": "",
                        "zoom": EMPTY_MAP_COORDS[2],
                        "lat": EMPTY_MAP_COORDS[0],
                        "lng": EMPTY_MAP_COORDS[1],
                        "predicted_score": 0.0,
                    }
                ]

                target_grid = targets[u]
                best_score = -1.0
                best_png: bytes | None = None
                best_cand = candidates[0]
                attempts = 0

                if candidates[0].get("mode") == "empty_map":
                    best_png = _navigate_and_capture(
                        page,
                        candidates[0],
                        settle_sec=settle_sec,
                        keep_sidebar=keep_sidebar,
                    )
                    pin_mask = extract_red_pin_mask(
                        Image.open(io.BytesIO(best_png)),
                        map_x_offset=map_x_offset,
                    )
                    best_score = compute_pin_dice_score(pin_mask, target_grid)
                    best_cand = candidates[0]
                    attempts = 1
                else:
                    for cand in candidates[:max(1, max_retries)]:
                        attempts += 1
                        png_bytes = _navigate_and_capture(
                            page,
                            cand,
                            settle_sec=settle_sec,
                            keep_sidebar=keep_sidebar,
                        )
                        img = Image.open(io.BytesIO(png_bytes))
                        pin_mask = extract_red_pin_mask(img, map_x_offset=map_x_offset)
                        actual_score = compute_pin_dice_score(pin_mask, target_grid)

                        if actual_score > best_score:
                            best_score = actual_score
                            best_png = png_bytes
                            best_cand = cand

                        threshold = max(accept_score, float(cand.get("predicted_score", 0.0)) - 0.18)
                        if actual_score >= threshold:
                            break
                        time.sleep(0.5 + random.uniform(0.0, 0.3))

                if best_png is None:
                    raise RuntimeError(f"Failed to capture frame u={u}")

                tmp_png = captures_dir / f"u_{u:05d}.tmp.png"
                tmp_png.write_bytes(best_png)
                os.replace(tmp_png, out_png)

                manifest["frames"][u_key] = {
                    "unique_id": u,
                    "png": str(out_png),
                    "mode": best_cand.get("mode", "search"),
                    "query": best_cand.get("query", ""),
                    "lat": best_cand.get("lat"),
                    "lng": best_cand.get("lng"),
                    "zoom": best_cand.get("zoom"),
                    "predicted_score": best_cand.get("predicted_score", 0.0),
                    "actual_score": round(float(best_score), 5),
                    "attempts": attempts,
                    "window_size": [win_w, win_h],
                    "keep_sidebar": keep_sidebar,
                }
                _save_manifest_atomic(manifest_path, manifest)

                captured_this_run += 1
                print(
                    f"[{len(manifest['frames'])}/{total_unique}] u={u:05d} "
                    f"q={best_cand.get('query', 'EMPTY')!r} "
                    f"@({best_cand['lat']},{best_cand['lng']},{best_cand['zoom']}z) "
                    f"pred={best_cand.get('predicted_score', 0):.3f} "
                    f"actual={best_score:.3f} (tries={attempts})"
                )

                time.sleep(delay_sec + random.uniform(0.0, 0.5))
        finally:
            context.close()

    return manifest
