"""Comprehensive verification suite for both Python and JS QArt QR engines."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import zxingcpp

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from generate_bad_apple import probe_video  # noqa: E402
from lyrics import (  # noqa: E402
    braille_size_for_version,
    frame_to_braille_art,
    get_payload,
    max_prefix_bytes_for_mode,
)
from qart_core import QArtSolver, frame_to_canvas_binary, render_qr_rgb  # noqa: E402


def assert_zxing_decode(rgb: np.ndarray, expected: str, context: str) -> None:
    results = zxingcpp.read_barcodes(rgb)
    if not results:
        raise AssertionError(f"[{context}] zxingcpp failed to detect any QR code")
    got = results[0].text
    if got != expected:
        raise AssertionError(f"[{context}] decoded {got!r} != expected {expected!r}")


def test_synthetic_matrix() -> None:
    print("1) Testing synthetic edge cases across V10-V20, all modes, both layouts...")
    total = 0
    for version in (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20):
        char_cols, char_rows = braille_size_for_version(version)
        for layout in ("fit", "full"):
            for mode in ("lyrics_aa", "lyrics", "url", "title"):
                mpb = max_prefix_bytes_for_mode(mode, version=version)
                solver = QArtSolver(version=version, layout=layout, max_prefix_bytes=mpb)
                w, h = solver.canvas_size
                aa = "\n".join("⣿" * char_cols for _ in range(char_rows))
                payload = get_payload(3780, 126.0, mode, ascii_art=aa)

                patterns = {
                    "all_black": (np.ones((h, w), dtype=np.uint8), 1),
                    "all_white": (np.zeros((h, w), dtype=np.uint8), 0),
                    "checker": (
                        ((np.arange(h)[:, None] + np.arange(w)[None, :]) % 2).astype(np.uint8),
                        1,
                    ),
                    "split": (
                        (np.arange(w)[None, :] < w // 2).repeat(h, axis=0).astype(np.uint8),
                        0,
                    ),
                }
                for name, (canvas, bpol) in patterns.items():
                    res = solver.solve(canvas, payload, border_polarity=bpol, verify_rs=True)
                    assert res.rs_valid, f"RS invalid on V{version} {layout} {mode} {name}"
                    rgb = render_qr_rgb(res.matrix, quiet_zone=4, target_size=1080)
                    assert_zxing_decode(rgb, payload, f"V{version}-{layout}-{mode}-{name}")
                    total += 1
    print(f"   PASS: {total}/{total} synthetic edge cases decoded cleanly with 0 RS errors.")


def extract_1fps_frames(video_path: Path) -> np.ndarray:
    w, h, _, _ = probe_video(video_path)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        "fps=1,format=gray",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w)


def test_real_video_sweep(video_path: Path) -> list[tuple[np.ndarray, str, int]]:
    print("2) Testing dense 1-fps sweep across full badapple.webm (V18-L)...")
    frames = extract_1fps_frames(video_path)
    print(f"   Extracted {len(frames)} 1-fps frames from {video_path.name}.")

    sample_rgbs: list[tuple[np.ndarray, str, int]] = []
    char_cols, char_rows = braille_size_for_version(18)
    for mode in ("lyrics_aa", "lyrics"):
        mpb = max_prefix_bytes_for_mode(mode, version=18)
        solver = QArtSolver(version=18, layout="fit", max_prefix_bytes=mpb)
        cw, ch = solver.canvas_size
        accs: list[float] = []
        for sec, gray in enumerate(frames):
            frame_idx = sec * 30
            aa = frame_to_braille_art(gray, char_cols, char_rows) if mode == "lyrics_aa" else ""
            payload = get_payload(frame_idx, float(sec), mode=mode, ascii_art=aa)

            assert not payload.startswith("Bad Apple!! ["), f"Unexpected prefix at t={sec}s: {payload!r}"
            lines = payload.splitlines()
            if sec == 115:
                assert lines[0] == "[ ♪ ♪ ♪ ]", f"Expected interlude at t=115s, got {lines[0]!r}"
            if sec == 126:
                assert lines[0] == "流れてく 時の中ででも", f"Expected vocal resume at t=126s (2:06), got {lines[0]!r}"
            if mode == "lyrics_aa":
                assert len(lines) == 1 + char_rows, f"Expected {1 + char_rows} lines, got {len(lines)}"
                for ln in lines[1:]:
                    assert len(ln) == char_cols, f"Braille width mismatch at t={sec}s: {len(ln)}"
                    assert all(0x2800 <= ord(ch) <= 0x28FF for ch in ln), f"Non-braille char at t={sec}s"

            canvas_bin, bpol = frame_to_canvas_binary(gray, (cw, ch))
            res = solver.solve(canvas_bin, payload, border_polarity=bpol, verify_rs=True)
            assert res.rs_valid, f"RS invalid at t={sec}s ({mode})"
            rgb = render_qr_rgb(res.matrix, quiet_zone=4, target_size=1080)
            assert_zxing_decode(rgb, payload, f"video-V18-{mode}-t={sec}s")
            accs.append(res.canvas_accuracy)
            if mode == "lyrics_aa" and sec % 11 == 0:
                sample_rgbs.append((rgb, payload, sec))
        print(
            f"   PASS ({mode}): {len(frames)}/{len(frames)} decoded 100%, "
            f"avg canvas match={100.0 * sum(accs) / len(accs):.2f}%"
        )
    return sample_rgbs


def test_camera_robustness(samples: list[tuple[np.ndarray, str, int]]) -> None:
    print(f"3) Testing camera robustness (blur + tilt + reduced contrast) on {len(samples)} frames...")
    for rgb, payload, sec in samples:
        pil_img = Image.fromarray(rgb, mode="RGB")

        blurred = np.asarray(pil_img.filter(ImageFilter.GaussianBlur(radius=1.0)))
        assert_zxing_decode(blurred, payload, f"blur-t={sec}s")

        for angle in (2.5, -2.5):
            rot = np.asarray(
                pil_img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(255, 255, 255))
            )
            assert_zxing_decode(rot, payload, f"rot{angle}-t={sec}s")

        low_c = np.asarray(ImageEnhance.Contrast(pil_img).enhance(0.55))
        assert_zxing_decode(low_c, payload, f"lowcontrast-t={sec}s")

    print(f"   PASS: All {len(samples) * 4} degraded camera-simulation renders decoded cleanly.")


def test_js_engine_crosscheck(video_path: Path) -> None:
    print("4) Cross-checking Node.js qr_art.js + lyrics.js against Python zxingcpp...")
    frames = extract_1fps_frames(video_path)
    cases = []
    for version in (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20):
        char_cols, char_rows = braille_size_for_version(version)
        for mode in ("lyrics_aa", "lyrics", "url", "title"):
            mpb = max_prefix_bytes_for_mode(mode, version=version)
            solver = QArtSolver(version=version, layout="fit", max_prefix_bytes=mpb)
            cw, ch = solver.canvas_size
            for idx_name, sec in (("black", 0), ("reimu", 5), ("interlude", 115), ("resume_206", 126)):
                gray = frames[min(sec, len(frames) - 1)]
                canvas_bin, bpol = frame_to_canvas_binary(gray, (cw, ch))
                aa = frame_to_braille_art(gray, char_cols, char_rows) if mode == "lyrics_aa" else ""
                cases.append(
                    {
                        "name": f"V{version}-{mode}-{idx_name}",
                        "version": version,
                        "layout": "fit",
                        "mode": mode,
                        "maxPrefix": mpb,
                        "frameIdx": sec * 30,
                        "timeSec": float(sec),
                        "borderPol": bpol,
                        "asciiArt": aa,
                        "canvas": canvas_bin.ravel().tolist(),
                    }
                )

    js_script = r"""
const fs = require('fs');
const { QArtSolver } = require('./QR/qr_art.js');
const { getPayload } = require('./QR/lyrics.js');
const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
const solverCache = new Map();
const outputs = [];
for (const c of cases) {
  const key = `${c.version}:${c.layout}:${c.maxPrefix}`;
  let solver = solverCache.get(key);
  if (!solver) {
    solver = new QArtSolver(c.version, c.layout, c.maxPrefix);
    solverCache.set(key, solver);
  }
  const payload = getPayload(c.frameIdx, c.timeSec, c.mode, c.asciiArt);
  const res = solver.solve(new Uint8Array(c.canvas), payload, c.borderPol, true);
  if (!res.rsValid) throw new Error('JS RS invalid: ' + c.name);
  outputs.push({
    name: c.name,
    n: res.n,
    payload: res.payload,
    matrix: Array.from(res.matrix),
  });
}
process.stdout.write(JSON.stringify(outputs));
"""
    proc = subprocess.run(
        ["node", "-e", js_script],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        cwd=str(_REPO_ROOT),
        check=True,
    )
    js_results = json.loads(proc.stdout)
    for item in js_results:
        n = item["n"]
        mat = np.array(item["matrix"], dtype=np.uint8).reshape((n, n))
        rgb = render_qr_rgb(mat, quiet_zone=4, target_size=1080)
        assert_zxing_decode(rgb, item["payload"], f"JS-{item['name']}")
    print(f"   PASS: {len(js_results)}/{len(js_results)} JS-generated QR codes decoded by zxingcpp.")


def main() -> None:
    video_path = _REPO_ROOT / "badapple.webm"
    test_synthetic_matrix()
    samples = test_real_video_sweep(video_path)
    test_camera_robustness(samples)
    test_js_engine_crosscheck(video_path)
    print("\nALL VERIFICATION CHECKS PASSED (100% camera-scannable, 0 RS errors).")


if __name__ == "__main__":
    main()
