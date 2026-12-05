"""Generate a Bad Apple!! video where every frame is a camera-scannable QArt QR code."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# Allow running either as `python QR/generate_bad_apple.py` or `python -m QR.generate_bad_apple`
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from lyrics import (  # noqa: E402
    braille_size_for_version,
    frame_to_braille_art,
    get_payload,
    max_prefix_bytes_for_mode,
)
from qart_core import QArtSolver, frame_to_canvas_binary, render_qr_rgb  # noqa: E402


def probe_video(input_path: Path) -> tuple[int, int, float, float]:
    """Return (width, height, fps, duration_sec) via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate:format=duration",
        "-of",
        "json",
        str(input_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    stream = info["streams"][0]
    w = int(stream["width"])
    h = int(stream["height"])
    num, den = stream["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    duration = float(info.get("format", {}).get("duration", 0.0) or 0.0)
    return w, h, fps, duration


def parse_args() -> argparse.Namespace:
    default_input = _REPO_ROOT / "badapple.webm"
    default_output = _THIS_DIR / "bad_apple_qr.mp4"

    p = argparse.ArgumentParser(
        description="Render Bad Apple!! as camera-scannable QArt QR codes (1 QR per frame)."
    )
    p.add_argument("--input", type=Path, default=default_input, help="Input video path")
    p.add_argument("--output", type=Path, default=default_output, help="Output MP4 path")
    p.add_argument(
        "--version",
        type=int,
        default=18,
        choices=[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        help="QR version (EC Level L)",
    )
    p.add_argument(
        "--mode",
        type=str,
        default="lyrics_aa",
        choices=["lyrics_aa", "lyrics", "url", "title"],
        help="QR payload mode",
    )
    p.add_argument("--layout", type=str, default="fit", choices=["fit", "full"], help="Canvas box layout")
    p.add_argument("--size", type=int, default=1080, help="Output square resolution in px (must be even)")
    p.add_argument("--quiet-zone", type=int, default=4, help="White quiet zone around QR in modules")
    p.add_argument("--threshold", type=int, default=128, help="Grayscale binarization threshold (0-255)")
    p.add_argument("--invert", action="store_true", help="Invert dark/light inside the Bad Apple canvas")
    p.add_argument("--fps", type=float, default=0.0, help="Override output FPS (0 = inherit input FPS)")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = all frames)")
    p.add_argument("--preview-frames", type=str, default="", help="Comma-separated frame indices to save as PNG")
    p.add_argument("--preview-dir", type=Path, default=None, help="Directory for preview PNGs")
    p.add_argument("--preview-only", action="store_true", help="Save preview PNGs only without encoding MP4")
    p.add_argument("--verify-every", type=int, default=0, help="Verify QR decode via zxingcpp every N frames")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.size % 2 != 0:
        raise ValueError("--size must be even for H.264 yuv420p encoding")
    if not args.input.exists():
        raise FileNotFoundError(f"Input video not found: {args.input}")

    src_w, src_h, src_fps, duration = probe_video(args.input)
    out_fps = args.fps if args.fps > 0 else src_fps
    est_total = int(round(duration * out_fps)) if duration > 0 else 0
    if args.max_frames > 0:
        est_total = min(est_total, args.max_frames) if est_total else args.max_frames

    preview_set: set[int] = set()
    if args.preview_frames.strip():
        preview_set = {int(x.strip()) for x in args.preview_frames.split(",") if x.strip()}
    preview_dir = args.preview_dir or (args.output.parent / "preview")
    if preview_set:
        preview_dir.mkdir(parents=True, exist_ok=True)

    max_prefix = max_prefix_bytes_for_mode(args.mode, version=args.version)
    aa_cols, aa_rows = braille_size_for_version(args.version)
    solver = QArtSolver(version=args.version, layout=args.layout, max_prefix_bytes=max_prefix)
    cw, ch = solver.canvas_size
    print(
        f"QArtSolver V{args.version}-L ({solver.n}x{solver.n}), layout={args.layout}, "
        f"canvas={cw}x{ch}, controlled={solver.controlled_in_box}/{solver.total_nonfunc_in_box} "
        f"({100.0 * solver.controlled_in_box / solver.total_nonfunc_in_box:.1f}%), mode={args.mode}"
    )

    zxing_mod = None
    if args.verify_every > 0:
        import zxingcpp  # noqa: PLC0415

        zxing_mod = zxingcpp

    # Decode source frames at native resolution (or exact FPS) via ffmpeg raw gray pipe
    vf_filters = []
    if args.fps > 0:
        vf_filters.append(f"fps={args.fps}")
    vf_filters.append("format=gray")

    dec_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(args.input),
        "-vf",
        ",".join(vf_filters),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]

    enc_proc: subprocess.Popen[bytes] | None = None
    if not args.preview_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        enc_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{args.size}x{args.size}",
            "-r",
            f"{out_fps:.6f}",
            "-i",
            "pipe:0",
            "-i",
            str(args.input),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(args.output),
        ]
        enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    assert dec_proc.stdout is not None

    frame_bytes = src_w * src_h
    frame_idx = 0
    max_needed_preview = max(preview_set) if (args.preview_only and preview_set) else -1
    acc_sum = 0.0
    verified_count = 0
    verified_ok = 0

    pbar = tqdm(total=est_total or None, unit="frame", desc="Generating QR frames")
    try:
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
            if args.preview_only and preview_set and frame_idx > max_needed_preview:
                break

            raw = dec_proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break

            need_render = (not args.preview_only) or (frame_idx in preview_set)
            if need_render:
                gray = np.frombuffer(raw, dtype=np.uint8).reshape((src_h, src_w))
                canvas_bin, border_pol = frame_to_canvas_binary(
                    gray, (cw, ch), threshold=args.threshold, invert=args.invert
                )
                time_sec = frame_idx / out_fps
                ascii_art = (
                    frame_to_braille_art(
                        gray, aa_cols, aa_rows, threshold=args.threshold, invert=args.invert
                    )
                    if args.mode == "lyrics_aa"
                    else ""
                )
                payload = get_payload(frame_idx, time_sec, mode=args.mode, ascii_art=ascii_art)
                res = solver.solve(canvas_bin, payload, border_polarity=border_pol)
                acc_sum += res.canvas_accuracy

                rgb = render_qr_rgb(res.matrix, quiet_zone=args.quiet_zone, target_size=args.size)

                if zxing_mod is not None and (frame_idx % args.verify_every == 0):
                    verified_count += 1
                    decoded = zxing_mod.read_barcodes(rgb)
                    if decoded and decoded[0].text == payload:
                        verified_ok += 1
                    else:
                        got = decoded[0].text if decoded else None
                        raise RuntimeError(
                            f"QR verification failed at frame {frame_idx}: expected {payload!r}, got {got!r}"
                        )

                if frame_idx in preview_set:
                    out_png = preview_dir / f"frame_{frame_idx:05d}.png"
                    Image.fromarray(rgb, mode="RGB").save(out_png)

                if enc_proc is not None and enc_proc.stdin is not None:
                    enc_proc.stdin.write(rgb.tobytes())

            frame_idx += 1
            pbar.update(1)
    finally:
        pbar.close()
        dec_proc.stdout.close()
        dec_proc.terminate()
        dec_proc.wait()
        if enc_proc is not None:
            if enc_proc.stdin is not None:
                enc_proc.stdin.close()
            ret = enc_proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg encoder exited with code {ret}")

    rendered_frames = len(preview_set) if args.preview_only else frame_idx
    if rendered_frames > 0:
        print(f"Done! Rendered {rendered_frames} frames, avg canvas match: {100.0 * acc_sum / rendered_frames:.2f}%")
    if verified_count > 0:
        print(f"Inline zxingcpp verification: {verified_ok}/{verified_count} passed.")
    if not args.preview_only:
        print(f"Saved video: {args.output}")
    elif preview_set:
        print(f"Saved preview PNGs in: {preview_dir}")


if __name__ == "__main__":
    main()
