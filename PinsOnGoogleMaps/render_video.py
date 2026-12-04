"""Stage 4: Stitch captured frames into MP4 and generate fast offline previews."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import CELL_PX, VIEWPORT_H, VIEWPORT_W
from spatial_search import latlon_to_world_px


def _build_concat_file(
    frame_paths: list[Path],
    concat_path: Path,
    fps: float,
) -> None:
    """Write an ffmpeg concat demuxer manifest using forward slashes."""
    if not frame_paths:
        raise ValueError("No frames provided for video rendering.")
    dur = 1.0 / float(fps)
    lines: list[str] = []
    for p in frame_paths:
        posix_p = p.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{posix_p}'")
        lines.append(f"duration {dur:.6f}")
    # Concat demuxer requires repeating the final file entry without duration
    last_p = frame_paths[-1].resolve().as_posix().replace("'", "'\\''")
    lines.append(f"file '{last_p}'")
    concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_ffmpeg_stitch(
    concat_path: Path,
    audio_video_path: Path,
    output_path: Path,
    fps: float,
    start_sec: float | None = None,
    duration: float | None = None,
    side_by_side: bool = False,
) -> Path:
    """Invoke ffmpeg to encode H.264 MP4 muxed with Bad Apple audio."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_path)]

    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.6f}"])
    if duration is not None and duration > 0:
        cmd.extend(["-t", f"{duration:.6f}"])
    cmd.extend(["-i", str(audio_video_path)])

    if side_by_side:
        filter_complex = (
            f"[1:v]fps={fps},scale={VIEWPORT_W}:{VIEWPORT_H}:flags=bicubic,setsar=1[orig];"
            f"[0:v]setsar=1[maps];"
            f"[orig][maps]hstack=inputs=2[vout]"
        )
        cmd.extend(["-filter_complex", filter_complex, "-map", "[vout]", "-map", "1:a:0"])
    else:
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-r",
            f"{fps}",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_path),
        ]
    )

    subprocess.run(cmd, check=True)
    return output_path


def render_final_video(
    work_dir: Path,
    output_path: Path | None = None,
    video_path: Path | None = None,
    side_by_side: bool = False,
) -> Path:
    """Stitch real Google Maps captures into the final Bad Apple MP4 video."""
    meta = json.loads((work_dir / "frames_meta.json").read_text(encoding="utf-8"))
    manifest = json.loads((work_dir / "capture_manifest.json").read_text(encoding="utf-8"))

    with np.load(work_dir / "frames.npz") as fdata:
        frame_to_unique = fdata["frame_to_unique"]

    frames_map = manifest["frames"]
    missing = [int(u) for u in np.unique(frame_to_unique) if str(int(u)) not in frames_map]
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} captured frames (first few: {missing[:5]}). "
            "Run 'capture' until all unique frames are captured."
        )

    timeline_paths: list[Path] = []
    for u in frame_to_unique.tolist():
        png_path = Path(frames_map[str(int(u))]["png"])
        if not png_path.exists():
            raise FileNotFoundError(f"Captured frame missing on disk: {png_path}")
        timeline_paths.append(png_path)

    fps = float(meta["fps"])
    src_video = Path(video_path) if video_path is not None else Path(meta["video_path"])
    out_file = output_path or (work_dir / ("badapple_gmaps_sbs.mp4" if side_by_side else "badapple_gmaps.mp4"))

    concat_path = work_dir / "concat_list.txt"
    _build_concat_file(timeline_paths, concat_path, fps=fps)

    return _run_ffmpeg_stitch(
        concat_path=concat_path,
        audio_video_path=src_video,
        output_path=out_file,
        fps=fps,
        start_sec=meta.get("start_sec"),
        duration=meta.get("duration"),
        side_by_side=side_by_side,
    )


def _draw_pin(draw: ImageDraw.ImageDraw, cx: float, cy: float) -> None:
    """Draw a Google-Maps-style red teardrop pin at pixel coordinate (cx, cy)."""
    r = 6.0
    tip_y = cy
    head_y = cy - 11.0
    # Triangle pointer
    draw.polygon(
        [(cx - r * 0.78, head_y + 2.0), (cx + r * 0.78, head_y + 2.0), (cx, tip_y)],
        fill=(234, 67, 53),
        outline=(179, 20, 18),
    )
    # Round head
    draw.ellipse(
        [cx - r, head_y - r, cx + r, head_y + r],
        fill=(234, 67, 53),
        outline=(179, 20, 18),
        width=1,
    )
    # White center dot
    draw.ellipse(
        [cx - 2.0, head_y - 2.0, cx + 2.0, head_y + 2.0],
        fill=(255, 255, 255),
    )


def _load_ui_font(size: int = 16) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "C:/Windows/Fonts/meiryo.ttc",
        "C:/Windows/Fonts/msgothic.ttc",
        "C:/Windows/Fonts/arial.ttf",
    ):
        p = Path(candidate)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_simulated_preview(
    work_dir: Path,
    pois_npz_path: Path,
    output_path: Path | None = None,
    video_path: Path | None = None,
    side_by_side: bool = True,
) -> Path:
    """Render a fast offline preview MP4 from matches.json + OSM POIs."""
    meta = json.loads((work_dir / "frames_meta.json").read_text(encoding="utf-8"))
    matches = json.loads((work_dir / "matches.json").read_text(encoding="utf-8"))
    with np.load(work_dir / "frames.npz") as fdata:
        frame_to_unique = fdata["frame_to_unique"]

    with np.load(pois_npz_path) as pdata:
        pois_by_key = {k: pdata[k] for k in pdata.files}

    sim_dir = work_dir / "sim_captures"
    sim_dir.mkdir(parents=True, exist_ok=True)
    font = _load_ui_font(16)

    # Pre-project POIs lazily by (query_key, zoom)
    projected_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    unique_paths: dict[int, Path] = {}

    for item in matches["frames"]:
        u = int(item["unique_id"])
        out_png = sim_dir / f"u_{u:05d}.png"
        unique_paths[u] = out_png

        cands = item.get("candidates") or []
        cand = cands[0] if cands else {"mode": "empty_map", "query": "", "lat": 31.5, "lng": 142.5, "zoom": 10, "predicted_score": 0.0}

        is_ocean = cand.get("mode") == "empty_map"
        bg = (170, 218, 255) if is_ocean else (240, 239, 233)
        img = Image.new("RGB", (VIEWPORT_W, VIEWPORT_H), bg)
        draw = ImageDraw.Draw(img)

        # Subtle map grid lines
        grid_col = (155, 205, 245) if is_ocean else (225, 224, 217)
        for gx in range(0, VIEWPORT_W, 60):
            draw.line([(gx, 0), (gx, VIEWPORT_H)], fill=grid_col, width=1)
        for gy in range(0, VIEWPORT_H, 60):
            draw.line([(0, gy), (VIEWPORT_W, gy)], fill=grid_col, width=1)

        if not is_ocean:
            q_key = cand["query_key"]
            zoom = int(cand["zoom"])
            coords = pois_by_key.get(q_key)
            if coords is not None and len(coords) > 0:
                ck = (q_key, zoom)
                if ck not in projected_cache:
                    projected_cache[ck] = latlon_to_world_px(coords[:, 0], coords[:, 1], zoom)
                px_all, py_all = projected_cache[ck]
                x0 = float(cand["wx"]) * CELL_PX
                y0 = float(cand["wy"]) * CELL_PX
                in_vp = (
                    (px_all >= x0)
                    & (px_all < x0 + VIEWPORT_W)
                    & (py_all >= y0)
                    & (py_all < y0 + VIEWPORT_H)
                )
                vx = px_all[in_vp] - x0
                vy = py_all[in_vp] - y0
                # Cap rendering at 800 pins per frame for crisp speed
                if len(vx) > 800:
                    step = max(1, len(vx) // 800)
                    vx = vx[::step]
                    vy = vy[::step]
                for x_p, y_p in zip(vx.tolist(), vy.tolist()):
                    _draw_pin(draw, x_p, y_p)

        # Top-left mock Google Maps search pill
        label = (
            f"{cand.get('query') or '太平洋 (Empty)'}  |  "
            f"{cand['lat']:.4f}, {cand['lng']:.4f} (z{cand['zoom']})  "
            f"[{cand.get('predicted_score', 0.0):.2f}]"
        )
        draw.rounded_rectangle([14, 14, 430, 52], radius=18, fill=(255, 255, 255), outline=(210, 210, 210))
        draw.text((28, 23), label, fill=(45, 45, 45), font=font)
        img.save(out_png)

    timeline_paths = [unique_paths[int(u)] for u in frame_to_unique.tolist()]
    fps = float(meta["fps"])
    src_video = Path(video_path) if video_path is not None else Path(meta["video_path"])
    out_file = output_path or (work_dir / "preview.mp4")

    concat_path = work_dir / "preview_concat.txt"
    _build_concat_file(timeline_paths, concat_path, fps=fps)

    return _run_ffmpeg_stitch(
        concat_path=concat_path,
        audio_video_path=src_video,
        output_path=out_file,
        fps=fps,
        start_sec=meta.get("start_sec"),
        duration=meta.get("duration"),
        side_by_side=side_by_side,
    )
