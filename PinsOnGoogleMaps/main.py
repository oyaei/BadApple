"""Unified CLI for generating Bad Apple!! from real PC Web Google Maps pin distributions."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from pathlib import Path

from config import (
    DEFAULT_DATA_DIR,
    DEFAULT_DEDUP_THRESHOLD,
    DEFAULT_FPS,
    DEFAULT_POLARITY,
    DEFAULT_VIDEO_PATH,
    DEFAULT_WORK_DIR,
    DEFAULT_ZOOMS,
    REGIONS,
)
from frames import prepare_frames
from gmaps_capture import capture_all_frames
from osm_data import prepare_osm_pois
from render_video import render_final_video, render_simulated_preview
from spatial_search import search_best_locations


def _parse_zooms(raw: str) -> list[int]:
    return [int(z.strip()) for z in raw.split(",") if z.strip()]


def _resolve_pois_npz(args: argparse.Namespace) -> Path:
    data_dir = Path(args.data_dir)
    if args.pbf is not None:
        stem = Path(args.pbf).stem.replace(".osm", "")
    else:
        stem = args.region
    return data_dir / f"{stem}_pois.npz"


def _add_common_io_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="Working directory")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="OSM PBF/POI cache directory")
    p.add_argument("--video", type=Path, default=DEFAULT_VIDEO_PATH, help="Path to badapple.webm")


def _add_frame_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--fps", type=float, default=DEFAULT_FPS, help="Target frame rate (default: 10)")
    p.add_argument(
        "--polarity",
        choices=("white", "black"),
        default=DEFAULT_POLARITY,
        help="Place pins on white or black regions of Bad Apple (default: white)",
    )
    p.add_argument("--start-sec", type=float, default=None, help="Optional start timestamp (seconds)")
    p.add_argument("--duration", type=float, default=None, help="Optional duration slice (seconds)")
    p.add_argument(
        "--dedup-threshold",
        type=float,
        default=DEFAULT_DEDUP_THRESHOLD,
        help="Hamming distance threshold for global frame deduplication (default: 0.005)",
    )


def _add_osm_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--region",
        choices=tuple(REGIONS.keys()),
        default="japan",
        help="Geofabrik Japan region preset (default: japan)",
    )
    p.add_argument("--pbf", type=Path, default=None, help="Optional custom .osm.pbf path")
    p.add_argument("--force-download", action="store_true", help="Re-download PBF even if cached")
    p.add_argument("--force-extract", action="store_true", help="Re-extract POIs even if cached")


def _add_search_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--zooms",
        type=str,
        default=",".join(str(z) for z in DEFAULT_ZOOMS),
        help="Comma-separated Google Maps zoom levels (default: 11,12,13,14,15)",
    )
    p.add_argument("--top-k", type=int, default=10, help="Top-K diverse candidates per unique frame")
    p.add_argument("--min-pois", type=int, default=6, help="Minimum POI count in window")
    p.add_argument("--max-pois", type=int, default=600, help="Maximum POI count for normal frames")
    p.add_argument("--no-gpu", action="store_true", help="Disable CUDA and run search on CPU")


def _add_capture_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-retries", type=int, default=3, help="Max Top-K candidates to try per frame")
    p.add_argument("--accept-score", type=float, default=0.50, help="Minimum Dice score to accept early")
    p.add_argument("--delay", type=float, default=1.2, help="Base delay (seconds) between captures")
    p.add_argument("--settle-sec", type=float, default=2.0, help="Map render settle time (seconds)")
    p.add_argument("--headless", action="store_true", help="Run Chrome headless (not recommended)")
    p.add_argument("--limit", type=int, default=None, help="Capture at most N new frames in this run")
    p.add_argument(
        "--collapse-sidebar",
        action="store_true",
        help="Collapse left sidebar after UI search (960x720 map-only instead of 1448x720 UI+map)",
    )


def _add_render_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--output", type=Path, default=None, help="Output MP4 path")
    p.add_argument("--side-by-side", action="store_true", help="Render Original | Google Maps side-by-side")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="PinsOnGoogleMaps",
        description="Render Bad Apple!! MV using real PC Web Google Maps search pin distributions.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # all
    p_all = sub.add_parser("all", help="Run full pipeline end-to-end")
    _add_common_io_args(p_all)
    _add_frame_args(p_all)
    _add_osm_args(p_all)
    _add_search_args(p_all)
    _add_capture_args(p_all)
    _add_render_args(p_all)
    p_all.add_argument("--skip-preview", action="store_true", help="Skip simulated preview generation")

    # prepare-frames
    p_frames = sub.add_parser("prepare-frames", help="Stage 1: extract & deduplicate video frames")
    _add_common_io_args(p_frames)
    _add_frame_args(p_frames)

    # fetch-osm
    p_osm = sub.add_parser("fetch-osm", help="Stage 2a: download Geofabrik PBF & extract POIs")
    _add_common_io_args(p_osm)
    _add_osm_args(p_osm)

    # search
    p_search = sub.add_parser("search", help="Stage 2b: GPU sliding-window search for frame matches")
    _add_common_io_args(p_search)
    _add_osm_args(p_search)
    _add_search_args(p_search)

    # preview
    p_preview = sub.add_parser("preview", help="Render fast offline simulated preview MP4")
    _add_common_io_args(p_preview)
    _add_osm_args(p_preview)
    _add_render_args(p_preview)

    # capture
    p_cap = sub.add_parser("capture", help="Stage 3: capture real Google Maps screenshots")
    _add_common_io_args(p_cap)
    _add_capture_args(p_cap)

    # render
    p_ren = sub.add_parser("render", help="Stage 4: stitch captured screenshots into MP4")
    _add_common_io_args(p_ren)
    _add_render_args(p_ren)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    work_dir = Path(args.work_dir)
    data_dir = Path(args.data_dir)

    if args.command in ("prepare-frames", "all"):
        meta = prepare_frames(
            video_path=Path(args.video),
            work_dir=work_dir,
            fps=args.fps,
            polarity=args.polarity,
            start_sec=args.start_sec,
            duration=args.duration,
            dedup_threshold=args.dedup_threshold,
        )
        print(
            f"[Stage 1] {meta['total_frames']} timeline frames -> "
            f"{meta['unique_frames']} unique frames (polarity={meta['polarity']}, fps={meta['fps']})"
        )

    if args.command in ("fetch-osm", "all"):
        pois_npz, counts = prepare_osm_pois(
            data_dir=data_dir,
            region=args.region,
            pbf_path=args.pbf,
            force_download=args.force_download,
            force_extract=args.force_extract,
        )
        print(f"[Stage 2a] POIs ready at {pois_npz} (total={sum(counts.values()):,} across {len(counts)} queries)")

    if args.command in ("search", "all"):
        pois_npz = _resolve_pois_npz(args)
        if not pois_npz.exists():
            pois_npz, _ = prepare_osm_pois(
                data_dir=data_dir,
                region=args.region,
                pbf_path=args.pbf,
                force_download=args.force_download,
                force_extract=args.force_extract,
            )
        search_best_locations(
            work_dir=work_dir,
            pois_npz_path=pois_npz,
            zooms=_parse_zooms(args.zooms),
            top_k=args.top_k,
            min_pois=args.min_pois,
            max_pois=args.max_pois,
            use_gpu=not args.no_gpu,
        )

    if args.command == "preview" or (args.command == "all" and not args.skip_preview):
        pois_npz = _resolve_pois_npz(args)
        sbs = True if args.command == "preview" and not args.side_by_side else args.side_by_side
        prev_out = args.output if args.command == "preview" else (work_dir / "preview.mp4")
        out = render_simulated_preview(
            work_dir=work_dir,
            pois_npz_path=pois_npz,
            output_path=prev_out,
            video_path=Path(args.video),
            side_by_side=sbs,
        )
        print(f"[Preview] Saved simulated preview: {out}")

    if args.command in ("capture", "all"):
        capture_all_frames(
            work_dir=work_dir,
            max_retries=args.max_retries,
            accept_score=args.accept_score,
            delay_sec=args.delay,
            settle_sec=args.settle_sec,
            headless=args.headless,
            limit=args.limit,
            keep_sidebar=not args.collapse_sidebar,
        )

    if args.command in ("render", "all"):
        out = render_final_video(
            work_dir=work_dir,
            output_path=args.output,
            video_path=Path(args.video),
            side_by_side=args.side_by_side,
        )
        print(f"[Stage 4] Rendered final video: {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
