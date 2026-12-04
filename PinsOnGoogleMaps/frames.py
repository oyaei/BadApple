"""Stage 1: Extract Bad Apple video frames and globally deduplicate targets."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np

from config import DEFAULT_DEDUP_THRESHOLD, DEFAULT_FPS, DEFAULT_POLARITY, GRID_H, GRID_W


Polarity = Literal["white", "black"]


def extract_gray_frames(
    video_path: Path,
    fps: float = DEFAULT_FPS,
    start_sec: float | None = None,
    duration: float | None = None,
    width: int = GRID_W,
    height: int = GRID_H,
) -> np.ndarray:
    """Decode video frames via ffmpeg into (N, height, width) uint8 grayscale array."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cmd: list[str] = ["ffmpeg", "-v", "error"]
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.6f}"])
    cmd.extend(["-i", str(video_path)])
    if duration is not None and duration > 0:
        cmd.extend(["-t", f"{duration:.6f}"])

    vf = f"fps={fps},scale={width}:{height}:flags=area,format=gray"
    cmd.extend(["-vf", vf, "-an", "-sn", "-f", "rawvideo", "-pix_fmt", "gray", "-"])

    raw = subprocess.check_output(cmd)
    frame_bytes = width * height
    if len(raw) % frame_bytes != 0:
        raise RuntimeError(
            f"Unexpected ffmpeg output size {len(raw)} bytes (not divisible by {frame_bytes})"
        )
    count = len(raw) // frame_bytes
    if count == 0:
        raise RuntimeError("No frames decoded from video.")
    return np.frombuffer(raw, dtype=np.uint8).reshape(count, height, width).copy()


def binarize_frames(gray_frames: np.ndarray, polarity: Polarity = DEFAULT_POLARITY) -> np.ndarray:
    """Convert uint8 grayscale frames to float32 binary masks (1.0 = pins desired)."""
    if polarity == "white":
        return (gray_frames >= 128).astype(np.float32)
    if polarity == "black":
        return (gray_frames < 128).astype(np.float32)
    raise ValueError(f"Unsupported polarity: {polarity!r} (expected 'white' or 'black')")


def deduplicate_frames(
    binary_targets: np.ndarray,
    dedup_threshold: float = DEFAULT_DEDUP_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Globally deduplicate near-identical binary target frames.

    Returns:
        unique_targets: (U, H, W) float32 canonical target frames
        frame_to_unique: (N,) int32 mapping from timeline frame index to unique frame index
        fills: (U,) float32 mean fill ratio for each canonical frame
    """
    n_frames = len(binary_targets)
    flat = (binary_targets.reshape(n_frames, -1) >= 0.5)
    fills_all = flat.mean(axis=1).astype(np.float32)
    n_cells = flat.shape[1]
    max_diff_cells = int(np.floor(dedup_threshold * n_cells + 1e-9))

    unique_indices: list[int] = []
    unique_vecs: list[np.ndarray] = []
    frame_to_unique = np.empty(n_frames, dtype=np.int32)

    empty_uid: int | None = None
    full_uid: int | None = None

    for i in range(n_frames):
        fill = float(fills_all[i])
        if fill < 0.01:
            if empty_uid is None:
                empty_uid = len(unique_indices)
                unique_indices.append(i)
                unique_vecs.append(flat[i])
            frame_to_unique[i] = empty_uid
            continue

        if fill > 0.99:
            if full_uid is None:
                full_uid = len(unique_indices)
                unique_indices.append(i)
                unique_vecs.append(flat[i])
            frame_to_unique[i] = full_uid
            continue

        vec = flat[i]
        matched_uid = -1
        if unique_vecs and max_diff_cells >= 0:
            # Vectorized comparison against existing non-empty/non-full canonical frames
            # Check most recent first via full matrix XOR
            mat = np.asarray(unique_vecs, dtype=np.bool_)
            diffs = np.count_nonzero(mat ^ vec, axis=1)
            # Prevent merging normal frames into pure-empty or pure-full slots
            if empty_uid is not None:
                diffs[empty_uid] = n_cells + 1
            if full_uid is not None:
                diffs[full_uid] = n_cells + 1
            best_uid = int(np.argmin(diffs))
            if int(diffs[best_uid]) <= max_diff_cells:
                matched_uid = best_uid

        if matched_uid >= 0:
            frame_to_unique[i] = matched_uid
        else:
            uid = len(unique_indices)
            unique_indices.append(i)
            unique_vecs.append(vec)
            frame_to_unique[i] = uid

    unique_targets = binary_targets[unique_indices].astype(np.float32)
    unique_fills = fills_all[unique_indices].astype(np.float32)
    return unique_targets, frame_to_unique, unique_fills


def prepare_frames(
    video_path: Path,
    work_dir: Path,
    fps: float = DEFAULT_FPS,
    polarity: Polarity = DEFAULT_POLARITY,
    start_sec: float | None = None,
    duration: float | None = None,
    dedup_threshold: float = DEFAULT_DEDUP_THRESHOLD,
) -> dict:
    """Run Stage 1 and persist work/frames.npz + work/frames_meta.json."""
    work_dir.mkdir(parents=True, exist_ok=True)
    gray = extract_gray_frames(
        video_path=video_path,
        fps=fps,
        start_sec=start_sec,
        duration=duration,
    )
    binary = binarize_frames(gray, polarity=polarity)
    unique_targets, frame_to_unique, fills = deduplicate_frames(
        binary, dedup_threshold=dedup_threshold
    )

    npz_path = work_dir / "frames.npz"
    np.savez_compressed(
        npz_path,
        targets=unique_targets,
        frame_to_unique=frame_to_unique,
        fills=fills,
    )

    meta = {
        "video_path": str(video_path),
        "fps": float(fps),
        "polarity": polarity,
        "start_sec": start_sec,
        "duration": duration,
        "dedup_threshold": float(dedup_threshold),
        "grid_w": GRID_W,
        "grid_h": GRID_H,
        "total_frames": int(len(frame_to_unique)),
        "unique_frames": int(len(unique_targets)),
        "empty_frames": int(np.sum(fills < 0.01)),
        "full_frames": int(np.sum(fills > 0.99)),
    }
    meta_path = work_dir / "frames_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
