"""Image / video loading shared by both benchmarks."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

DI_MAX_PIXELS = 1_638_400  # Decision Index vision board cap (1.6 MP)


def fit(width: int, height: int, max_pixels: int | None) -> tuple[int, int]:
    """Largest (w, h) with the same aspect ratio and w*h <= max_pixels."""
    if not max_pixels or width * height <= max_pixels:
        return width, height
    scale = math.sqrt(max_pixels / (width * height))
    w, h = max(1, int(width * scale)), max(1, int(height * scale))
    while w * h > max_pixels:
        if w >= h:
            w -= 1
        else:
            h -= 1
    return w, h


def load_image(ref, root: str | Path | None = None, max_pixels: int | None = None) -> Image.Image:
    """Load a path / data URL / raw bytes / PIL image as RGB, downscaled to max_pixels (LANCZOS)."""
    if isinstance(ref, Image.Image):
        im = ref
    elif isinstance(ref, (bytes, bytearray)):
        im = Image.open(io.BytesIO(ref))
    elif isinstance(ref, str) and ref.startswith("data:"):
        im = Image.open(io.BytesIO(base64.b64decode(ref.split(",", 1)[1])))
    else:
        p = Path(ref)
        if root is not None and not p.is_absolute():
            p = Path(root) / p
        im = Image.open(p)
    im = im.convert("RGB")
    w, h = fit(im.width, im.height, max_pixels)
    if (w, h) != im.size:
        im = im.resize((w, h), Image.LANCZOS)
    return im


@dataclass
class Video:
    frames: list[Image.Image]
    fps: float
    total_frames: int
    indices: list[int]
    duration: float | None


def uniform_indices(total: int, n: int) -> list[int]:
    """n uniformly spaced frame indices (segment centres), as in most VLM eval kits."""
    if total <= 0:
        raise ValueError("video has no frames")
    if total <= n:
        return list(range(total))
    seg = total / n
    return [min(total - 1, int(seg * i + seg / 2)) for i in range(n)]


def load_video(path: str | Path, num_frames: int = 16, max_pixels: int | None = None) -> Video:
    """Decode the whole stream once and keep `num_frames` uniformly sampled frames."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = [f.to_image() for f in container.decode(stream)]
        fps = float(stream.average_rate) if stream.average_rate else None
        duration = float(stream.duration * stream.time_base) if stream.duration else None
    if not frames:
        raise ValueError(f"no decodable frames in {path}")
    if fps is None and duration:
        fps = len(frames) / duration
    idx = uniform_indices(len(frames), num_frames)
    picked = [load_image(frames[i], max_pixels=max_pixels) for i in idx]
    return Video(frames=picked, fps=fps or 24.0, total_frames=len(frames), indices=idx, duration=duration)
