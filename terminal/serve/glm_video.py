"""GLM-5.3 Flash video input: frames for strata-vision-ik's ENCV, as vLLM / transformers prepare them.

A video becomes pairs of frames.  The glm5v tower runs each pair through its Conv3d (temporal_patch_size 2) and
attends inside the pair only, with 2-D (h, w) RoPE, so each pair is read like one picture; the prompt gets

    <|begin_of_video|>
      <|begin_of_image|><|image|> x rows <|end_of_image|>0.0 seconds
      <|begin_of_image|><|image|> x rows <|end_of_image|>1.0 seconds  ...
    <|end_of_video|>

Ported from
  * vllm/multimodal/video.py  Glm5NextVideoBackend._sample_frame_indices   (which frames)
  * vllm/model_executor/models/glm4_1v.py  _get_video_second_idx_glm46v   (timestamps: whole seconds of each pair's
    first frame, written "{:.1f} seconds")
  * transformers glm5_next video_processing  smart_resize / resize        (one canvas for the whole video, from a
    token budget shared by all its frames; the content is resized and padded with black at the right and bottom)
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from pathlib import Path

PATCH = 14
MERGE = 2
FACTOR = PATCH * MERGE          # a canvas is a multiple of 28 pixels a side
TEMPORAL = 2                    # frames a temporal patch (a pair)

DEFAULT_FPS = 2.0               # vLLM's default fps interval
DEFAULT_MAX_FRAMES = 256        # vLLM: 2048; kept lower so one video does not fill the context
DEFAULT_MAX_TOKENS = 16384      # image tokens of the whole video (transformers' class default is 240000)
MIN_TOKENS = 16


@dataclass
class VideoFrames:
    width: int                  # canvas
    height: int
    n_frames: int               # even
    timestamps: list[float]     # one a pair
    raw: bytes = field(repr=False, default=b"")    # n_frames * height * width * 3, RGB

    @property
    def rows_per_pair(self) -> int:
        return (self.width // FACTOR) * (self.height // FACTOR)


def sample_frame_indices(total_frames: int, fps: float, duration: float, *, target_fps: float | None = None,
                         max_frame_count: int | None = None, temporal_patch_size: int = TEMPORAL) -> list[int]:
    """vLLM Glm5NextVideoBackend._sample_frame_indices, unchanged."""
    import numpy as np
    max_frame_idx = total_frames - 1
    if not duration:
        duration = (round(max_frame_idx / fps) + 1) if fps else 0
    if max_frame_count is None:
        max_frame_count = 2048
    if target_fps is None:
        target_fps = DEFAULT_FPS

    extract_t = int(duration * target_fps)
    extract_t = min(extract_t, int(max_frame_count))

    duration_per_frame = 1 / fps
    timestamps = [i * duration_per_frame for i in range(total_frames)]
    max_second = int(duration)

    if total_frames < extract_t:
        frame_indices = [math.floor(_i * total_frames / extract_t) for _i in range(extract_t)]
    else:
        frame_indices = []
        current_second = 0.0
        inv_fps = 1 / (temporal_patch_size * target_fps)
        for frame_index in range(total_frames):
            if timestamps[frame_index] >= current_second:
                current_second += inv_fps
                frame_indices.append(frame_index)
                if current_second >= max_second:
                    break

    if len(frame_indices) < extract_t:
        if len(frame_indices) == 0:
            start, end = 0, max(total_frames - 1, 0)
        else:
            start, end = frame_indices[0], frame_indices[-1]
        frame_indices = np.linspace(start, end, extract_t, dtype=int).tolist()
    elif len(frame_indices) > extract_t:
        frame_indices = np.linspace(0, total_frames - 1, extract_t, dtype=int).tolist()

    seen, uniq = set(), []
    for idx in frame_indices:
        if idx not in seen:
            seen.add(idx)
            uniq.append(int(idx))
    if not uniq:                    # a clip shorter than one sample interval: its first frame
        uniq = [0]
    if len(uniq) & 1:
        uniq.append(uniq[-1])
    return uniq


def pair_timestamps(frame_indices: list[int], fps: float) -> list[float]:
    """vLLM _get_video_second_idx_glm46v: whole seconds of each frame, every second one."""
    return [float(int(idx / fps)) for idx in frame_indices][::2]


def smart_resize(num_frames: int, height: int, width: int, temporal_factor: int = TEMPORAL, factor: int = FACTOR,
                 min_pixels: int = MIN_TOKENS, max_pixels: int = DEFAULT_MAX_TOKENS) -> tuple[int, int]:
    """transformers Glm5Next video smart_resize, unchanged (min_pixels / max_pixels are in tokens)."""
    pixels_per_token = temporal_factor * factor ** 2
    min_pixels *= pixels_per_token
    max_pixels *= pixels_per_token

    def align(value, f):
        return math.ceil(value / f) * f

    def fit_within_budget(aligned_frames):
        minimum_pixels = aligned_frames * factor ** 2
        if max_pixels < minimum_pixels:
            raise ValueError(f"the video's token budget is too small for {aligned_frames} frames "
                             f"(at least {minimum_pixels // pixels_per_token} tokens)")
        low, high = 1, height
        best_height, best_width = factor, factor
        while low <= high:
            content_height = (low + high) // 2
            content_width = max(1, math.floor(width * content_height / height))
            candidate_height = align(content_height, factor)
            candidate_width = align(content_width, factor)
            if aligned_frames * candidate_height * candidate_width <= max_pixels:
                best_height, best_width = candidate_height, candidate_width
                low = content_height + 1
            else:
                high = content_height - 1
        return best_height, best_width

    aligned_frames = max(temporal_factor, round(num_frames / temporal_factor) * temporal_factor)
    aligned_height = align(height, factor)
    aligned_width = align(width, factor)
    aligned_pixel_budget = aligned_frames * aligned_height * aligned_width
    if aligned_pixel_budget < min_pixels:
        scale = math.sqrt(min_pixels / (num_frames * height * width))
        aligned_height = align(max(1, math.ceil(height * scale)), factor)
        aligned_width = align(max(1, math.ceil(width * scale)), factor)
        aligned_pixel_budget = aligned_frames * aligned_height * aligned_width
    if aligned_pixel_budget > max_pixels:
        aligned_height, aligned_width = fit_within_budget(aligned_frames)
    return aligned_height, aligned_width


def content_size(num_frames: int, height: int, width: int, canvas_h: int, canvas_w: int,
                 min_tokens: int = MIN_TOKENS) -> tuple[int, int]:
    """transformers Glm5NextVideoProcessor.resize: the picture's size on the canvas (never upscaled unless the
    video is below the minimum budget)."""
    pixels_per_token = TEMPORAL * FACTOR ** 2
    scale = min(canvas_h / height, canvas_w / width)
    if num_frames * height * width >= pixels_per_token * min_tokens:
        scale = min(1.0, scale)
    return (max(1, min(canvas_h, math.floor(height * scale))),
            max(1, min(canvas_w, math.floor(width * scale))))


def _open(source: bytes | str | Path):
    import av
    return av.open(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source))


def _stream_facts(container) -> tuple[object, int, float, float]:
    """(stream, frame count, fps, duration seconds).  A container that does not tell the frame count gets its
    packets counted."""
    stream = container.streams.video[0]
    rate = stream.average_rate or stream.guessed_rate or stream.base_rate
    fps = float(rate) if rate else 0.0
    total = int(stream.frames or 0)
    duration = float(stream.duration * stream.time_base) if stream.duration and stream.time_base else 0.0
    if not duration and container.duration:
        duration = container.duration / 1_000_000
    if total <= 0:
        total = sum(1 for p in container.demux(stream) if p.size)
        container.seek(0)
    if fps <= 0 and duration > 0:
        fps = total / duration
    if fps <= 0:
        raise ValueError("the video's frame rate could not be read")
    if not duration:
        duration = total / fps
    return stream, total, fps, duration


def prepare(source: bytes | str | Path, *, fps: float | None = None, max_frames: int | None = None,
            max_tokens: int = DEFAULT_MAX_TOKENS, max_pair_tokens: int | None = None,
            min_tokens: int = MIN_TOKENS) -> VideoFrames:
    """Decode a video and return its sampled frames on one canvas.  `max_tokens`: image tokens of the whole video;
    `max_pair_tokens`: the reader's limit for one pair (its --max-tokens)."""
    from PIL import Image

    try:
        container = _open(source)
    except Exception as e:                       # av.error.InvalidDataError and friends
        raise ValueError(f"the video could not be opened: {e}") from None
    with container:
        if not container.streams.video:
            raise ValueError("the file has no video stream")
        stream, total, vfps, duration = _stream_facts(container)
        if total <= 0:
            raise ValueError("the video has no frames")
        cap = DEFAULT_MAX_FRAMES if max_frames is None else max(TEMPORAL, int(max_frames))
        indices = sample_frame_indices(total, vfps, duration, target_fps=fps, max_frame_count=cap)
        n_frames = len(indices)
        stamps = pair_timestamps(indices, vfps)
        width = stream.codec_context.width
        height = stream.codec_context.height
        if width <= 0 or height <= 0:
            raise ValueError("the video's frame size could not be read")
        budget = max_tokens
        if max_pair_tokens:
            budget = min(budget, max_pair_tokens * (n_frames // TEMPORAL))
        canvas_h, canvas_w = smart_resize(n_frames, height, width, min_pixels=min_tokens, max_pixels=budget)
        ch, cw = content_size(n_frames, height, width, canvas_h, canvas_w, min_tokens)

        wanted: dict[int, int] = {}
        for i in indices:
            wanted[i] = wanted.get(i, 0) + 1
        last = max(wanted)
        out = bytearray()
        got = 0
        stream.codec_context.thread_type = "AUTO"
        canvas = Image.new("RGB", (canvas_w, canvas_h))
        prev = None
        for k, frame in enumerate(container.decode(stream)):
            if k > last:
                break
            if k not in wanted:
                continue
            img = frame.to_image()               # RGB
            if img.size != (cw, ch):
                img = img.resize((cw, ch), Image.BICUBIC)
            canvas.paste((0, 0, 0), (0, 0, canvas_w, canvas_h))
            canvas.paste(img, (0, 0))
            prev = canvas.tobytes()
            for _ in range(wanted[k]):
                out += prev
                got += 1
        if got == 0:
            raise ValueError("no frame of the video could be decoded")
        while got < n_frames:                    # the container promised more frames than it holds
            out += prev
            got += 1
    raw = bytes(out)
    assert len(raw) == n_frames * canvas_w * canvas_h * 3
    return VideoFrames(canvas_w, canvas_h, n_frames, stamps, raw)


def stamp_text(seconds: float) -> str:
    return f"{seconds:.1f} seconds"
