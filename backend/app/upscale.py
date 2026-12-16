"""Export at 2x: enlarges a picture with Kandinsky ImageSR 2.0 in overlapping tiles."""
from __future__ import annotations

import math
from contextlib import suppress
from io import BytesIO
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageFilter, ImageOps

from . import storage
from .compositing import FAST_PNG
from .config import settings
from .jobs import ImageResult, JobControl
from .schemas import MAX_UPSCALE_SIDE, UpscaleRequest

SCALE = 2
# Source pixels per tile; the model makes 1024 px out of them. Neighbours share a quarter.
SOURCE_TILE = 512
STRIDE = 384
# Tiles that go through the model together: each block is read from disk once per group.
GROUP = 16
# How far colours reach into transparent pixels, so a cut-out's edge has no dark rim.
BLEED = 8

Pixels = NDArray[np.float32]


def tile_starts(length: int) -> list[int]:
    """Where tiles begin along one side; the last one ends at the edge."""
    if length <= SOURCE_TILE:
        return [0]
    return [*range(0, length - SOURCE_TILE, STRIDE), length - SOURCE_TILE]


def tile_weights(starts: list[int], length: int) -> list[Pixels]:
    """How much each tile counts per output pixel along one side: soft in overlaps, always adding up to one."""
    size = SOURCE_TILE * SCALE
    window = 0.5 - 0.5 * np.cos(2 * math.pi * np.arange(size) / size)
    total = np.zeros(length * SCALE)
    windows = []
    for index, start in enumerate(starts):
        weight = window.copy()
        if index == 0:
            weight[:size // 2] = 1
        if index == len(starts) - 1:
            weight[size // 2:] = 1
        windows.append(weight)
        total[start * SCALE:start * SCALE + size] += weight
    return [(weight / total[start * SCALE:start * SCALE + size]).astype(np.float32) for start, weight in zip(starts, windows, strict=True)]


def split_alpha(picture: Image.Image) -> tuple[Image.Image, Image.Image | None]:
    """The picture's colours, carried on into transparent pixels, and its transparency if it has any."""
    rgba = picture.convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getextrema()[0] == 255:
        return rgba.convert("RGB"), None
    # Premultiplied, so the blur spreads only colours that show.
    spread = np.asarray(rgba.convert("RGBa").filter(ImageFilter.GaussianBlur(BLEED)), dtype=np.float32)
    nearby = np.clip(spread[..., :3] * 255 / np.maximum(spread[..., 3:], 1), 0, 255).astype(np.uint8)
    return Image.composite(rgba.convert("RGB"), Image.fromarray(nearby), alpha.point(lambda value: 255 if value else 0)), alpha


def upscale_picture(picture: Image.Image, detail: int, control: JobControl) -> Image.Image:
    import torch

    from .models.kandinsky_sr import TILE, KandinskyUpscaler

    colours, alpha = split_alpha(picture)
    width, height = colours.size
    source = np.asarray(colours)
    # Tiles have one size, so a smaller picture is extended with its own edge.
    source = np.pad(source, ((0, max(0, SOURCE_TILE - height)), (0, max(0, SOURCE_TILE - width)), (0, 0)), mode="edge")
    rows, columns = tile_starts(source.shape[0]), tile_starts(source.shape[1])
    row_weights, column_weights = tile_weights(rows, source.shape[0]), tile_weights(columns, source.shape[1])
    cells = [(row, column) for row in range(len(rows)) for column in range(len(columns))]
    result = np.zeros((source.shape[0] * SCALE, source.shape[1] * SCALE, 3), dtype=np.float32)

    control.set_phase("loading", "Kandinsky ImageSR 2.0")
    with KandinskyUpscaler() as model:
        control.set_phase("generating")
        for first in range(0, len(cells), GROUP):
            group = cells[first:first + GROUP]
            tiles = []
            for row, column in group:
                part = source[rows[row]:rows[row] + SOURCE_TILE, columns[column]:columns[column] + SOURCE_TILE]
                tile = torch.from_numpy(part.copy()).to("cuda").permute(2, 0, 1).unsqueeze(0).float() / 255
                tiles.append(torch.nn.functional.interpolate(tile, size=(TILE, TILE), mode="bicubic", align_corners=False).clamp(0, 1))
            share = control.subrange(first / len(cells), (first + len(group)) / len(cells))
            for (row, column), tile in zip(group, model.upscale(tiles, detail, share.set_progress), strict=True):
                top, left = rows[row] * SCALE, columns[column] * SCALE
                weight = row_weights[row][:, None, None] * column_weights[column][None, :, None]
                result[top:top + TILE, left:left + TILE] += tile[0].permute(1, 2, 0).numpy() * weight
    control.set_phase("finishing")
    size = (width * SCALE, height * SCALE)
    enlarged = Image.fromarray((result[:size[1], :size[0]] * 255).round().clip(0, 255).astype(np.uint8))
    if alpha is not None:
        enlarged.putalpha(alpha.resize(size, Image.Resampling.BICUBIC))
    return enlarged


def run_upscale(request: UpscaleRequest, image_bytes: bytes, control: JobControl) -> ImageResult:
    """Keeps only the newest result: the app saves it elsewhere right away."""
    with Image.open(BytesIO(image_bytes)) as opened:
        if max(opened.size) > MAX_UPSCALE_SIDE:
            raise ValueError(f"Pictures up to {MAX_UPSCALE_SIDE} px per side can be exported at 2x.")
        picture = ImageOps.exif_transpose(opened)
        picture.load()
    enlarged = upscale_picture(picture, request.detail, control)
    for previous in settings.upscale_dir.glob("upscale-*.png"):
        # A file that is still being sent goes with the next export.
        with suppress(PermissionError):
            previous.unlink()
    path = settings.upscale_dir / f"upscale-{uuid4().hex}.png"
    try:
        enlarged.save(path, **FAST_PNG)
        control.raise_if_cancelled()
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return ImageResult(image_url=storage.image_url(storage.to_relative(path)))
