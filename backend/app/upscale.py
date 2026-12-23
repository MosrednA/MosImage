"""Export at 2x: enlarges a picture with Kandinsky ImageSR 2.0 Flash."""
from __future__ import annotations

from contextlib import suppress
from io import BytesIO
from uuid import uuid4

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from . import storage
from .compositing import FAST_PNG
from .config import settings
from .jobs import ImageResult, JobControl
from .schemas import MAX_UPSCALE_SIDE, UpscaleRequest

# How far colours reach into transparent pixels, so a cut-out's edge has no dark rim.
BLEED = 8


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
    from .models.kandinsky_sr import KandinskyUpscaler

    colours, alpha = split_alpha(picture)
    control.set_phase("loading", "Kandinsky ImageSR 2.0 Flash")
    with KandinskyUpscaler() as model:
        control.set_phase("generating")
        enlarged = Image.fromarray(model.upscale(np.array(colours), detail, control.set_progress))
    control.set_phase("finishing")
    if alpha is not None:
        enlarged.putalpha(alpha.resize(enlarged.size, Image.Resampling.BICUBIC))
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
