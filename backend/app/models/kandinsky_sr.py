"""Kandinsky ImageSR 2.0 Flash: a one-step 2x upscaler without prompt or seed, streamed from disk.

The network and its settings are ported from the MIT-licensed reference code,
copyright (c) 2026 kandinskylab and gen-ai-team (the licence text is the same as
this repository's LICENSE): https://github.com/kandinskylab/kandinsky-image-sr

The 4 GB transformer never stands in memory as a whole: one block at a time is
read from the weights file into the GPU, so FLUX.2 Klein stays loaded beside it.
It works on the whole picture at once, but every step looks only a few patches
around it. Going through the picture in bands therefore gives the same result
and keeps the largest export within the GPU's memory.
"""
from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from diffusers.models.transformers.transformer_kandinsky import (
    Kandinsky5FeedForward,
    Kandinsky5OutLayer,
    Kandinsky5VisualEmbeddings,
)
from huggingface_hub import snapshot_download
from numpy.typing import NDArray
from torch import Tensor, nn

from ..config import settings

REPO = "kandinskylab/Kandinsky-ImageSR-2.0-Flash"
REVISION = "18fa6a871d88c80bc02c92cfe36e8d8eaf98bff6"
WEIGHTS = "transformer/diffusion_pytorch_model.safetensors"
SCALE = 2
# The noise levels the text-free weights hold tables for, and the one per detail level at 2x.
NOISE_LEVELS = (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885,
                0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38)
DETAIL_NOISE = (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.3)
MODEL_DIM, TIME_DIM, HEAD_DIM = 2560, 512, 128
# The attention heads and feed-forward width each block kept when the model was pruned.
LAYOUT = ((12, 1280), (12, 1280), (10, 1280), (12, 1280), (10, 2560), (16, 2560), (16, 3840), (20, 5120), (20, 5120), (18, 5120),
          (20, 5120), (20, 5120), (18, 6400), (20, 5120), (20, 6400), (20, 7680), (20, 8960), (20, 7680), (20, 7680), (20, 7680),
          (20, 7680), (20, 8960), (20, 8960), (20, 8960), (20, 8960), (18, 7680), (20, 7680), (20, 7680), (12, 8960), (18, 7680),
          (18, 7680), (20, 7680), (12, 6400), (10, 3840), (8, 2560), (4, 1280), (6, 1280), (4, 1280), (6, 1280), (8, 1280),
          (4, 1280), (2, 1280), (2, 1280), (4, 1280), (2, 1280), (4, 1280), (4, 1280))
# A linear step before this block stands in for the blocks that were pruned away.
BRIDGE = 35
PATCH = (1, 2, 2)
LATENT_CHANNELS = 16
# Enlarged pixels per latent and per patch of the transformer.
LATENT, TOKEN = 8, 16
# Each patch attends to a square of this many patches a side, shifted inwards at the picture's edge.
WINDOW = 31
# Patches a side that share one attention call, and patches that go through a block together.
CHUNK = 16
BAND_TOKENS = 16384
# Enlarged pixels a side per pass through the VAE; neighbours share a quarter.
VAE_TILE, VAE_OVERLAP = 1024, 0.25
# Blur steps that separate the picture's own colours from the detail the model adds.
COLOUR_STEPS = (1, 2, 4, 8, 16)
# Source pixels to each side that bicubic enlarging looks at.
BICUBIC_REACH = 4
ALIGNMENT = 64


@dataclass(frozen=True)
class Span:
    """Patches [start, stop) along one side, and the [low, high) they attend to."""

    start: int
    stop: int
    low: int
    high: int
    mask: Tensor


def attention_spans(length: int, device: torch.device | str) -> list[Span]:
    spans = []
    for start in range(0, length, CHUNK):
        stop = min(start + CHUNK, length)
        first = (torch.arange(start, stop) - WINDOW // 2).clamp(0, length - WINDOW)
        low, high = int(first[0]), int(first[-1]) + WINDOW
        offset = torch.arange(low, high) - first[:, None]
        spans.append(Span(start, stop, low, high, ((offset >= 0) & (offset < WINDOW)).to(device)))
    return spans


@dataclass(frozen=True)
class Grid:
    """Where the patches are, shared by all blocks."""

    cosine: Tensor
    sine: Tensor
    rows: list[Span]
    columns: list[Span]

    @classmethod
    def of(cls, height: int, width: int) -> Grid:
        frequency = torch.exp(-math.log(10000) / 24 * torch.arange(24, device="cuda", dtype=torch.float32))
        # The first 16 of the 64 angles are for time, which a picture does not have.
        angles = torch.zeros((height, width, 1, HEAD_DIM // 2), device="cuda")
        angles[..., 16:40] = torch.arange(height, device="cuda")[:, None, None, None] * frequency
        angles[..., 40:] = torch.arange(width, device="cuda")[None, :, None, None] * frequency
        return cls(angles.cos(), angles.sin(), attention_spans(height, "cuda"), attention_spans(width, "cuda"))

    def bands(self) -> list[list[Span]]:
        """The rows in groups of about BAND_TOKENS patches."""
        size = max(1, BAND_TOKENS // self.cosine.shape[1] // CHUNK)
        return [self.rows[first:first + size] for first in range(0, len(self.rows), size)]


def shifted(hidden: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return (F.layer_norm(hidden, (MODEL_DIM,)) * (1 + scale) + shift).to(torch.bfloat16)


class NeighbourAttention(nn.Module):
    def __init__(self, heads: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(MODEL_DIM, 3 * heads * HEAD_DIM, dtype=torch.bfloat16)
        self.query_norm = nn.RMSNorm(HEAD_DIM)
        self.key_norm = nn.RMSNorm(HEAD_DIM)
        self.out_layer = nn.Linear(heads * HEAD_DIM, MODEL_DIM, dtype=torch.bfloat16)

    def forward(self, seen: Tensor, band: list[Span], grid: Grid) -> Tensor:
        """The band's result, from the normalised rows band[0].low to band[-1].high it can see."""
        low, top, bottom = band[0].low, band[0].start, band[-1].stop
        query, key, value = (part.unflatten(-1, (-1, HEAD_DIM)) for part in self.qkv(seen).chunk(3, -1))
        query = self._placed(query[top - low:bottom - low], self.query_norm, grid, slice(top, bottom))
        key = self._placed(key, self.key_norm, grid, slice(low, low + seen.shape[0]))
        result = torch.empty_like(query)
        for row in band:
            for column in grid.columns:
                mask = (row.mask[:, None, :, None] & column.mask[None, :, None, :]).flatten(2).flatten(0, 1)
                near = (slice(row.low - low, row.high - low), slice(column.low, column.high))
                own = query[row.start - top:row.stop - top, column.start:column.stop]
                attended = F.scaled_dot_product_attention(self._heads_first(own), self._heads_first(key[near]), self._heads_first(value[near]), attn_mask=mask)
                result[row.start - top:row.stop - top, column.start:column.stop] = attended[0].transpose(0, 1).reshape(own.shape)
        return self.out_layer(result.flatten(2))

    @staticmethod
    def _heads_first(values: Tensor) -> Tensor:
        return values.flatten(0, 1).transpose(0, 1).unsqueeze(0)

    @staticmethod
    def _placed(values: Tensor, norm: nn.RMSNorm, grid: Grid, rows: slice) -> Tensor:
        """Normalised, and rotated by its place in the picture."""
        first, second = norm(values.float()).to(values.dtype).float().unflatten(-1, (-1, 2)).unbind(-1)
        cosine, sine = grid.cosine[rows], grid.sine[rows]
        placed = torch.empty_like(values)
        placed[..., 0::2] = cosine * first - sine * second
        placed[..., 1::2] = sine * first + cosine * second
        return placed


class UpscaleBlock(nn.Module):
    """A pruned Kandinsky 5 visual block whose time and (empty) text conditioning are looked up per noise level."""

    visual_modulation_table: Tensor
    xattn_bias_table: Tensor

    def __init__(self, heads: int, width: int) -> None:
        super().__init__()
        self.register_buffer("visual_modulation_table", torch.empty(len(NOISE_LEVELS), 6 * MODEL_DIM, dtype=torch.bfloat16))
        self.register_buffer("xattn_bias_table", torch.empty(len(NOISE_LEVELS), MODEL_DIM))
        self.self_attention = NeighbourAttention(heads)
        self.feed_forward = Kandinsky5FeedForward(MODEL_DIM, width).to(torch.bfloat16)

    def forward(self, hidden: Tensor, grid: Grid, level: int) -> None:
        """Updates the picture's patches (rows, columns, MODEL_DIM) in place."""
        shift, scale, gate, ff_shift, ff_scale, ff_gate = self.visual_modulation_table[level].float().chunk(6)
        bias = self.xattn_bias_table[level]
        waiting: deque[tuple[int, Tensor]] = deque()

        def write() -> None:
            top, attended = waiting.popleft()
            hidden[top:top + attended.shape[0]].addcmul_(attended.float(), gate).add_(bias)

        for band in grid.bands():
            # A band is written once no later band still has to read its old values.
            while waiting and waiting[0][0] + waiting[0][1].shape[0] <= band[0].low:
                write()
            waiting.append((band[0].start, self.self_attention(shifted(hidden[band[0].low:band[-1].high], shift, scale), band, grid)))
        while waiting:
            write()
        for part in hidden.split(max(1, BAND_TOKENS // hidden.shape[1])):
            part.addcmul_(self.feed_forward(shifted(part, ff_shift, ff_scale)).float(), ff_gate)


class UpscaleEnds(nn.Module):
    """What comes before, between and after the blocks. These small weights stay loaded."""

    time_embed_table: Tensor
    bridge_bias: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.visual_embeddings = Kandinsky5VisualEmbeddings(LATENT_CHANNELS, MODEL_DIM, PATCH).to(torch.bfloat16)
        self.bridge = nn.Linear(MODEL_DIM, MODEL_DIM, bias=False, dtype=torch.bfloat16)
        self.register_buffer("bridge_bias", torch.empty(MODEL_DIM))
        self.out_layer = Kandinsky5OutLayer(MODEL_DIM, TIME_DIM, LATENT_CHANNELS, PATCH)
        self.out_layer.out_layer.to(torch.bfloat16)
        self.register_buffer("time_embed_table", torch.empty(len(NOISE_LEVELS), TIME_DIM))


def empty_block(index: int, device: str) -> UpscaleBlock:
    with torch.device("meta"):
        block = UpscaleBlock(*LAYOUT[index]).requires_grad_(False)
    return block if device == "meta" else block.to_empty(device=device)


def aligned(size: int) -> int:
    return -(-size // ALIGNMENT) * ALIGNMENT


def stored_size(module: nn.Module) -> int:
    """The bytes WeightsFile needs to pass on the module's tensors."""
    return sum(aligned(tensor.numel() * tensor.element_size()) for tensor in module.state_dict().values())


class WeightsFile:
    """Reads tensors from a safetensors file into the GPU without keeping the file in memory."""

    def __init__(self, path: Path, largest: int) -> None:
        """`largest` is the biggest `stored_size` of the modules to load."""
        self.file = path.open("rb", buffering=0)
        header_size = int.from_bytes(self.file.read(8), "little")
        self.header: dict[str, dict[str, object]] = json.loads(self.file.read(header_size))
        self.base = 8 + header_size
        self.buffers = [torch.empty(largest, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.copied: list[torch.cuda.Event | None] = [None, None]
        self.turn = 0

    def load(self, module: nn.Module, prefix: str) -> None:
        """Fills the module's tensors. The copies queue behind GPU work that is still waiting."""
        tensors = [(tensor, *self._span(prefix + name, tensor)) for name, tensor in module.state_dict().items()]
        self.turn = 1 - self.turn
        event = self.copied[self.turn]
        if event is not None:
            # The GPU may still be copying what this buffer held.
            event.synchronize()
        buffer = self.buffers[self.turn]
        view = memoryview(buffer.numpy())
        offset = 0
        for tensor, begin, size in tensors:
            self.file.seek(self.base + begin)
            if self.file.readinto(view[offset:offset + size]) != size:
                raise OSError("The upscaler's weights file is incomplete. Delete it from the Hugging Face cache and try again.")
            tensor.copy_(buffer[offset:offset + size].view(tensor.dtype).view(tensor.shape), non_blocking=True)
            offset += aligned(size)
        event = torch.cuda.Event()
        event.record()
        self.copied[self.turn] = event

    def close(self) -> None:
        for event in self.copied:
            if event is not None:
                event.synchronize()
        self.file.close()
        self.buffers.clear()

    def _span(self, name: str, tensor: Tensor) -> tuple[int, int]:
        offsets = self.header[name]["data_offsets"]
        assert isinstance(offsets, list)
        begin, end = offsets
        if end - begin != tensor.numel() * tensor.element_size():
            raise ValueError(f"{name} in the upscaler's weights file has an unexpected size")
        return begin, end - begin


def tile_starts(length: int) -> tuple[list[int], int]:
    """Where the VAE's tiles begin along one side of `length` enlarged pixels, and their size."""
    if length <= VAE_TILE:
        return [0], length
    count = 1 + math.ceil((length - VAE_TILE) / (VAE_TILE * (1 - VAE_OVERLAP)))
    size = min(VAE_TILE, math.ceil((length + (count - 1) * VAE_TILE * VAE_OVERLAP) / count / TOKEN) * TOKEN)
    return [round(index * (length - size) / (count - 1) / TOKEN) * TOKEN for index in range(count)], size


def tile_weights(starts: Sequence[int], size: int, length: int) -> list[Tensor]:
    """How much each tile counts along one side, on the GPU: soft in overlaps, always adding up to one."""
    window = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(size, dtype=torch.float64) / size)
    total = torch.zeros(length, dtype=torch.float64)
    windows = []
    for index, start in enumerate(starts):
        weight = window.clone()
        if index == 0:
            weight[:size // 2] = 1
        if index == len(starts) - 1:
            weight[size // 2:] = 1
        windows.append(weight)
        total[start:start + size] += weight
    return [(weight / total[start:start + size]).float().to("cuda") for start, weight in zip(starts, windows, strict=True)]


class Enlarged:
    """The picture at twice its size, before the model: worked out per part, so a large one never stands in memory."""

    def __init__(self, picture: NDArray[np.uint8]) -> None:
        self.height, self.width = (side * SCALE for side in picture.shape[:2])
        # Whole patches, and at least one attention window, by repeating the edge.
        self.full_height, self.full_width = (max(WINDOW * TOKEN, -(-side // TOKEN) * TOKEN) for side in (self.height, self.width))
        below, right = (self.full_height - self.height) // SCALE, (self.full_width - self.width) // SCALE
        self.source = torch.from_numpy(np.pad(picture, ((0, below), (0, right), (0, 0)), mode="edge"))

    def part(self, rows: slice, columns: slice) -> Tensor:
        (top, bottom), (left, right) = (self._around(side, length) for side, length in zip((rows, columns), self.source.shape[:2]))
        # Divided on the CPU, as the reference code does: the VAE's bfloat16 rounding shows even the last bit.
        pixels = (self.source[top:bottom, left:right].permute(2, 0, 1).unsqueeze(0).float() / 255).to("cuda")
        pixels = F.interpolate(pixels, scale_factor=SCALE, mode="bicubic", align_corners=False).clamp_(0, 1)
        top, left = top * SCALE, left * SCALE
        return pixels[..., rows.start - top:rows.stop - top, columns.start - left:columns.stop - left]

    @staticmethod
    def _around(side: slice, length: int) -> tuple[int, int]:
        """The source pixels that decide these enlarged ones."""
        return max(0, side.start // SCALE - BICUBIC_REACH), min(length, -(-side.stop // SCALE) + BICUBIC_REACH)


def with_colours_of(reference: Enlarged, bands: Iterable[Tensor]) -> NDArray[np.uint8]:
    """The picture that comes in as bands of rows, with the broad colours of the reference, as RGB rows."""
    kernel = torch.tensor([0.25, 0.5, 0.25], device="cuda")
    kernel = torch.outer(kernel, kernel)[None, None].repeat(3, 1, 1, 1)
    reach, height, width = sum(COLOUR_STEPS), reference.height, reference.width
    result = np.empty((height, width, 3), dtype=np.uint8)
    # Rows from `first` on that are finished or still give context, of which `done` are written.
    held = torch.empty((1, 3, 0, width), device="cuda")
    first = done = 0
    for band in bands:
        held = torch.cat((held, band[..., :width]), dim=2)[..., :height - first, :]
        last = first + held.shape[2]
        ready = height if last == height else last - reach
        if ready <= done:
            continue
        difference = reference.part(slice(first, last), slice(0, width)) - held
        for step in COLOUR_STEPS:
            difference = F.conv2d(F.pad(difference, (step,) * 4, mode="replicate"), kernel, dilation=step, groups=3)
        rows = (held + difference)[0, :, done - first:ready - first].clamp(0, 1)
        result[done:ready] = (rows * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        done = ready
        held = held[..., max(0, done - reach - first):, :]
        first = max(first, done - reach)
    return result


class KandinskyUpscaler:
    """Doubles a picture's size. Use as a context manager: it gives its memory back on exit."""

    def __init__(self) -> None:
        root = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=["transformer/*", "vae/*"], token=settings.huggingface_token))
        self.vae = AutoencoderKL.from_pretrained(root / "vae", dtype=torch.bfloat16).to("cuda").eval()
        with torch.device("cuda"):
            self.ends = UpscaleEnds().requires_grad_(False)
        largest = max(stored_size(self.ends), *(stored_size(empty_block(index, "meta")) for index in range(len(LAYOUT))))
        self.weights = WeightsFile(root / WEIGHTS, largest)
        self.weights.load(self.ends, "")

    def __enter__(self) -> KandinskyUpscaler:
        return self

    def __exit__(self, _type: type[BaseException] | None, _error: BaseException | None, _trace: TracebackType | None) -> None:
        self.weights.close()
        del self.vae, self.ends
        torch.cuda.empty_cache()
        # Pinned host blocks stay cached by PyTorch until released explicitly.
        torch._C._host_emptyCache()

    @torch.inference_mode()
    def upscale(self, picture: NDArray[np.uint8], detail: int, on_progress: Callable[[float], None]) -> NDArray[np.uint8]:
        """RGB rows in, twice as many RGB rows out."""
        noise = DETAIL_NOISE[detail]
        enlarged = Enlarged(picture)
        latent = self._encode(enlarged, lambda done: on_progress(0.2 * done))
        # Each stage works in its own sizes. Beside Klein, what the last one kept cached would push a large export off the card.
        torch.cuda.empty_cache()
        latent -= noise * self._velocity(latent, NOISE_LEVELS.index(noise), lambda done: on_progress(0.2 + 0.5 * done))
        torch.cuda.empty_cache()
        return with_colours_of(enlarged, self._decode(latent, lambda done: on_progress(0.7 + 0.3 * done)))

    def _encode(self, enlarged: Enlarged, on_progress: Callable[[float], None]) -> Tensor:
        (rows, tile_height), (columns, tile_width) = tile_starts(enlarged.full_height), tile_starts(enlarged.full_width)
        latent = torch.zeros((1, LATENT_CHANNELS, enlarged.full_height // LATENT, enlarged.full_width // LATENT), device="cuda")
        height, width = tile_height // LATENT, tile_width // LATENT
        row_weights = tile_weights([row // LATENT for row in rows], height, latent.shape[2])
        column_weights = tile_weights([column // LATENT for column in columns], width, latent.shape[3])
        for index in range(len(rows) * len(columns)):
            row, column = divmod(index, len(columns))
            pixels = enlarged.part(slice(rows[row], rows[row] + tile_height), slice(columns[column], columns[column] + tile_width))
            encoded = self.vae.encode((pixels * 2 - 1).to(torch.bfloat16)).latent_dist.mode().float() * self.vae.config.scaling_factor
            top, left = rows[row] // LATENT, columns[column] // LATENT
            latent[..., top:top + height, left:left + width] += encoded * row_weights[row][:, None] * column_weights[column]
            on_progress((index + 1) / (len(rows) * len(columns)))
        return latent

    def _decode(self, latent: Tensor, on_progress: Callable[[float], None]) -> Iterator[Tensor]:
        """The picture in bands of rows, each finished once the tiles below it have been blended in."""
        full_height, full_width = (side * LATENT for side in latent.shape[-2:])
        (rows, tile_height), (columns, tile_width) = tile_starts(full_height), tile_starts(full_width)
        row_weights, column_weights = tile_weights(rows, tile_height, full_height), tile_weights(columns, tile_width, full_width)
        overlap = torch.empty((1, 3, 0, full_width), device="cuda")
        for row, top in enumerate(rows):
            band = torch.zeros((1, 3, tile_height, full_width), device="cuda")
            for column, left in enumerate(columns):
                tile = latent[..., top // LATENT:(top + tile_height) // LATENT, left // LATENT:(left + tile_width) // LATENT]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    decoded = self.vae.decode((tile / self.vae.config.scaling_factor).to(torch.bfloat16)).sample
                band[..., left:left + tile_width] += (decoded.float().clamp(-1, 1) + 1) / 2 * column_weights[column]
                on_progress((row * len(columns) + column + 1) / (len(rows) * len(columns)))
            band *= row_weights[row][:, None]
            band[..., :overlap.shape[2], :] += overlap
            finished = tile_height if row == len(rows) - 1 else rows[row + 1] - top
            overlap = band[..., finished:, :]
            yield band[..., :finished, :]

    def _velocity(self, latent: Tensor, level: int, on_progress: Callable[[float], None]) -> Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.ends.visual_embeddings(latent.permute(0, 2, 3, 1).unsqueeze(1).to(torch.bfloat16))[0, 0].float()
            height, width = hidden.shape[:2]
            grid = Grid.of(height, width)
            rows = max(1, BAND_TOKENS // width)
            for index in range(len(LAYOUT)):
                if index == BRIDGE:
                    for part in hidden.split(rows):
                        part.add_(self.ends.bridge(part.to(torch.bfloat16)).float()).add_(self.ends.bridge_bias)
                block = empty_block(index, "cuda")
                self.weights.load(block, f"visual_transformer_blocks.{index}.")
                block(hidden, grid, level)
                on_progress((index + 1) / len(LAYOUT))
            time = self.ends.time_embed_table[level:level + 1]
            velocity = torch.cat([self.ends.out_layer(part[None, None], None, time) for part in hidden.split(rows)], dim=2)
        return velocity[:, 0].permute(0, 3, 1, 2).float()
