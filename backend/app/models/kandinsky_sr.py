"""Kandinsky ImageSR 2.0: a one-step 2x upscaler without prompt or seed, streamed from disk.

The network and its settings are ported from the MIT-licensed reference code,
copyright (c) 2026 kandinskylab and gen-ai-team (the licence text is the same as
this repository's LICENSE): https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0

The 7.4 GB transformer never stands in memory as a whole: one block at a time is
read from the weights file into the GPU, so FLUX.2 Klein stays loaded beside it.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType

import torch
from diffusers import AutoencoderKL
from diffusers.models.transformers.transformer_kandinsky import (
    Kandinsky5Attention,
    Kandinsky5FeedForward,
    Kandinsky5OutLayer,
    Kandinsky5RoPE3D,
    Kandinsky5VisualEmbeddings,
)
from huggingface_hub import snapshot_download
from torch import Tensor, nn

from ..config import settings

REPO = "kandinskylab/Kandinsky-ImageSR-2.0"
REVISION = "44f95143faaac940723baba66e82ad01e8f0cba7"
WEIGHTS = "transformer/diffusion_pytorch_model.safetensors"
# The network is made for one tile size: this many output pixels, 1/8 of it in latents.
TILE = 1024
LATENT_PATCHES = TILE // 16
BLOCKS = 50
# The noise levels the text-free weights hold tables for, and the one per detail level at 2x.
NOISE_LEVELS = (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885,
                0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38)
DETAIL_NOISE = (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.3)
MODEL_DIM, TIME_DIM, AXES = 2560, 512, (32, 48, 48)
PATCH = (1, 2, 2)
LATENT_CHANNELS = 16
ALIGNMENT = 64


class UpscaleBlock(nn.Module):
    """A Kandinsky 5 visual block whose time and (empty) text conditioning are looked up per noise level."""

    visual_modulation_table: Tensor
    xattn_bias_table: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("visual_modulation_table", torch.empty(len(NOISE_LEVELS), 6 * MODEL_DIM, dtype=torch.bfloat16))
        self.register_buffer("xattn_bias_table", torch.empty(len(NOISE_LEVELS), MODEL_DIM, dtype=torch.float32))
        self.self_attention_norm = nn.LayerNorm(MODEL_DIM, elementwise_affine=False)
        self.self_attention = Kandinsky5Attention(MODEL_DIM, sum(AXES)).to(torch.bfloat16)
        self.feed_forward_norm = nn.LayerNorm(MODEL_DIM, elementwise_affine=False)
        self.feed_forward = Kandinsky5FeedForward(MODEL_DIM, 4 * MODEL_DIM).to(torch.bfloat16)

    def forward(self, hidden: Tensor, rope: Tensor, level: int) -> Tensor:
        modulation = self.visual_modulation_table[level].float()
        shift, scale, gate, ff_shift, ff_scale, ff_gate = modulation.chunk(6)
        attended = self.self_attention((self.self_attention_norm(hidden.float()) * (scale + 1) + shift).type_as(hidden), rotary_emb=rope)
        hidden = (hidden.float() + gate * attended.float()).type_as(hidden)
        hidden = (hidden.float() + self.xattn_bias_table[level]).type_as(hidden)
        forwarded = self.feed_forward((self.feed_forward_norm(hidden.float()) * (ff_scale + 1) + ff_shift).type_as(hidden))
        return (hidden.float() + ff_gate * forwarded.float()).type_as(hidden)


class UpscaleEnds(nn.Module):
    """What comes before and after the blocks. These small weights stay loaded."""

    time_embed_table: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.visual_embeddings = Kandinsky5VisualEmbeddings(LATENT_CHANNELS, MODEL_DIM, PATCH).to(torch.bfloat16)
        self.out_layer = Kandinsky5OutLayer(MODEL_DIM, TIME_DIM, LATENT_CHANNELS, PATCH)
        self.out_layer.out_layer.to(torch.bfloat16)
        self.register_buffer("time_embed_table", torch.empty(len(NOISE_LEVELS), TIME_DIM))


class WeightsFile:
    """Reads tensors from a safetensors file into the GPU without keeping the file in memory."""

    def __init__(self, path: Path) -> None:
        self.file = path.open("rb", buffering=0)
        header_size = int.from_bytes(self.file.read(8), "little")
        self.header: dict[str, dict[str, object]] = json.loads(self.file.read(header_size))
        self.base = 8 + header_size
        self.buffers: list[Tensor] = []
        self.copied: list[torch.cuda.Event | None] = [None, None]
        self.turn = 0

    def load(self, module: nn.Module, prefix: str) -> None:
        """Fills the module's tensors. The copies queue behind GPU work that still uses the previous ones."""
        tensors = [(tensor, *self._span(prefix + name, tensor)) for name, tensor in module.state_dict().items()]
        self.turn = 1 - self.turn
        buffer = self._buffer(sum(-(-size // ALIGNMENT) * ALIGNMENT for _, _, size in tensors))
        view = memoryview(buffer.numpy())
        offset = 0
        for tensor, begin, size in tensors:
            self.file.seek(self.base + begin)
            if self.file.readinto(view[offset:offset + size]) != size:
                raise OSError("The upscaler's weights file is incomplete. Delete it from the Hugging Face cache and try again.")
            tensor.copy_(buffer[offset:offset + size].view(tensor.dtype).view(tensor.shape), non_blocking=True)
            offset += -(-size // ALIGNMENT) * ALIGNMENT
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

    def _buffer(self, size: int) -> Tensor:
        """The pinned buffer of this turn, once the GPU has copied what it held."""
        event = self.copied[self.turn]
        if event is not None:
            event.synchronize()
        if not self.buffers or self.buffers[0].numel() < size:
            for other in self.copied:
                if other is not None:
                    other.synchronize()
            self.buffers = [torch.empty(size, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        return self.buffers[self.turn]


class KandinskyUpscaler:
    """Upscales tiles of TILE / 2 pixels to TILE. Use as a context manager: it gives its memory back on exit."""

    def __init__(self) -> None:
        root = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=["transformer/*", "vae/*"], token=settings.huggingface_token))
        self.vae = AutoencoderKL.from_pretrained(root / "vae", dtype=torch.bfloat16).to("cuda").eval()
        self.weights = WeightsFile(root / WEIGHTS)
        with torch.device("cuda"):
            self.ends = UpscaleEnds().requires_grad_(False)
            self.block = UpscaleBlock().requires_grad_(False)
            positions = (torch.arange(1), torch.arange(LATENT_PATCHES), torch.arange(LATENT_PATCHES))
            self.rope = Kandinsky5RoPE3D(AXES)((1, 1, LATENT_PATCHES, LATENT_PATCHES), positions).flatten(1, 3)
        self.weights.load(self.ends, "")

    def __enter__(self) -> KandinskyUpscaler:
        return self

    def __exit__(self, _type: type[BaseException] | None, _error: BaseException | None, _trace: TracebackType | None) -> None:
        self.weights.close()
        del self.vae, self.ends, self.block, self.rope
        torch.cuda.empty_cache()
        # Pinned host blocks stay cached by PyTorch until released explicitly.
        torch._C._host_emptyCache()

    @torch.inference_mode()
    def upscale(self, tiles: Sequence[Tensor], detail: int, on_progress: Callable[[float], None]) -> list[Tensor]:
        """RGB tiles in 0..1, already enlarged to TILE, with their detail restored.

        Every block is read once and runs on all tiles, so more tiles per call means less reading.
        """
        noise = DETAIL_NOISE[detail]
        level = NOISE_LEVELS.index(noise)
        latents = [self._encode(tile) for tile in tiles]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            time = self.ends.time_embed_table[level:level + 1]
            hidden = [self.ends.visual_embeddings(latent.permute(0, 2, 3, 1).unsqueeze(1).to(torch.bfloat16)).flatten(1, 3) for latent in latents]
            for index in range(BLOCKS):
                self.weights.load(self.block, f"visual_transformer_blocks.{index}.")
                hidden = [self.block(item, self.rope, level) for item in hidden]
                on_progress(0.8 * (index + 1) / BLOCKS)
            velocities = [self.ends.out_layer(item.unflatten(1, (1, LATENT_PATCHES, LATENT_PATCHES)), None, time) for item in hidden]
        results = []
        for index, (latent, velocity) in enumerate(zip(latents, velocities, strict=True)):
            results.append(self._decode(latent - noise * velocity.squeeze(1).permute(0, 3, 1, 2).float()))
            on_progress(0.8 + 0.2 * (index + 1) / len(tiles))
        return results

    def _encode(self, pixels: Tensor) -> Tensor:
        encoded = self.vae.encode((pixels * 2 - 1).to("cuda", torch.bfloat16))
        return encoded.latent_dist.mode().float() * self.vae.config.scaling_factor

    def _decode(self, latent: Tensor) -> Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            decoded = self.vae.decode((latent / self.vae.config.scaling_factor).to(torch.bfloat16)).sample
        return ((decoded.float().clamp(-1, 1) + 1) / 2).cpu()
