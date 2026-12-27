"""Steppe-Flux.2 (192M latent upscaler) against Kandinsky ImageSR 2.0 Flash behind Export at 2x.

Isolated research tool, not a MosImage provider. Same frozen sources, crops and GPU limits as
``benchmark_kandinsky_flash.py``. Steppe enlarges latents of the FLUX.2 VAE, so a picture is
encoded and decoded with the VAE that Klein already keeps loaded. The pinned vendor code and
weights live under models/research-cache/steppe.

Run from backend/, one stage at a time:
    .venv/Scripts/python.exe tools/benchmark_steppe.py --stage standalone
    .venv/Scripts/python.exe tools/benchmark_steppe.py --stage residency
    .venv/Scripts/python.exe tools/benchmark_steppe.py --stage sheets
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import psutil
import torch

from benchmark_kandinsky_sr import BOXES, CASES, GIB, ROOT, changed_pixels, rgb, setup_gpu
from benchmark_upscale_fidelity import frozen_sources
from benchmark_upscalers import psnr

RESEARCH = ROOT / "models/research-cache/steppe"
sys.path.insert(0, str(RESEARCH / "src"))

from app.models.kandinsky_sr import LATENT, Enlarged, tile_starts, tile_weights, with_colours_of  # noqa: E402
from steppe import SteppeUpscaler, UpscaleSettings, estimate_hff, load_upscaler_file  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator

    from diffusers import AutoencoderKLFlux2

OUTPUT = ROOT / "data/steppe-2026-12-27"
FLASH = ROOT / "data/kandinsky-flash-2026-12-23"
CODE_COMMIT = "cc222d13a104fa80c2729422766076dccc12e586"
REVISION = "ed6867c62927f79fc6d1d5b3ab0aad33d1e2aa71"
WEIGHTS = RESEARCH / "weights/steppe_flux_2_200M_1step.safetensors"
AUTO = -1.0
Operation = Literal["native", "reconstruct"]
# The vendor recommends 0.9; -1 lets the model choose how much fine detail to add.
PLAN: tuple[tuple[Operation, float], ...] = (
    ("native", AUTO), ("native", 0.7), ("native", 0.9), ("reconstruct", AUTO), ("reconstruct", 0.9))


@dataclass(frozen=True)
class Record:
    case: str
    operation: Operation
    hff: float
    output_size: tuple[int, int]
    seconds: float
    repeat_seconds: float
    repeat_identical: bool
    peak_allocated_gib: float
    peak_reserved_gib: float
    reference_psnr: float
    vae_only_psnr: float
    measured_hff: float
    source_hff: float


@dataclass(frozen=True)
class Stage:
    stage: str
    seconds: float
    current_allocated_gib: float
    peak_allocated_gib: float
    peak_reserved_gib: float
    available_ram_gib: float


def label(hff: float) -> str:
    return "auto" if hff == AUTO else f"h{round(hff * 100)}"


def pixels(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)[None]


def picture(tensor: torch.Tensor) -> Image.Image:
    values = ((tensor[0].float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return Image.fromarray(values.permute(1, 2, 0).cpu().numpy())


def measured_hff(image: Image.Image) -> float:
    return round(float(estimate_hff(pixels(image).float() / 255)[0]), 3)


class LatentUpscale:
    """Pixels to packed, normalized FLUX.2 latents, through Steppe, and back to pixels."""

    def __init__(self, vae: AutoencoderKLFlux2, upscaler: SteppeUpscaler) -> None:
        self.vae, self.upscaler = vae, upscaler
        self.mean = vae.bn.running_mean.float().view(1, -1, 1, 1).cuda()
        self.std = torch.sqrt(vae.bn.running_var.float().view(1, -1, 1, 1) + vae.config.batch_norm_eps).cuda()

    @torch.no_grad()
    def encode(self, image: Image.Image) -> torch.Tensor:
        if image.width % 16 or image.height % 16:
            raise ValueError(f"Sides must be divisible by 16, got {image.size}")
        source = pixels(image).cuda().to(self.vae.dtype) / 127.5 - 1
        latents = self.vae.encode(source).latent_dist.mode().float()
        packed = torch.nn.functional.pixel_unshuffle(latents, 2)
        return (packed - self.mean) / self.std

    @torch.no_grad()
    def decode(self, packed: torch.Tensor) -> Image.Image:
        latents = torch.nn.functional.pixel_shuffle(packed.cuda() * self.std + self.mean, 2)
        return picture(self.vae.decode(latents.to(self.vae.dtype)).sample)

    @torch.no_grad()
    def _bands(self, packed: torch.Tensor) -> Iterator[torch.Tensor]:
        """Export's own tiles with soft overlaps: diffusers' tiles leave shifts in colour that Export removes."""
        latents = torch.nn.functional.pixel_shuffle(packed.cuda() * self.std + self.mean, 2)
        full_height, full_width = (side * LATENT for side in latents.shape[-2:])
        (rows, tile_height), (columns, tile_width) = tile_starts(full_height), tile_starts(full_width)
        row_weights, column_weights = tile_weights(rows, tile_height, full_height), tile_weights(columns, tile_width, full_width)
        overlap = torch.empty((1, 3, 0, full_width), device="cuda")
        for row, top in enumerate(rows):
            band = torch.zeros((1, 3, tile_height, full_width), device="cuda")
            for column, left in enumerate(columns):
                tile = latents[..., top // LATENT:(top + tile_height) // LATENT, left // LATENT:(left + tile_width) // LATENT]
                decoded = self.vae.decode(tile.to(self.vae.dtype)).sample
                band[..., left:left + tile_width] += (decoded.float().clamp(-1, 1) + 1) / 2 * column_weights[column]
            band *= row_weights[row][:, None]
            band[..., :overlap.shape[2], :] += overlap
            finished = tile_height if row == len(rows) - 1 else rows[row + 1] - top
            overlap = band[..., finished:, :]
            yield band[..., :finished, :]

    def __call__(self, image: Image.Image, hff: float) -> Image.Image:
        upscaled = self.upscaler.upscale(self.encode(image), UpscaleSettings(hff=hff, guidance=1.0, seed=0))
        torch.cuda.empty_cache()
        return Image.fromarray(with_colours_of(Enlarged(np.array(image)), self._bands(upscaled)))


def load_steppe() -> SteppeUpscaler:
    upscaler = load_upscaler_file(str(WEIGHTS))
    upscaler.model.to("cuda")
    return upscaler


def load_vae() -> AutoencoderKLFlux2:
    from diffusers import AutoencoderKLFlux2

    from app.models.flux2_klein_nvfp4 import Flux2Klein9bNvfp4Provider as Klein

    vae = AutoencoderKLFlux2.from_pretrained(Klein.base_repo, revision=Klein.base_revision, subfolder="vae",
                                             torch_dtype=torch.bfloat16, local_files_only=True)
    vae.enable_tiling()
    return vae.to("cuda")


def run_standalone(cases: tuple[str, ...]) -> None:
    setup_gpu()
    sources = dict(frozen_sources(OUTPUT))
    vae = load_vae()
    start = time.perf_counter()
    upscale = LatentUpscale(vae, load_steppe())
    torch.cuda.synchronize()
    load_seconds = round(time.perf_counter() - start, 3)
    upscale(sources["portrait"], AUTO)
    print(f"load {load_seconds}s, resident {torch.cuda.memory_allocated() / GIB:.2f} GiB", flush=True)
    results = OUTPUT / "results.json"
    records: dict[str, dict[str, object]] = json.loads(results.read_text(encoding="utf-8")) if results.exists() else {}
    for case in cases:
        reference = sources[case]
        # What the FLUX.2 VAE alone costs, without any enlargement.
        vae_only = psnr(upscale.decode(upscale.encode(reference)), reference)
        for operation, hff in PLAN:
            image = reference if operation == "native" else reference.resize((reference.width // 2, reference.height // 2), Image.Resampling.LANCZOS)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            times, outputs = [], []
            for _ in range(2):
                start = time.perf_counter()
                outputs.append(upscale(image, hff))
                times.append(round(time.perf_counter() - start, 3))
            name = f"{case}-{operation}-{label(hff)}"
            outputs[0].save(OUTPUT / f"{name}.png")
            comparison = outputs[0] if outputs[0].size == reference.size else outputs[0].resize(reference.size, Image.Resampling.LANCZOS)
            record = Record(case, operation, hff, outputs[0].size, times[0], times[1], outputs[0].tobytes() == outputs[1].tobytes(),
                            round(torch.cuda.max_memory_allocated() / GIB, 3), round(torch.cuda.max_memory_reserved() / GIB, 3),
                            psnr(comparison, reference), vae_only, measured_hff(outputs[0]), measured_hff(reference))
            records[name] = asdict(record) | {"load_seconds": load_seconds}
            results.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
            print(name, record.output_size, times, f"same {record.repeat_identical} peak {record.peak_allocated_gib}/{record.peak_reserved_gib}",
                  f"psnr {record.reference_psnr} (vae {vae_only}) hff {record.measured_hff} (source {record.source_hff})", flush=True)


def run_residency() -> None:
    """Export's own Flash route and Steppe beside the same loaded Klein 9B, in one session."""
    from app.jobs import JobControl, JobManager
    from app.models.flux2_klein_nvfp4 import Flux2Klein9bNvfp4Provider
    from app.schemas import EditRequest
    from app.upscale import upscale_picture

    setup_gpu()
    folder = OUTPUT / "residency"
    folder.mkdir(parents=True, exist_ok=True)
    provider = Flux2Klein9bNvfp4Provider()
    manager = JobManager()
    request = EditRequest(prompt="Keep the same man, face, red jacket and studio composition. Make the jacket a natural dark blue.", seed=7)
    stages: list[Stage] = []

    def record(stage: str, start: float) -> None:
        torch.cuda.synchronize()
        item = Stage(stage, round(time.perf_counter() - start, 3), *(round(value / GIB, 3) for value in (
            torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), psutil.virtual_memory().available)))
        stages.append(item)
        (folder / "results.json").write_text(json.dumps([asdict(entry) for entry in stages], indent=2) + "\n", encoding="utf-8")
        print(json.dumps(asdict(item)), flush=True)
        torch.cuda.reset_peak_memory_stats()
        if item.available_ram_gib < 1:
            raise RuntimeError(f"Only {item.available_ram_gib} GiB RAM left after {stage}")

    def job(stage: str, work: object) -> None:
        assert callable(work)
        start = time.perf_counter()
        submitted = manager.submit("edit", work)
        while not manager.wait_for_completion(submitted.id, 5):
            pass
        status = manager.status(submitted.id)
        if status is None or status.status != "completed":
            raise RuntimeError(status.error if status else "Missing job")
        record(stage, start)

    def edit(name: str) -> None:
        job(name, lambda control: provider.edit(request, ROOT / "benchmarks/fixtures/v2/man.png", folder / f"{name}.png", control) and None)

    try:
        edit("klein-first-edit")
        edit("klein-before")
        for case in ("portrait", "face"):
            source = rgb(OUTPUT / "assets" / f"{case}-reference.png")

            def flash(control: JobControl) -> None:
                upscale_picture(source, 2, control).save(folder / f"{case}-flash.png")

            for turn in (1, 2):
                job(f"flash-app-{case}-{turn}", flash)
        torch.cuda.empty_cache()
        klein = next(iter(provider._pipes.values()))
        start = time.perf_counter()
        upscale = LatentUpscale(klein.vae, load_steppe())
        record("steppe-load", start)
        largest = rgb(OUTPUT / "assets/garden-reference.png").resize((4096, 4096), Image.Resampling.LANCZOS)
        for case, source in (("portrait", rgb(OUTPUT / "assets/portrait-reference.png")),
                             ("face", rgb(OUTPUT / "assets/face-reference.png")), ("largest", largest)):
            for turn in (1, 2):
                torch.cuda.empty_cache()
                start = time.perf_counter()
                upscale(source, 0.9).save(folder / f"{case}-steppe.png", compress_level=1)
                record(f"steppe-{case}-{turn}", start)
        torch.cuda.empty_cache()
        edit("klein-after-steppe")
        checks = {"klein_changed_pixels": changed_pixels(folder / "klein-before.png", folder / "klein-after-steppe.png"),
                  "face_changed_pixels_vs_standalone": changed_pixels(folder / "face-steppe.png", OUTPUT / "face-native-h90.png")}
        (folder / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
        print(checks, flush=True)
    finally:
        provider.unload()
        manager.shutdown()


def build_sheets(cases: tuple[str, ...]) -> None:
    """Two rows of three matched crops at the pixels of the 2x result."""
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 18)
    for case in cases:
        reference = rgb(OUTPUT / "assets" / f"{case}-reference.png")
        entries = [("Source", reference)]
        entries += [(f"Flash (Export now), detail {level}", rgb(FLASH / f"{case}-native-c{level}.png")) for level in (2, 4)]
        entries += [(f"Steppe, detail {name}", rgb(OUTPUT / f"{case}-native-{file}.png")) for name, file in (("auto", "auto"), ("0.7", "h70"), ("0.9", "h90"))]
        box = BOXES[case]
        side = (box[2] - box[0]) * 3
        sheet = Image.new("RGB", (side * 3, (side + 34) * 2), "#1b1e21")
        draw = ImageDraw.Draw(sheet)
        for index, (text, image) in enumerate(entries):
            left, top = index % 3 * side, index // 3 * (side + 34)
            scale = image.width / reference.width
            crop = image.crop(tuple(round(value * scale) for value in box)).resize((side, side), Image.Resampling.BICUBIC)
            draw.text((left + 8, top + 5), text, fill="white", font=font)
            sheet.paste(crop, (left, top + 34))
        sheet.save(OUTPUT / f"{case}-review.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("standalone", "residency", "sheets"), required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    (OUTPUT / "assets").mkdir(parents=True, exist_ok=True)
    if args.stage == "standalone":
        run_standalone(tuple(args.cases))
    elif args.stage == "residency":
        run_residency()
    else:
        build_sheets(tuple(args.cases))


if __name__ == "__main__":
    main()
