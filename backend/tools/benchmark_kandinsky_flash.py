"""Kandinsky ImageSR 2.0 Flash (2B) against the 4B model that Export at 2x uses.

Isolated research tool, not a MosImage provider. Same frozen sources, crops and GPU limits as
``benchmark_kandinsky_sr.py``. The pinned vendor code and weights live under
models/research-cache/kandinsky-flash. NATTEN has no Windows wheel, so this measures the
vendor's own PyTorch fallback for neighborhood attention.

Run from backend/, one stage at a time (each takes about a minute):
    .venv/Scripts/python.exe tools/benchmark_kandinsky_flash.py --stage standalone --cases face portrait astronaut
    .venv/Scripts/python.exe tools/benchmark_kandinsky_flash.py --stage standalone --cases denim garden text
    .venv/Scripts/python.exe tools/benchmark_kandinsky_flash.py --stage residency
    .venv/Scripts/python.exe tools/benchmark_kandinsky_flash.py --stage sheets
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Literal
import warnings

from PIL import Image, ImageDraw, ImageFont
import psutil
import torch

from benchmark_kandinsky_sr import BOXES, CASES, GIB, BlockStreamer, OUTPUT as ORIGINAL, ROOT, changed_pixels, rgb, setup_gpu
from benchmark_upscale_fidelity import frozen_sources
from benchmark_upscalers import psnr

RESEARCH = ROOT / "models/research-cache/kandinsky-flash"
# Ahead of the 4B benchmark's older checkout, which has no Flash support.
sys.path.insert(0, str(RESEARCH / "src/src"))

if TYPE_CHECKING:
    from collections.abc import Iterator

    from kandinsky_image_sr import KandinskyImageSRPipeline

OUTPUT = ROOT / "data/kandinsky-flash-2026-12-23"
CODE_COMMIT = "f8119222e190be41486adda7c5153751c198ff39"
REVISION = "18fa6a871d88c80bc02c92cfe36e8d8eaf98bff6"
Operation = Literal["native", "reconstruct"]
# Detail 2 is where Export starts; 0 and 4 are the levels with 4B reconstruction figures.
PLAN: tuple[tuple[Operation, int], ...] = (("native", 2), ("native", 4), ("reconstruct", 0), ("reconstruct", 4))


@dataclass(frozen=True)
class Record:
    case: str
    operation: Operation
    creativity: int
    output_size: tuple[int, int]
    seconds: float
    repeat_seconds: float
    repeat_identical: bool
    peak_allocated_gib: float
    peak_reserved_gib: float
    reference_psnr: float
    original_4b_psnr: float | None


@dataclass(frozen=True)
class Stage:
    stage: str
    seconds: float
    current_allocated_gib: float
    peak_allocated_gib: float
    peak_reserved_gib: float
    available_ram_gib: float


class StreamedBlocks(torch.nn.ModuleList):
    """Hands out one block at a time with its weights on the GPU.

    Flash reads the weights from each block itself instead of calling it, so the forward hooks
    that ``BlockStreamer`` sets never fire.
    """

    streamer: BlockStreamer

    def __iter__(self) -> Iterator[torch.nn.Module]:
        for block in super().__iter__():
            self.streamer.load(block, ())
            yield block
            self.streamer.release(block, (), None)


def load_flash(streamed: bool = False) -> KandinskyImageSRPipeline:
    from kandinsky_image_sr import KandinskyImageSRPipeline

    # Triton is Linux-only here, and the fused kernels need it.
    warnings.filterwarnings("once", message="NATTEN unavailable")
    pipe = KandinskyImageSRPipeline.from_pretrained(str(RESEARCH / "weights"), dtype=torch.bfloat16, local_files_only=True)
    pipe.transformer.use_fused = False
    pipe.set_progress_bar_config(disable=True)
    if not streamed:
        return pipe.to("cuda")
    transformer = pipe.transformer
    for block in transformer.visual_transformer_blocks:
        # Stored in float32 and rounded to bfloat16 by the vendor's loader; streamed as stored.
        for norm in (block.self_attention.query_norm, block.self_attention.key_norm):
            norm.float()
    streamer = BlockStreamer(transformer, RESEARCH / "weights/transformer/diffusion_pytorch_model.safetensors")
    for name, tensor in (*transformer.named_parameters(recurse=False), *transformer.named_buffers(recurse=False)):
        tensor.data = tensor.data.to("cuda")
    blocks = StreamedBlocks(list(transformer.visual_transformer_blocks))
    blocks.streamer = streamer
    transformer.visual_transformer_blocks = blocks
    pipe.vae.to("cuda")
    return pipe


def original_psnr() -> dict[tuple[str, str, int], float]:
    measurements = json.loads((ORIGINAL / "results.json").read_text(encoding="utf-8"))["measurements"]
    return {(item["case"], item["operation"], item["creativity"]): item["reference_psnr"] for item in measurements if item["repeat"] == 0}


def run_standalone(cases: tuple[str, ...]) -> None:
    setup_gpu()
    sources = dict(frozen_sources(OUTPUT))
    earlier = original_psnr()
    start = time.perf_counter()
    pipe = load_flash()
    torch.cuda.synchronize()
    load_seconds = round(time.perf_counter() - start, 3)
    pipe(sources["portrait"], upscale_factor=2, creativity=4)
    print(f"load {load_seconds}s, resident {torch.cuda.memory_allocated() / GIB:.2f} GiB", flush=True)
    results = OUTPUT / "results.json"
    records: dict[str, dict[str, object]] = json.loads(results.read_text(encoding="utf-8")) if results.exists() else {}
    for case in cases:
        for operation, creativity in PLAN:
            reference = sources[case]
            image = reference if operation == "native" else reference.resize((reference.width // 2, reference.height // 2), Image.Resampling.LANCZOS)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            times, outputs = [], []
            for _ in range(2):
                start = time.perf_counter()
                outputs.append(pipe(image, upscale_factor=2, creativity=creativity).images[0])
                torch.cuda.synchronize()
                times.append(round(time.perf_counter() - start, 3))
            name = f"{case}-{operation}-c{creativity}"
            outputs[0].save(OUTPUT / f"{name}.png")
            comparison = outputs[0] if outputs[0].size == reference.size else outputs[0].resize(reference.size, Image.Resampling.LANCZOS)
            record = Record(case, operation, creativity, outputs[0].size, times[0], times[1], outputs[0].tobytes() == outputs[1].tobytes(),
                            round(torch.cuda.max_memory_allocated() / GIB, 3), round(torch.cuda.max_memory_reserved() / GIB, 3),
                            psnr(comparison, reference), earlier.get((case, operation, creativity)))
            records[name] = asdict(record) | {"load_seconds": load_seconds}
            results.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
            print(name, record.output_size, times, f"peak {record.peak_allocated_gib}/{record.peak_reserved_gib} psnr {record.reference_psnr} (4B {record.original_4b_psnr})", flush=True)


def run_residency() -> None:
    """Export's own 4B route and Flash, both streamed from disk, beside the same loaded Klein 9B.

    Fully loaded, Flash runs out of the 12 GiB budget here: Klein, its own 3.8 GiB and the VAE's
    working memory do not fit together (residency/results-fully-loaded-oom.json).
    """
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
            def original(control: JobControl) -> None:
                upscale_picture(source, 2, control).save(folder / f"{case}-4b.png")
            job(f"4b-app-{case}", original)
        torch.cuda.empty_cache()
        start = time.perf_counter()
        pipe = load_flash(streamed=True)
        record("flash-load-streamed", start)
        for case in ("portrait", "face"):
            source = rgb(OUTPUT / "assets" / f"{case}-reference.png")
            for turn in (1, 2):
                torch.cuda.empty_cache()
                start = time.perf_counter()
                output = pipe(source, upscale_factor=2, creativity=2).images[0]
                output.save(folder / f"{case}-flash.png")
                record(f"flash-{case}-{turn}", start)
        torch.cuda.empty_cache()
        edit("klein-after-flash")
        checks = {"klein_changed_pixels": changed_pixels(folder / "klein-before.png", folder / "klein-after-flash.png"),
                  "face_changed_pixels_vs_standalone": changed_pixels(folder / "face-flash.png", OUTPUT / "face-native-c2.png")}
        (folder / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
        print(checks, flush=True)
    finally:
        provider.unload()
        manager.shutdown()


def build_sheets(cases: tuple[str, ...]) -> None:
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 15)
    for case in cases:
        reference = rgb(OUTPUT / "assets" / f"{case}-reference.png")
        entries = [("Source", reference)]
        for level in (2, 4):
            original = ORIGINAL / f"{case}-native-c{level}-r0.png"
            if original.exists():
                entries.append((f"4B detail {level}", rgb(original)))
            entries.append((f"Flash detail {level}", rgb(OUTPUT / f"{case}-native-c{level}.png")))
        box = BOXES[case]
        side = (box[2] - box[0]) * 2
        sheet = Image.new("RGB", (side * len(entries), side + 30), "#1b1e21")
        draw = ImageDraw.Draw(sheet)
        for index, (label, image) in enumerate(entries):
            scale = image.width / reference.width
            crop = image.crop(tuple(round(value * scale) for value in box)).resize((side, side), Image.Resampling.NEAREST)
            draw.text((index * side + 8, 5), label, fill="white", font=font)
            sheet.paste(crop, (index * side, 30))
        sheet.save(OUTPUT / f"{case}-review.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("standalone", "residency", "sheets"), required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "standalone":
        run_standalone(tuple(args.cases))
    elif args.stage == "residency":
        run_residency()
    else:
        build_sheets(tuple(args.cases))


if __name__ == "__main__":
    main()
