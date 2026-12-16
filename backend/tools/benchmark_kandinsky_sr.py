"""Kandinsky ImageSR 2.0 against the frozen upscaling cohort, alone and beside Klein 9B.

Isolated research tool, not a MosImage provider. The pinned vendor code and BF16 weights live
under models/research-cache/kandinsky-imagesr2; the app environment is unchanged. The model is
one-step and has no seed: ``creativity`` 0..8 trades source fidelity against invented detail.

Run from backend/:
    .venv/Scripts/python.exe tools/benchmark_kandinsky_sr.py --stage standalone
    .venv/Scripts/python.exe tools/benchmark_kandinsky_sr.py --stage residency
    .venv/Scripts/python.exe tools/benchmark_kandinsky_sr.py --stage sheets
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import file_digest
from html import escape
import json
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING, Literal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
RESEARCH = ROOT / "models/research-cache/kandinsky-imagesr2"
sys.path.insert(0, str(RESEARCH / "src/src"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import psutil
import torch

from benchmark_upscale_fidelity import frozen_sources
from benchmark_upscalers import assert_api_unloaded, psnr

if TYPE_CHECKING:
    from kandinsky_image_sr import KandinskyImageSRPipeline

GIB = 2**30
OUTPUT = ROOT / "data/kandinsky-sr-2026-12-16"
SEEDVR2 = ROOT / "data/seedvr2-3b-2026-10-10/baseline"
SWINIR = ROOT / "data/upscale-fidelity-2026-10-10/swinir-light2"
CODE_COMMIT = "908daa1a26cf942b1ecb06a0b02cab5776e39bb6"
REVISION = "44f95143faaac940723baba66e82ad01e8f0cba7"
CAP_GIB = 12.0
CREATIVITIES = (0, 4, 8)
CASES = ("face", "portrait", "astronaut", "denim", "garden", "text")
BOXES: dict[str, tuple[int, int, int, int]] = {
    "face": (320, 75, 560, 315), "portrait": (150, 110, 350, 310),
    "astronaut": (160, 40, 320, 200), "denim": (150, 150, 350, 350),
    "garden": (360, 470, 560, 670), "text": (60, 430, 260, 630),
}

Operation = Literal["native", "reconstruct", "enhance", "native4"]
FACTORS: dict[Operation, int] = {"native": 2, "reconstruct": 2, "enhance": 1, "native4": 4}


@dataclass(frozen=True)
class Record:
    case: str
    operation: Operation
    creativity: int
    repeat: int
    input_size: tuple[int, int]
    output_size: tuple[int, int]
    seconds: float
    png_save_seconds: float
    peak_allocated_gib: float
    peak_reserved_gib: float
    rss_gib: float
    reference_psnr: float
    output_file: str


@dataclass(frozen=True)
class ResidencyResult:
    stage: str
    seconds: float
    current_allocated_gib: float
    peak_allocated_gib: float
    peak_reserved_gib: float
    rss_gib: float
    available_ram_gib: float
    transformer_identity: int


def rgb(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return source.convert("RGB")


def setup_gpu() -> None:
    """Cap PyTorch below CUDA's free figure, so over-budget runs fail instead of spilling to RAM."""
    assert_api_unloaded()
    free, total = torch.cuda.mem_get_info()
    budget = min(CAP_GIB * GIB, free - 1.25 * GIB)
    torch.cuda.set_per_process_memory_fraction(budget / total)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"GPU budget {budget / GIB:.2f} GiB; available RAM {psutil.virtual_memory().available / GIB:.2f} GiB", flush=True)


def load_pipeline() -> KandinskyImageSRPipeline:
    from kandinsky_image_sr import KandinskyImageSRPipeline
    pipe = KandinskyImageSRPipeline.from_pretrained(str(RESEARCH / "weights"), dtype=torch.bfloat16, local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def recipe() -> dict[str, object]:
    digests = {}
    for path in sorted((RESEARCH / "weights").glob("*/*.safetensors")):
        with path.open("rb") as source:
            digests[path.relative_to(RESEARCH / "weights").as_posix()] = file_digest(source, "sha256").hexdigest()
    return {"code_commit": CODE_COMMIT, "weights_revision": REVISION, "weights_sha256": digests, "dtype": "bfloat16",
            "attention": "sdpa", "tile": 1024, "overlap": 0.25, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}


def operations_for(case: str) -> list[tuple[Operation, int, int]]:
    plan: list[tuple[Operation, int, int]] = [
        (operation, creativity, 0) for operation in ("native", "reconstruct", "enhance") for creativity in CREATIVITIES]
    if case in ("face", "portrait", "astronaut"):
        plan.append(("native", 4, 1))
    if case in ("face", "astronaut"):
        plan.append(("native4", 4, 0))
    return plan


def run_standalone(cases: tuple[str, ...]) -> None:
    setup_gpu()
    sources = dict(frozen_sources(OUTPUT))
    start = time.perf_counter()
    pipe = load_pipeline().to("cuda")
    torch.cuda.synchronize()
    load_seconds = round(time.perf_counter() - start, 3)
    start = time.perf_counter()
    pipe(sources["portrait"], upscale_factor=2, creativity=4)
    first_seconds = round(time.perf_counter() - start, 3)
    print(f"load {load_seconds}s, first call {first_seconds}s", flush=True)
    header = recipe() | {"load_seconds": load_seconds, "first_call_seconds": first_seconds,
                         "resident_gib": round(torch.cuda.memory_allocated() / GIB, 3)}
    records: list[Record] = []
    for case in cases:
        reference = sources[case]
        for operation, creativity, repeat in operations_for(case):
            factor = FACTORS[operation]
            image = reference
            if operation == "reconstruct":
                image = reference.resize((reference.width // 2, reference.height // 2), Image.Resampling.LANCZOS)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = pipe(image, upscale_factor=factor, creativity=creativity).images[0]
            torch.cuda.synchronize()
            seconds = round(time.perf_counter() - start, 3)
            if result.size != (image.width * factor, image.height * factor):
                raise ValueError(f"Unexpected output size {result.size}")
            filename = f"{case}-{operation}-c{creativity}-r{repeat}.png"
            start = time.perf_counter()
            result.save(OUTPUT / filename)
            save_seconds = round(time.perf_counter() - start, 3)
            comparison = result if result.size == reference.size else result.resize(reference.size, Image.Resampling.LANCZOS)
            record = Record(case, operation, creativity, repeat, image.size, result.size, seconds, save_seconds,
                            round(torch.cuda.max_memory_allocated() / GIB, 3), round(torch.cuda.max_memory_reserved() / GIB, 3),
                            round(psutil.Process().memory_info().rss / GIB, 3), psnr(comparison, reference), filename)
            records.append(record)
            (OUTPUT / "results.json").write_text(json.dumps({"recipe": header, "measurements": [asdict(item) for item in records]}, indent=2) + "\n", encoding="utf-8")
            print(f"{case} {operation} c{creativity} r{repeat}: {seconds}s peak {record.peak_allocated_gib}/{record.peak_reserved_gib} GiB psnr {record.reference_psnr}", flush=True)
            if repeat and changed_pixels(OUTPUT / filename, OUTPUT / f"{case}-{operation}-c{creativity}-r0.png"):
                raise AssertionError(f"{case} is not deterministic")


def changed_pixels(first: Path, second: Path) -> int:
    return int(np.count_nonzero(np.any(np.asarray(rgb(first)) != np.asarray(rgb(second)), axis=2)))


class BlockStreamer:
    """Reads one transformer block at a time from the safetensors file into the GPU.

    Only two block-sized buffers are pinned. Diffusers' streamed group offload kept the weights
    in RAM and left 0.4 GiB free beside Klein 9B on a 32 GB machine in daily use.
    """

    def __init__(self, transformer: torch.nn.Module, weights: Path) -> None:
        self.file = weights.open("rb", buffering=0)
        header_size = int.from_bytes(self.file.read(8), "little")
        header = json.loads(self.file.read(header_size))
        self.base = 8 + header_size
        self.layouts: dict[torch.nn.Module, list[tuple[torch.Tensor, int, int]]] = {}
        blocks = transformer.visual_transformer_blocks
        for index, block in enumerate(blocks):
            layout = []
            for name, tensor in (*block.named_parameters(), *block.named_buffers()):
                begin, end = header[f"visual_transformer_blocks.{index}.{name}"]["data_offsets"]
                if end - begin != tensor.numel() * tensor.element_size():
                    raise ValueError(f"{name} was converted on load and cannot be streamed")
                layout.append((tensor, begin, end))
            self.layouts[block] = layout
            block.register_forward_pre_hook(self.load)
            block.register_forward_hook(self.release)
        size = max(sum(end - begin + 64 for _, begin, end in layout) for layout in self.layouts.values())
        self.buffers = [torch.empty(size, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.copied: list[torch.cuda.Event | None] = [None, None]
        self.turn = 0
        self.shapes = {tensor: tensor.shape for layout in self.layouts.values() for tensor, _, _ in layout}
        for child in transformer.children():
            if child is not blocks:
                child.to("cuda")
        transformer.time_embed_table = transformer.time_embed_table.to("cuda")
        for tensor in self.shapes:
            tensor.data = torch.empty(0, dtype=tensor.dtype)

    def load(self, block: torch.nn.Module, _inputs: tuple[object, ...]) -> None:
        slot = self.turn = 1 - self.turn
        copied = self.copied[slot]
        if copied is not None:
            copied.synchronize()
        buffer = self.buffers[slot]
        view = memoryview(buffer.numpy())
        offset = 0
        for tensor, begin, end in self.layouts[block]:
            size = end - begin
            self.file.seek(self.base + begin)
            if self.file.readinto(view[offset:offset + size]) != size:
                raise OSError("Short read from the transformer weights")
            staged = buffer[offset:offset + size].view(tensor.dtype).view(self.shapes[tensor])
            tensor.data = staged.to("cuda", non_blocking=True)
            offset += -(-size // 64) * 64
        self.copied[slot] = torch.cuda.Event()
        self.copied[slot].record()

    def release(self, block: torch.nn.Module, _inputs: tuple[object, ...], _output: object) -> None:
        for tensor, _, _ in self.layouts[block]:
            tensor.data = torch.empty(0, dtype=tensor.dtype)


def run_residency() -> None:
    """Klein 9B stays on the GPU; Kandinsky streams its blocks from disk for each tile."""
    from app.jobs import JobControl, JobManager
    from app.models.flux2_klein_nvfp4 import Flux2Klein9bNvfp4Provider
    from app.schemas import EditRequest

    setup_gpu()
    folder = OUTPUT / "residency"
    folder.mkdir(parents=True, exist_ok=True)
    provider = Flux2Klein9bNvfp4Provider()
    manager = JobManager()
    request = EditRequest(prompt="Keep the same man, face, red jacket and studio composition. Make the jacket a natural dark blue.", seed=7)
    source = ROOT / "benchmarks/fixtures/v2/man.png"
    results: list[ResidencyResult] = []

    def record(stage: str, start: float) -> None:
        torch.cuda.synchronize()
        item = ResidencyResult(stage, round(time.perf_counter() - start, 3), round(torch.cuda.memory_allocated() / GIB, 3),
                               round(torch.cuda.max_memory_allocated() / GIB, 3), round(torch.cuda.max_memory_reserved() / GIB, 3),
                               round(psutil.Process().memory_info().rss / GIB, 3), round(psutil.virtual_memory().available / GIB, 3),
                               id(provider._pipes["text-to-image"].transformer))
        results.append(item)
        (folder / "results.json").write_text(json.dumps([asdict(entry) for entry in results], indent=2) + "\n", encoding="utf-8")
        print(json.dumps(asdict(item)), flush=True)
        torch.cuda.reset_peak_memory_stats()
        if item.available_ram_gib < 1:
            raise RuntimeError(f"Only {item.available_ram_gib} GiB RAM left after {stage}")

    def edit(stage: str) -> None:
        start = time.perf_counter()

        def run(control: JobControl) -> None:
            provider.edit(request, source, folder / f"{stage}.png", control)

        job = manager.submit("edit", run)
        while not manager.wait_for_completion(job.id, 5):
            pass
        status = manager.status(job.id)
        if status is None or status.status != "completed":
            raise RuntimeError(status.error if status else "Missing job")
        record(stage, start)

    try:
        edit("klein-first-edit")
        edit("klein-warm-edit")
        torch.cuda.empty_cache()
        start = time.perf_counter()
        pipe = load_pipeline()
        BlockStreamer(pipe.transformer, next((RESEARCH / "weights/transformer").glob("*.safetensors")))
        pipe.vae.to("cuda")
        record("kandinsky-load-streamed", start)
        for case in ("portrait", "face", "face"):
            torch.cuda.empty_cache()
            start = time.perf_counter()
            output = pipe(rgb(OUTPUT / "assets" / f"{case}-reference.png"), upscale_factor=2, creativity=4).images[0]
            record(f"kandinsky-{case}-native-c4", start)
            output.save(folder / f"{case}-native-c4.png")
        torch.cuda.empty_cache()
        edit("klein-edit-after-kandinsky")
        checks = {"klein_changed_pixels": changed_pixels(folder / "klein-warm-edit.png", folder / "klein-edit-after-kandinsky.png"),
                  "face_changed_pixels_vs_standalone": changed_pixels(folder / "face-native-c4.png", OUTPUT / "face-native-c4-r0.png"),
                  "klein_transformer_reused": len({item.transformer_identity for item in results}) == 1}
        (folder / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
        print(checks, flush=True)
    finally:
        provider.unload()
        manager.shutdown()


def review(case: str, operation: Operation) -> str:
    """Identical source crops: source, the two earlier candidates, then Kandinsky at each level."""
    factor = FACTORS[operation]
    display = 2 if operation != "reconstruct" else 1
    reference = rgb(OUTPUT / "assets" / f"{case}-reference.png")
    entries = [("Source", reference)]
    if operation in ("native", "reconstruct"):
        entries += [("SwinIR Light", rgb(SWINIR / f"{case}-{operation}.png")),
                    ("SeedVR2 3B", rgb(SEEDVR2 / f"{case}-{operation}-seed7-r0.png"))]
    entries += [(f"Kandinsky c{level}", rgb(OUTPUT / f"{case}-{operation}-c{level}-r0.png")) for level in CREATIVITIES]
    box = BOXES[case]
    side = (box[2] - box[0]) * 2
    columns = 3
    rows = -(-len(entries) // columns)
    sheet = Image.new("RGB", (side * columns, (side + 30) * rows), "#1b1e21")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 15)
    for index, (label, image) in enumerate(entries):
        scale = image.width / reference.width
        crop = image.crop(tuple(round(value * scale) for value in box)).resize((side, side), Image.Resampling.NEAREST)
        left, top = index % columns * side, index // columns * (side + 30)
        draw.text((left + 8, top + 5), label, fill="white", font=font)
        sheet.paste(crop, (left, top + 30))
    filename = f"{case}-{operation}-review.png"
    sheet.save(OUTPUT / filename)
    print(filename, f"x{factor}, shown at {display}x", flush=True)
    return filename


def build_sheets(cases: tuple[str, ...]) -> None:
    sections = []
    for operation in ("native", "enhance", "reconstruct"):
        sections.append(f"<h2>{escape(operation)}</h2>")
        for case in cases:
            links = " · ".join(f'<a href="{case}-{operation}-c{level}-r0.png">c{level} full PNG</a>' for level in CREATIVITIES)
            sections.append(f'<h3>{escape(case)}</h3><p>{links}</p><img src="{review(case, operation)}" alt="Matched crops of {escape(case)}">')
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Kandinsky ImageSR 2.0 review</title>
<style>body{font:16px system-ui;background:#171a1d;color:#eee;margin:28px}a{color:#9fcfff}img{display:block;max-width:100%;height:auto}h2{margin-top:44px}p{max-width:1100px;line-height:1.5}</style>
<h1>Kandinsky ImageSR 2.0</h1><p>Native: the original enlarged 2x, without ground truth. Enhance: detail at the original size. Reconstruction: the source reduced 2x before recovery. c0 stays closest to the source, c4 is the vendor default, c8 invents the most.</p>""" + "\n".join(sections) + "</html>"
    (OUTPUT / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("standalone", "residency", "sheets"), required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cases = tuple(args.cases)
    if args.stage == "standalone":
        run_standalone(cases)
    elif args.stage == "residency":
        run_residency()
    else:
        build_sheets(cases)


if __name__ == "__main__":
    main()
