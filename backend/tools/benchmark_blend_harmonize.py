"""Blend in with the RMSharmonize LoRA against Blend in as it is, on Klein 9B.

Isolated research tool. Cutouts from other pictures are pasted into the frozen scenes, then each
arm runs the app's own crop, inpaint and compositing steps with the footprint mask Blend in draws.
The LoRA stays under models/research-cache/rmsharmonize; the user's LoRA folder is not touched.

Run from backend/:
    .venv/Scripts/python.exe tools/benchmark_blend_harmonize.py --stage prepare
    .venv/Scripts/python.exe tools/benchmark_blend_harmonize.py --stage render --seed 7
    .venv/Scripts/python.exe tools/benchmark_blend_harmonize.py --stage render --seed 42
    .venv/Scripts/python.exe tools/benchmark_blend_harmonize.py --stage sheets
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "models/research-cache/rmsharmonize"
# Read by the app's settings on import.
os.environ["MOSIMAGE_LORA_DIR"] = str(RESEARCH)
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

OUTPUT = ROOT / "data/blend-harmonize-2026-12-23"
SCENES = ROOT / "benchmarks/fixtures/v1"
CUTOUTS = ROOT / "data/cutout-benchmark-2026-11-20/baseline"
LORA = "flux2_klein_rmsharmonize"
LORA_REVISION = "e7d2857e65d5e67b811d5b3ad1c4ce930dc3deb6"
CAP_GIB = 12.0
GIB = 2**30
# BLEND_PROMPT in frontend/src/App.tsx and BLEND_STRENGTH in frontend/src/generation/submission.ts.
APP_PROMPT = ("Blend it naturally into the scene: match the lighting, colours, shadows, reflections, perspective and grain,"
              " so it looks photographed here. Keep its shape and details.")
APP_STRENGTH = 0.6
TRAINED_PROMPT = "Organically integrate the {subject} into the scene. Preserve the existing composition, object placement, and surroundings."


@dataclass(frozen=True)
class Case:
    name: str
    scene: str
    cutout: str
    subject: str
    height: int
    # Where the middle of the object's bottom edge stands.
    foot: tuple[int, int]
    night: bool = False


@dataclass(frozen=True)
class Arm:
    name: str
    lora: bool
    strength: float
    trained_prompt: bool
    # Which of the areas `prepare` makes.
    area: Literal["mask", "mask-wide", "mask-medium", "mask-low"]


CASES = (
    Case("anna-street", "architecture", "anna-auto", "woman", 760, (640, 1205)),
    Case("anna-night", "architecture", "anna-auto", "woman", 760, (640, 1205), night=True),
    Case("man-garden", "garden", "man-auto", "man", 430, (1010, 650)),
    Case("mug-counter", "kitchen", "mug-text", "yellow mug", 330, (330, 850)),
    Case("ball-counter", "kitchen", "sphere-text", "terracotta ball", 210, (400, 900)),
)
# Without a LoRA first, so it is attached once.
ARMS = (
    Arm("app", False, APP_STRENGTH, False, "mask"),
    Arm("plain-full", False, 1.0, True, "mask"),
    # The wider mask on its own, so its effect is not credited to the LoRA.
    Arm("app-wide", False, APP_STRENGTH, False, "mask-wide"),
    Arm("plain-full-wide", False, 1.0, True, "mask-wide"),
    Arm("lora-0.6", True, APP_STRENGTH, True, "mask"),
    Arm("lora-full", True, 1.0, True, "mask"),
    Arm("lora-0.6-wide", True, APP_STRENGTH, True, "mask-wide"),
    Arm("lora-full-wide", True, 1.0, True, "mask-wide"),
)
# Shapes for the wider area, to relight less of the scene around the object.
SHAPES = (Arm("app-medium", False, APP_STRENGTH, False, "mask-medium"), Arm("app-low", False, APP_STRENGTH, False, "mask-low"))


def footprint(alpha: Image.Image, grow: float, soften: float) -> Image.Image:
    """The area Blend in used before this evaluation."""
    grown = alpha.filter(ImageFilter.GaussianBlur(grow / 2)).point(lambda value: 255 if value > 8 else 0)
    return grown.filter(ImageFilter.GaussianBlur(soften))


def staged_footprint(alpha: Image.Image, grow: float, drop: float) -> Image.Image:
    """`footprintPixels` in frontend/src/layers/bitmaps.ts: grown in small steps first, so thin parts are not blurred away, and moved down by `drop`."""
    grown = alpha.point(lambda value: 255 if value > 8 else 0)
    for share in (0.125, 0.125, 0.25, 0.5):
        grown = grown.filter(ImageFilter.GaussianBlur(grow * share / 2)).point(lambda value: 255 if value > 8 else 0)
    lowered = Image.new("L", grown.size)
    lowered.paste(grown, (0, round(drop)))
    return lowered


def prepare() -> None:
    folder = OUTPUT / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        scene = Image.open(SCENES / f"{case.scene}.png").convert("RGB")
        if case.night:
            # A dusk grade: the pasted studio light has to change most here.
            graded = (np.asarray(scene, dtype=np.float32) / 255) ** 1.5 * np.array([0.42, 0.5, 0.72], dtype=np.float32)
            scene = Image.fromarray((graded * 255).round().astype(np.uint8))
        cutout = Image.open(CUTOUTS / f"{case.cutout}-cutout.png").convert("RGBA")
        cutout = cutout.crop(cutout.getchannel("A").point(lambda value: 255 if value > 8 else 0).getbbox())
        size = (round(cutout.width * case.height / cutout.height), case.height)
        layer = Image.new("RGBA", scene.size)
        layer.paste(cutout.resize(size, Image.Resampling.LANCZOS), (case.foot[0] - size[0] // 2, case.foot[1] - size[1]))
        alpha = layer.getchannel("A")
        composite = scene.convert("RGBA")
        composite.alpha_composite(layer)
        grow = round(min(48, max(8, max(size) * 0.06)))
        composite.convert("RGB").save(folder / f"{case.name}.png")
        alpha.save(folder / f"{case.name}-alpha.png")
        footprint(alpha, grow, grow / 2).save(folder / f"{case.name}-mask.png")
        # Room for a shadow, as if the user had widened the area with the brush.
        footprint(alpha, grow * 3.5, grow / 2).save(folder / f"{case.name}-mask-wide.png")
        reach = max(size)
        staged_footprint(alpha, reach * 0.12, 0).filter(ImageFilter.GaussianBlur(grow / 2)).save(folder / f"{case.name}-mask-medium.png")
        low = ImageChops.lighter(staged_footprint(alpha, reach * 0.15, reach * 0.09), staged_footprint(alpha, reach * 0.06, 0))
        low.filter(ImageFilter.GaussianBlur(grow / 2)).save(folder / f"{case.name}-mask-low.png")
    sheet = Image.new("RGB", (420 * len(CASES), 840))
    for index, case in enumerate(CASES):
        sheet.paste(Image.open(folder / f"{case.name}.png").resize((420, 420)), (index * 420, 0))
        sheet.paste(Image.open(folder / f"{case.name}-mask-wide.png").convert("RGB").resize((420, 420)), (index * 420, 420))
    sheet.save(OUTPUT / "inputs.jpg", quality=88)


def structure_kept(before: Image.Image, after: Image.Image, alpha: Image.Image) -> float:
    """Correlation of luminance edges well inside the object: 1 keeps every edge, whatever the light."""
    inside = np.asarray(alpha.filter(ImageFilter.MinFilter(9))) > 250
    edges = []
    for image in (before, after):
        values = np.log1p(np.asarray(image.convert("L").filter(ImageFilter.GaussianBlur(1)), dtype=np.float32))
        edges.append(np.concatenate([gradient[inside] for gradient in np.gradient(values)]))
    return round(float(np.corrcoef(edges[0], edges[1])[0, 1]), 3)


def render(seed: int, names: tuple[str, ...], arms: tuple[str, ...]) -> None:
    from benchmark_upscalers import assert_api_unloaded
    from app.compositing import INPAINT_GENERATION_OVERLAP, prepare_inpaint_workspace
    from app.config import settings
    from app.jobs import JobControl, JobManager
    from app.models.flux2_klein_nvfp4 import Flux2Klein9bNvfp4Provider
    from app.runtime import torch_module
    from app.schemas import InpaintForm, LoraChoice

    assert_api_unloaded()
    torch = torch_module()
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(CAP_GIB * GIB, free - 1.25 * GIB) / total)
    provider = Flux2Klein9bNvfp4Provider()
    manager = JobManager()
    inputs = OUTPUT / "inputs"
    results = OUTPUT / "results.json"
    records: dict[str, dict[str, object]] = json.loads(results.read_text(encoding="utf-8")) if results.exists() else {}
    try:
        for arm in (item for item in (*ARMS, *SHAPES) if item.name in arms):
            for case in (item for item in CASES if item.name in names):
                source, mask = inputs / f"{case.name}.png", inputs / f"{case.name}-{arm.area}.png"
                prompt = TRAINED_PROMPT.format(subject=case.subject) if arm.trained_prompt else APP_PROMPT
                request = InpaintForm(prompt=f"rmsharmonize, {prompt}" if arm.lora else prompt, seed=seed, strength=arm.strength,
                                      blend_feather=0, loras=[LoraChoice(name=LORA)] if arm.lora else [])
                output = OUTPUT / f"{case.name}-{arm.name}-s{seed}.png"

                def run(control: JobControl) -> None:
                    # The same recipe as `_run_masked_edit` in app/services.py.
                    with TemporaryDirectory(prefix="blend-", dir=OUTPUT) as folder:
                        workspace = prepare_inpaint_workspace(
                            source, mask, Path(folder), settings.inpaint_max_dimension, 0, request.context_padding,
                            composite_feather=request.blend_feather, center_selection=True,
                            generation_growth=INPAINT_GENERATION_OVERLAP, minimum_dimension=settings.inpaint_minimum_dimension)
                        provider.inpaint(request, workspace.model_input_path, workspace.model_mask_path, workspace.model_output_path, control)
                        workspace.composite_to(output)

                # The first call per prompt encodes it; the second is what a retry costs.
                times = []
                torch.cuda.reset_peak_memory_stats()
                for _ in range(2 if case.name == names[0] else 1):
                    start = time.perf_counter()
                    job = manager.submit("inpaint", run)
                    while not manager.wait_for_completion(job.id, 5):
                        pass
                    status = manager.status(job.id)
                    if status is None or status.status != "completed":
                        raise RuntimeError(status.error if status else "Missing job")
                    times.append(round(time.perf_counter() - start, 2))
                with Image.open(source) as before, Image.open(output) as after, Image.open(mask) as area, Image.open(inputs / f"{case.name}-alpha.png") as alpha:
                    first, second = before.convert("RGB"), after.convert("RGB")
                    outside = np.asarray(area.convert("L")) == 0
                    leaked = int(np.count_nonzero(np.any(np.asarray(first) != np.asarray(second), axis=2) & outside))
                    kept = structure_kept(first, second, alpha.convert("L"))
                records[output.stem] = {"seconds": times, "structure_kept": kept, "changed_outside_mask": leaked, "strength": arm.strength,
                                        "prompt": request.prompt, "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GIB, 2),
                                        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 2), "lora_revision": LORA_REVISION if arm.lora else None}
                results.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
                print(output.stem, times, "kept", kept, "leaked", leaked, "peak", records[output.stem]["peak_allocated_gib"], flush=True)
    finally:
        provider.unload()
        manager.shutdown()


def sheets(seed: int) -> None:
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 20)
    for case in CASES:
        with Image.open(OUTPUT / "inputs" / f"{case.name}-mask-wide.png") as area:
            left, top, right, bottom = area.convert("L").getbbox() or (0, 0, *area.size)
        margin = 60
        box = (max(0, left - margin), max(0, top - margin), min(1254, right + margin), min(1254, bottom + margin))
        entries = [("Pasted", OUTPUT / "inputs" / f"{case.name}.png")]
        entries += [(arm.name, OUTPUT / f"{case.name}-{arm.name}-s{seed}.png") for arm in ARMS]
        entries = [entry for entry in entries if entry[1].exists()]
        height = 720
        width = round((box[2] - box[0]) * height / (box[3] - box[1]))
        sheet = Image.new("RGB", (width * len(entries), height + 34), "#1b1e21")
        draw = ImageDraw.Draw(sheet)
        for index, (label, path) in enumerate(entries):
            with Image.open(path) as image:
                sheet.paste(image.convert("RGB").crop(box).resize((width, height), Image.Resampling.LANCZOS), (index * width, 34))
            draw.text((index * width + 8, 4), label, fill="white", font=font)
        sheet.save(OUTPUT / f"{case.name}-s{seed}-review.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("prepare", "render", "sheets"), required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cases", nargs="+", choices=[case.name for case in CASES], default=[case.name for case in CASES])
    parser.add_argument("--arms", nargs="+", choices=[arm.name for arm in (*ARMS, *SHAPES)], default=[arm.name for arm in ARMS])
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare()
    elif args.stage == "render":
        render(args.seed, tuple(args.cases), tuple(args.arms))
    else:
        sheets(args.seed)


if __name__ == "__main__":
    main()
