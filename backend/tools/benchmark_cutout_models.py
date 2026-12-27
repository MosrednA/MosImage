"""Isolated cutout benchmark: current CPU SAM2.1+DINO+ViTMatte vs MultiMatte (SAM 3 LoRA).

Also measures MultiMatte RAM<->CUDA co-residency beside a loaded FLUX.2 Klein 9B NVFP4
pipeline (no Klein reload, pixel-identical Klein outputs) and generates visual contact sheets.

Run from backend/:
    .\\.venv\\Scripts\\python.exe tools/benchmark_cutout_models.py --stage baseline
    .\\.venv\\Scripts\\python.exe tools/benchmark_cutout_models.py --stage multimatte
    .\\.venv\\Scripts\\python.exe tools/benchmark_cutout_models.py --stage residency
    .\\.venv\\Scripts\\python.exe tools/benchmark_cutout_models.py --stage sheets
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageDraw
import psutil
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

OUTPUT = ROOT / "data/cutout-benchmark-2026-11-20"
MULTIMATTE_WEIGHTS = ROOT / "models/research-cache/multimatte/weights"
MULTIMATTE_REVISION = "748169829565"
GIB = 2**30


@dataclass(frozen=True)
class CutoutCase:
    name: str
    source: str
    text: str  # empty string means prompt-free main-subject cutout
    note: str


CASES: tuple[CutoutCase, ...] = (
    CutoutCase("man-auto", "benchmarks/fixtures/v2/man.png", "", "Studio portrait, hair & beard"),
    CutoutCase("astronaut-auto", "data/upscale-fidelity-2026-10-10/assets/astronaut.png", "", "Real NASA photo, busy background"),
    CutoutCase("portrait-auto", "benchmarks/fixtures/v1/portrait.png", "", "Portrait with fine hair & shirt"),
    CutoutCase("anna-auto", "data/flux3-klein-2026-10-15/assets/anna.png", "", "Full person, loose hair"),
    CutoutCase("pedestrian-auto", "data/sam3-refinement-2026-10-10/sources/FudanPed00048.png", "", "Real street photo, multiple people"),
    CutoutCase("phone-text", "benchmarks/fixtures/v2/phone.png", "smartphone", "Named small object in hand"),
    CutoutCase("mug-text", "data/flux3-klein-2026-10-15/assets/kitchen.png", "yellow mug", "Named object with handle hole"),
    CutoutCase("sphere-text", "benchmarks/fixtures/v1/garden.png", "terracotta sphere", "Named object behind leaves"),
)


def assert_api_unloaded() -> None:
    try:
        with urlopen("http://127.0.0.1:8000/api/v2/models", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        loaded = [m["name"] for m in payload.get("models", []) if m.get("loaded")]
        if loaded:
            raise RuntimeError(f"Live MosImage API has models loaded: {loaded}; unload before benchmarking.")
    except URLError:
        return


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def matte_stats(alpha: np.ndarray) -> dict[str, Any]:
    total = alpha.size
    fg = int(np.count_nonzero(alpha > 127))
    soft = int(np.count_nonzero((alpha > 5) & (alpha < 250)))
    return {
        "height": int(alpha.shape[0]),
        "width": int(alpha.shape[1]),
        "fg_fraction": round(fg / total, 4),
        "soft_fraction": round(soft / total, 4),
        "sha256": array_sha256(alpha),
    }


def composite_on_bg(image: Image.Image, alpha: np.ndarray, color: tuple[int, int, int] | None = None) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    if color is None:
        h, w = alpha.shape
        yy, xx = np.indices((h, w))
        check = (((yy // 16) + (xx // 16)) % 2 == 0)[..., None]
        bg = np.where(check, 235.0, 195.0).astype(np.float32)
        bg = np.repeat(bg, 3, axis=2)
    else:
        bg = np.full_like(rgb, color, dtype=np.float32)
    out = np.clip(rgb * a + bg * (1.0 - a), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def blur_fusion_refine(image: Image.Image, alpha_u8: np.ndarray, r: int = 90) -> Image.Image:
    """Pure-torch approximate fast foreground colour estimation (removes background halo on soft edges)."""
    def box_blur(x: torch.Tensor, k: int) -> torch.Tensor:
        k = min(k, *x.shape[-2:])
        if k <= 1:
            return x
        lo = k // 2
        hi = k - 1 - lo
        x = F.pad(x, (lo, hi, 0, 0), mode="replicate")
        x = F.avg_pool2d(x, (1, k), stride=1)
        x = F.pad(x, (0, 0, lo, hi), mode="replicate")
        return F.avg_pool2d(x, (k, 1), stride=1)

    def step(img: torch.Tensor, fg: torch.Tensor, bg: torch.Tensor, a: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        ba = box_blur(a, k)
        bfg = box_blur(fg * a, k) / (ba + 1e-5)
        bbg = box_blur(bg * (1.0 - a), k) / (1.0 - ba + 1e-5)
        est = (bfg + a * (img - a * bfg - (1.0 - a) * bbg)).clamp(0.0, 1.0)
        return est, bbg

    img = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    a = torch.from_numpy(alpha_u8.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        fg, bg = step(img, img, img, a, r)
        fg, _ = step(img, fg, bg, a, 6)
    arr = (fg[0].permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def load_multimatte_native(weights_dir: Path, device: str, dtype: torch.dtype):
    """Load feyninc/multimatte directly into transformers.Sam3Model (zero nobg runtime dependency)."""
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Sam3Config, Sam3Model, Sam3Processor
    from transformers.models.sam3.configuration_sam3 import (
        Sam3DETRDecoderConfig,
        Sam3DETREncoderConfig,
        Sam3GeometryEncoderConfig,
        Sam3MaskDecoderConfig,
        Sam3VisionConfig,
        Sam3ViTConfig,
    )
    from transformers.models.sam3.image_processing_sam3 import Sam3ImageProcessor

    cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    image_size = int(cfg.get("image_size", 1008))
    patch_size = int(cfg.get("vision_patch_size", 14))
    grid = image_size // patch_size

    from transformers import CLIPTextConfig

    hf_config = Sam3Config(
        vision_config=Sam3VisionConfig(
            backbone_config=Sam3ViTConfig(
                hidden_size=cfg["vision_hidden_size"],
                intermediate_size=cfg["vision_intermediate_size"],
                num_hidden_layers=cfg["vision_num_hidden_layers"],
                num_attention_heads=cfg["vision_num_attention_heads"],
                image_size=image_size,
                patch_size=patch_size,
                window_size=cfg["vision_window_size"],
                global_attn_indexes=list(cfg["vision_global_attn_indexes"]),
                pretrain_image_size=cfg["vision_pretrain_image_size"],
            ),
            fpn_hidden_size=cfg["fpn_hidden_size"],
            backbone_feature_sizes=[[int(grid * s), int(grid * s)] for s in (4.0, 2.0, 1.0)],
        ),
        text_config=CLIPTextConfig(
            vocab_size=cfg["text_vocab_size"],
            hidden_size=cfg["text_hidden_size"],
            intermediate_size=cfg["text_intermediate_size"],
            projection_dim=cfg["text_projection_dim"],
            num_hidden_layers=cfg["text_num_hidden_layers"],
            num_attention_heads=cfg["text_num_attention_heads"],
            max_position_embeddings=cfg["text_max_position_embeddings"],
            hidden_act="gelu",
        ),
        geometry_encoder_config=Sam3GeometryEncoderConfig(
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["geometry_num_layers"],
            num_attention_heads=cfg["num_attention_heads"],
            intermediate_size=cfg["intermediate_size"],
        ),
        detr_encoder_config=Sam3DETREncoderConfig(
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["detr_encoder_num_layers"],
            num_attention_heads=cfg["num_attention_heads"],
            intermediate_size=cfg["intermediate_size"],
        ),
        detr_decoder_config=Sam3DETRDecoderConfig(
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["detr_decoder_num_layers"],
            num_queries=cfg["num_queries"],
            num_attention_heads=cfg["num_attention_heads"],
            intermediate_size=cfg["intermediate_size"],
        ),
        mask_decoder_config=Sam3MaskDecoderConfig(
            hidden_size=cfg["hidden_size"],
            num_upsampling_stages=cfg["num_upsampling_stages"],
            num_attention_heads=cfg["num_attention_heads"],
        ),
    )

    model = Sam3Model(hf_config)
    raw = load_file(str(weights_dir / "model.safetensors"), device="cpu")
    state = {k[6:] if k.startswith("model.") else k: v for k, v in raw.items()}
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Weight mismatch: missing={missing}, unexpected={unexpected}")
    del raw, state
    model = model.to(device=device, dtype=dtype).eval()

    image_processor = Sam3ImageProcessor(
        size={"height": image_size, "width": image_size},
        do_resize=True,
        do_rescale=True,
        do_normalize=True,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    tokenizer = AutoTokenizer.from_pretrained(str(weights_dir), local_files_only=True)
    processor = Sam3Processor(image_processor=image_processor, tokenizer=tokenizer)
    default_prompt = str(cfg.get("default_prompt", "the main foreground subject"))
    return model, processor, default_prompt, image_size


def predict_multimatte(model, processor, image: Image.Image, prompt: str, default_prompt: str, image_size: int, device: str, dtype: torch.dtype) -> np.ndarray:
    text = prompt.strip() if prompt.strip() else default_prompt
    rgb = image.convert("RGB")
    inputs = processor(images=rgb, text=text, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
    input_ids = inputs["input_ids"].to(device=device)
    attention_mask = inputs["attention_mask"].to(device=device)
    with torch.inference_mode():
        outputs = model(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask)
        logits = F.interpolate(outputs.semantic_seg.float(), size=(image_size, image_size), mode="bilinear", align_corners=False)
        probs = logits.sigmoid()
        alpha = F.interpolate(probs, size=(rgb.height, rgb.width), mode="bilinear", align_corners=False)[0, 0]
    return (alpha.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)


def run_baseline() -> None:
    """Measure MosImage's current production CPU cutout (Grounding DINO + SAM 2.1 Tiny + ViTMatte)."""
    from app.schemas import CutoutRequest
    from app.selection import ObjectSelector

    class _NoopControl:
        def set_phase(self, phase: str, detail: str | None = None) -> None:
            pass
        def set_progress(self, progress: float) -> None:
            pass
        def raise_if_cancelled(self) -> None:
            pass

    torch.set_num_threads(8)
    out_dir = OUTPUT / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    selector = ObjectSelector()
    proc = psutil.Process()
    noop = _NoopControl()

    def resolve_mask_url(url: str) -> Path:
        for prefix in ("/files/images/", "/images/"):
            if url.startswith(prefix):
                return ROOT / "data/images" / url.removeprefix(prefix)
        raise ValueError(f"Unexpected mask URL: {url}")

    # Warm-up on man.png to load DINO, SAM 2.1 Tiny, and ViTMatte
    t0 = time.perf_counter()
    warm_bytes = (ROOT / CASES[0].source).read_bytes()
    warm_res = selector.cutout(warm_bytes, CutoutRequest(text="", model="classic"), noop)  # type: ignore[arg-type]
    warmup_s = round(time.perf_counter() - t0, 4)
    print(f"Baseline warm-up (load + first cutout): {warmup_s}s", flush=True)
    # Remove temporary selection mask written by warm-up
    resolve_mask_url(warm_res.mask_image_url).unlink(missing_ok=True)

    rows = []
    for case in CASES:
        src_path = ROOT / case.source
        raw_bytes = src_path.read_bytes()
        img = Image.open(src_path).convert("RGB")

        # Clear SAM embedding cache so each case measures fresh-image latency
        selector._image_key = None
        selector._embeddings = None

        times = []
        hashes = []
        alpha_arr = None
        for rep in range(2):
            if rep == 0:
                selector._image_key = None
                selector._embeddings = None
            start = time.perf_counter()
            res = selector.cutout(raw_bytes, CutoutRequest(text=case.text, model="classic"), noop)  # type: ignore[arg-type]
            elapsed = round(time.perf_counter() - start, 4)
            times.append(elapsed)
            mask_path = resolve_mask_url(res.mask_image_url)
            arr = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
            mask_path.unlink(missing_ok=True)
            hashes.append(array_sha256(arr))
            if rep == 0:
                alpha_arr = arr

        assert alpha_arr is not None
        Image.fromarray(alpha_arr, mode="L").save(out_dir / f"{case.name}-alpha.png")
        rgba = img.convert("RGBA")
        rgba.putalpha(Image.fromarray(alpha_arr, mode="L"))
        rgba.save(out_dir / f"{case.name}-cutout.png")

        row = {
            "case": case.name,
            "source": case.source,
            "source_sha256": file_sha256(src_path),
            "text": case.text,
            "new_image_s": times[0],
            "cached_repeat_s": times[1],
            "deterministic": hashes[0] == hashes[1],
            "rss_gib": round(proc.memory_info().rss / GIB, 3),
            **matte_stats(alpha_arr),
        }
        rows.append(row)
        print(f"BASELINE {case.name:16s} new={times[0]:.3f}s repeat={times[1]:.3f}s fg={row['fg_fraction']:.3f} soft={row['soft_fraction']:.3f}", flush=True)

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arm": "baseline-cpu-sam2.1-dino-vitmatte",
        "warmup_seconds": warmup_s,
        "median_new_image_s": round(statistics.median(r["new_image_s"] for r in rows), 4),
        "median_repeat_s": round(statistics.median(r["cached_repeat_s"] for r in rows), 4),
        "peak_rss_gib": max(r["rss_gib"] for r in rows),
        "all_deterministic": all(r["deterministic"] for r in rows),
        "cases": rows,
    }
    save_json(OUTPUT / "baseline-results.json", summary)


def run_multimatte() -> None:
    """Measure MultiMatte (feyninc/multimatte) loaded natively into transformers.Sam3Model on GPU BF16."""
    assert_api_unloaded()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = OUTPUT / "multimatte"
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()

    if not (MULTIMATTE_WEIGHTS / "model.safetensors").exists():
        raise FileNotFoundError(f"Missing weights at {MULTIMATTE_WEIGHTS}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model, processor, default_prompt, image_size = load_multimatte_native(MULTIMATTE_WEIGHTS, "cuda", torch.bfloat16)
    torch.cuda.synchronize()
    load_s = round(time.perf_counter() - t0, 4)
    load_alloc_gib = round(torch.cuda.memory_allocated() / GIB, 4)

    # Verify numerical equivalence with nobg's own Sam3 wrapper on one sample if pylib is present
    nobg_pylib = ROOT / "models/research-cache/multimatte/pylib"
    nobg_max_diff: int | None = None
    if nobg_pylib.exists():
        sys.path.insert(0, str(nobg_pylib))
        from nobg.sam3.modeling_sam3 import Sam3 as NobgSam3
        from nobg.utils import post_process_alpha_matting
        test_img = Image.open(ROOT / CASES[0].source).convert("RGB")
        native_alpha = predict_multimatte(model, processor, test_img, "", default_prompt, image_size, "cuda", torch.bfloat16)
        inputs = processor(images=test_img, text=default_prompt, return_tensors="pt")
        with torch.inference_mode():
            out = model(
                pixel_values=inputs["pixel_values"].to("cuda", torch.bfloat16),
                input_ids=inputs["input_ids"].to("cuda"),
                attention_mask=inputs["attention_mask"].to("cuda"),
            )
            logits = F.interpolate(out.semantic_seg, size=(image_size, image_size), mode="bilinear", align_corners=False)
            nobg_alpha_t = post_process_alpha_matting({"logits": logits}, target_sizes=[(test_img.height, test_img.width)])[0]
            nobg_alpha = (nobg_alpha_t.float().clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
        nobg_max_diff = int(np.max(np.abs(native_alpha.astype(np.int16) - nobg_alpha.astype(np.int16))))
        print(f"Native vs nobg post_process max uint8 diff: {nobg_max_diff}", flush=True)

    # Warm-up pass
    t_warm = time.perf_counter()
    _ = predict_multimatte(model, processor, Image.open(ROOT / CASES[0].source), "", default_prompt, image_size, "cuda", torch.bfloat16)
    torch.cuda.synchronize()
    warmup_s = round(time.perf_counter() - t_warm, 4)
    print(f"MultiMatte load={load_s}s ({load_alloc_gib} GiB resident), warm-up={warmup_s}s", flush=True)

    rows = []
    for case in CASES:
        src_path = ROOT / case.source
        img = Image.open(src_path).convert("RGB")
        times = []
        hashes = []
        alpha_arr = None
        peak_alloc = 0.0
        peak_res = 0.0
        for rep in range(3):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            arr = predict_multimatte(model, processor, img, case.text, default_prompt, image_size, "cuda", torch.bfloat16)
            torch.cuda.synchronize()
            elapsed = round(time.perf_counter() - start, 4)
            times.append(elapsed)
            hashes.append(array_sha256(arr))
            peak_alloc = max(peak_alloc, round(torch.cuda.max_memory_allocated() / GIB, 4))
            peak_res = max(peak_res, round(torch.cuda.max_memory_reserved() / GIB, 4))
            if rep == 0:
                alpha_arr = arr

        assert alpha_arr is not None
        Image.fromarray(alpha_arr, mode="L").save(out_dir / f"{case.name}-alpha.png")
        rgba = img.convert("RGBA")
        rgba.putalpha(Image.fromarray(alpha_arr, mode="L"))
        rgba.save(out_dir / f"{case.name}-cutout.png")

        # Also time blur-fusion foreground halo removal (CPU float32)
        t_ref = time.perf_counter()
        refined_rgb = blur_fusion_refine(img, alpha_arr, r=90)
        refine_s = round(time.perf_counter() - t_ref, 4)
        rgba_ref = refined_rgb.convert("RGBA")
        rgba_ref.putalpha(Image.fromarray(alpha_arr, mode="L"))
        rgba_ref.save(out_dir / f"{case.name}-cutout-refined.png")

        row = {
            "case": case.name,
            "source": case.source,
            "text": case.text or default_prompt,
            "median_s": round(statistics.median(times), 4),
            "runs_s": times,
            "refine_foreground_s": refine_s,
            "deterministic": len(set(hashes)) == 1,
            "peak_cuda_allocated_gib": peak_alloc,
            "peak_cuda_reserved_gib": peak_res,
            "rss_gib": round(proc.memory_info().rss / GIB, 3),
            **matte_stats(alpha_arr),
        }
        rows.append(row)
        print(
            f"MULTIMATTE {case.name:16s} med={row['median_s']:.3f}s (+ref {refine_s:.3f}s) "
            f"vram={peak_alloc:.2f}/{peak_res:.2f} GiB fg={row['fg_fraction']:.3f} soft={row['soft_fraction']:.3f}",
            flush=True,
        )

    # Also test one CPU FP32 pass on astronaut.png for reference
    del model
    torch.cuda.empty_cache()
    t_cpu_load = time.perf_counter()
    cpu_model, _, _, _ = load_multimatte_native(MULTIMATTE_WEIGHTS, "cpu", torch.float32)
    cpu_load_s = round(time.perf_counter() - t_cpu_load, 4)
    torch.set_num_threads(8)
    t_cpu = time.perf_counter()
    cpu_alpha = predict_multimatte(cpu_model, processor, Image.open(ROOT / CASES[1].source), "", default_prompt, image_size, "cpu", torch.float32)
    cpu_s = round(time.perf_counter() - t_cpu, 4)
    gpu_astro = np.asarray(Image.open(out_dir / "astronaut-auto-alpha.png").convert("L"), dtype=np.int16)
    cpu_gpu_mae = round(float(np.mean(np.abs(cpu_alpha.astype(np.int16) - gpu_astro)) / 255.0), 5)
    print(f"MULTIMATTE CPU FP32 astronaut: load={cpu_load_s}s run={cpu_s}s mae_vs_gpu_bf16={cpu_gpu_mae}", flush=True)

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arm": "multimatte-native-transformers-sam3-gpu-bf16",
        "checkpoint": "feyninc/multimatte",
        "revision": MULTIMATTE_REVISION,
        "weights_sha256": file_sha256(MULTIMATTE_WEIGHTS / "model.safetensors"),
        "gpu": torch.cuda.get_device_name(0),
        "load_seconds": load_s,
        "resident_weights_gib": load_alloc_gib,
        "warmup_seconds": warmup_s,
        "nobg_max_uint8_diff": nobg_max_diff,
        "median_s": round(statistics.median(r["median_s"] for r in rows), 4),
        "median_refine_s": round(statistics.median(r["refine_foreground_s"] for r in rows), 4),
        "peak_cuda_allocated_gib": max(r["peak_cuda_allocated_gib"] for r in rows),
        "peak_cuda_reserved_gib": max(r["peak_cuda_reserved_gib"] for r in rows),
        "all_deterministic": all(r["deterministic"] for r in rows),
        "cpu_fp32_astronaut": {"load_s": cpu_load_s, "run_s": cpu_s, "mae_vs_gpu_bf16": cpu_gpu_mae},
        "cases": rows,
    }
    save_json(OUTPUT / "multimatte-results.json", summary)


def run_residency() -> None:
    """Measure MultiMatte RAM<->CUDA co-residency beside loaded FLUX.2 Klein 9B NVFP4, no reload."""
    from app.jobs import JobControl, JobManager
    from app.models.flux2_klein_nvfp4 import Flux2Klein9bNvfp4Provider
    from app.schemas import EditRequest

    assert_api_unloaded()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = OUTPUT / "residency"
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()

    provider = Flux2Klein9bNvfp4Provider()
    manager = JobManager()
    request = EditRequest(
        prompt="Keep the same man, face, red jacket and studio composition. Make the jacket a natural dark blue.",
        seed=7,
    )
    source = ROOT / "benchmarks/fixtures/v2/man.png"
    results: list[dict[str, Any]] = []

    def record(stage: str, start: float, extra: dict[str, Any] | None = None) -> None:
        torch.cuda.synchronize()
        transformer = provider._pipes["text-to-image"].transformer
        entry = {
            "stage": stage,
            "seconds": round(time.perf_counter() - start, 4),
            "current_allocated_gib": round(torch.cuda.memory_allocated() / GIB, 4),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GIB, 4),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 4),
            "rss_gib": round(proc.memory_info().rss / GIB, 3),
            "transformer_identity": id(transformer),
        }
        if extra:
            entry.update(extra)
        results.append(entry)
        save_json(out_dir / "residency-results.json", {"gpu": torch.cuda.get_device_name(0), "stages": results})
        print(json.dumps(entry), flush=True)

    def run_edit(stage: str) -> None:
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        def job_fn(control: JobControl) -> None:
            provider.edit(request, source, out_dir / f"{stage}.png", control)
        job = manager.submit("edit", job_fn)
        while not manager.wait_for_completion(job.id, 5):
            st = manager.status(job.id)
            if st is not None:
                print(stage, st.phase, flush=True)
        st = manager.status(job.id)
        if st is None or st.status != "completed":
            raise RuntimeError(st.error if st else "Missing job")
        record(stage, start)

    try:
        # 1. Load & run Klein 9B NVFP4 edit #1
        run_edit("klein-edit-1")

        # 2. Load MultiMatte into CPU RAM (BF16) while Klein stays resident on GPU
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        mm_model, mm_proc, default_prompt, image_size = load_multimatte_native(MULTIMATTE_WEIGHTS, "cpu", torch.bfloat16)
        record("multimatte-load-to-ram", t0)

        # 3. Cutout job pattern: empty_cache -> move RAM->CUDA -> run cutouts -> move CUDA->RAM -> empty_cache
        for idx, case_idx in enumerate((0, 1)):  # man-auto (cold CUDA) & astronaut-auto (warm CUDA)
            case = CASES[case_idx]
            img = Image.open(ROOT / case.source).convert("RGB")

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t_move = time.perf_counter()
            mm_model.to("cuda")
            torch.cuda.synchronize()
            move_to_gpu_s = round(time.perf_counter() - t_move, 4)

            t_inf = time.perf_counter()
            alpha = predict_multimatte(mm_model, mm_proc, img, case.text, default_prompt, image_size, "cuda", torch.bfloat16)
            torch.cuda.synchronize()
            inf_s = round(time.perf_counter() - t_inf, 4)

            t_back = time.perf_counter()
            mm_model.to("cpu")
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            move_to_ram_s = round(time.perf_counter() - t_back, 4)

            # Check exact match with standalone GPU run if available
            standalone_path = OUTPUT / "multimatte" / f"{case.name}-alpha.png"
            max_diff = None
            if standalone_path.exists():
                ref = np.asarray(Image.open(standalone_path).convert("L"), dtype=np.int16)
                max_diff = int(np.max(np.abs(alpha.astype(np.int16) - ref)))

            record(
                f"multimatte-on-demand-{idx}-{case.name}",
                t_move,
                {
                    "move_to_gpu_s": move_to_gpu_s,
                    "inference_s": inf_s,
                    "move_to_ram_s": move_to_ram_s,
                    "max_diff_vs_standalone": max_diff,
                },
            )

        # 4. Run Klein 9B NVFP4 edit #2 (MultiMatte still cached in RAM, Klein never unloaded)
        run_edit("klein-edit-2-after-ram-offload")

        with Image.open(out_dir / "klein-edit-1.png") as first, Image.open(out_dir / "klein-edit-2-after-ram-offload.png") as second:
            changed = int(np.count_nonzero(np.any(np.asarray(first) != np.asarray(second), axis=2)))
        print(f"Klein pixel diff after RAM-offloaded MultiMatte: {changed}", flush=True)

        # 5. Also test keeping MultiMatte resident on GPU during Klein edit #3!
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_keep = time.perf_counter()
        mm_model.to("cuda")
        torch.cuda.synchronize()
        record("multimatte-stay-on-gpu", t_keep)

        resident_ok = True
        resident_error = None
        resident_changed = None
        try:
            run_edit("klein-edit-3-with-multimatte-resident")
            with Image.open(out_dir / "klein-edit-1.png") as first, Image.open(out_dir / "klein-edit-3-with-multimatte-resident.png") as third:
                resident_changed = int(np.count_nonzero(np.any(np.asarray(first) != np.asarray(third), axis=2)))
            print(f"Klein pixel diff WITH MultiMatte resident on GPU: {resident_changed}", flush=True)
        except Exception as exc:
            resident_ok = False
            resident_error = f"{type(exc).__name__}: {exc}"
            print(f"Klein WITH MultiMatte resident failed: {resident_error}", flush=True)

        same_transformer = len({r["transformer_identity"] for r in results}) == 1
        save_json(
            out_dir / "residency-results.json",
            {
                "gpu": torch.cuda.get_device_name(0),
                "klein_transformer_reused": same_transformer,
                "klein_changed_pixels_after_ram_offload": changed,
                "klein_with_multimatte_resident_ok": resident_ok,
                "klein_with_multimatte_resident_error": resident_error,
                "klein_changed_pixels_with_resident": resident_changed,
                "stages": results,
            },
        )
    finally:
        manager.shutdown()
        provider.unload()
        torch.cuda.empty_cache()


def build_sheets() -> None:
    """Create side-by-side contact sheets comparing Source, Baseline, MultiMatte, MultiMatte+Refine, and Alpha maps."""
    sheets_dir = OUTPUT / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    cell = 340
    header = 32
    pad = 8
    cols = [
        ("Source", "source"),
        ("Baseline (SAM2+ViTMatte)", "baseline-check"),
        ("MultiMatte (raw)", "mm-check"),
        ("MultiMatte + Halo Refine", "mm-refined-dark"),
        ("Baseline Alpha", "baseline-alpha"),
        ("MultiMatte Alpha", "mm-alpha"),
    ]

    def fit(img: Image.Image, size: int) -> Image.Image:
        copy = img.convert("RGB")
        copy.thumbnail((size, size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size), (36, 36, 40))
        canvas.paste(copy, ((size - copy.width) // 2, (size - copy.height) // 2))
        return canvas

    # Split into 2 sheets of 4 cases for crisp readability
    for sheet_idx, group in enumerate((CASES[:4], CASES[4:]), start=1):
        w = len(cols) * (cell + pad) + pad
        h = header + len(group) * (cell + 26 + pad) + pad
        sheet = Image.new("RGB", (w, h), (22, 22, 26))
        draw = ImageDraw.Draw(sheet)

        for c_idx, (title, _) in enumerate(cols):
            x = pad + c_idx * (cell + pad)
            draw.text((x + 6, 8), title, fill=(230, 230, 235))

        for r_idx, case in enumerate(group):
            y0 = header + r_idx * (cell + 26 + pad)
            label = f"{case.name}  ({case.text or 'auto'}) — {case.note}"
            draw.text((pad + 4, y0 + 4), label, fill=(200, 215, 255))
            y = y0 + 24

            src = Image.open(ROOT / case.source).convert("RGB")
            base_a = np.asarray(Image.open(OUTPUT / "baseline" / f"{case.name}-alpha.png").convert("L"), dtype=np.uint8)
            mm_a = np.asarray(Image.open(OUTPUT / "multimatte" / f"{case.name}-alpha.png").convert("L"), dtype=np.uint8)
            mm_ref_rgba = Image.open(OUTPUT / "multimatte" / f"{case.name}-cutout-refined.png").convert("RGBA")
            mm_ref_rgb = Image.fromarray(np.asarray(mm_ref_rgba)[:, :, :3], mode="RGB")

            tiles = [
                src,
                composite_on_bg(src, base_a, None),
                composite_on_bg(src, mm_a, None),
                composite_on_bg(mm_ref_rgb, mm_a, (28, 32, 42)),
                Image.fromarray(base_a, mode="L").convert("RGB"),
                Image.fromarray(mm_a, mode="L").convert("RGB"),
            ]
            for c_idx, tile in enumerate(tiles):
                x = pad + c_idx * (cell + pad)
                sheet.paste(fit(tile, cell), (x, y))

        out_path = sheets_dir / f"comparison-{sheet_idx}.jpg"
        sheet.save(out_path, quality=92)
        print(f"Saved {out_path}", flush=True)

    # Hair/edge 1:1 native detail crops on astronaut, man, mug handle, and portrait
    crop_specs = [
        ("astronaut-hair", CASES[1], (150, 20, 390, 260)),
        ("man-beard-hair", CASES[0], (250, 120, 610, 480)),
        ("mug-handle", CASES[6], (600, 560, 1000, 960)),
        ("portrait-hair", CASES[2], (350, 120, 900, 670)),
    ]
    cw = 4 * (cell + pad) + pad
    ch = header + len(crop_specs) * (cell + 26 + pad) + pad
    detail = Image.new("RGB", (cw, ch), (22, 22, 26))
    ddraw = ImageDraw.Draw(detail)
    for c_idx, title in enumerate(("Source 1:1 crop", "Baseline (checker)", "MultiMatte (checker)", "MultiMatte + Refine (dark)")):
        ddraw.text((pad + c_idx * (cell + pad) + 6, 8), title, fill=(230, 230, 235))
    for r_idx, (cname, case, box) in enumerate(crop_specs):
        y0 = header + r_idx * (cell + 26 + pad)
        ddraw.text((pad + 4, y0 + 4), f"{cname} ({case.name})", fill=(200, 215, 255))
        y = y0 + 24
        src = Image.open(ROOT / case.source).convert("RGB")
        base_a = np.asarray(Image.open(OUTPUT / "baseline" / f"{case.name}-alpha.png").convert("L"), dtype=np.uint8)
        mm_a = np.asarray(Image.open(OUTPUT / "multimatte" / f"{case.name}-alpha.png").convert("L"), dtype=np.uint8)
        mm_ref_rgba = Image.open(OUTPUT / "multimatte" / f"{case.name}-cutout-refined.png").convert("RGBA")
        mm_ref_rgb = Image.fromarray(np.asarray(mm_ref_rgba)[:, :, :3], mode="RGB")
        tiles = [
            src.crop(box),
            composite_on_bg(src, base_a, None).crop(box),
            composite_on_bg(src, mm_a, None).crop(box),
            composite_on_bg(mm_ref_rgb, mm_a, (28, 32, 42)).crop(box),
        ]
        for c_idx, tile in enumerate(tiles):
            detail.paste(fit(tile, cell), (pad + c_idx * (cell + pad), y))
    detail_path = sheets_dir / "detail-crops.jpg"
    detail.save(detail_path, quality=94)
    print(f"Saved {detail_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("baseline", "multimatte", "residency", "sheets", "all"))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("baseline", "all"):
        run_baseline()
    if args.stage in ("multimatte", "all"):
        run_multimatte()
    if args.stage in ("residency", "all"):
        run_residency()
    if args.stage in ("sheets", "all"):
        build_sheets()


if __name__ == "__main__":
    main()
