"""Ideogram 4.6 dev (NF4) against current Klein 9B on the FLUX 3 benchmark fixtures.

Isolated research tool, not a MosImage provider. Ideogram's own inference code (pinned commit)
and its extra packages (bitsandbytes, peft, OpenCV, einops) live under
models/research-cache/ideogram46 and are put first on sys.path for the Ideogram stages only.
Klein 9B is not rendered again: its 15 October renders were reproduced pixel for pixel on
30 October, so they are copied in as the reference arm.
"""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/flux3-klein-2026-10-15"
OUTPUT = ROOT / "data/ideogram46-2026-12-10"
RESEARCH = ROOT / "models/research-cache/ideogram46"
WEIGHTS = RESEARCH / "weights-nf4"
REPO = "ideogram-ai/Ideogram-4.6-dev-nf4"
REVISION = "9de727a4a8b9a99fc1af7cabea5eeef5e132f1bf"
CODE_COMMIT = "8d4685de27e2ba222dee8c757842c923f4cbb67d"
KLEIN_ARM = "klein9b-current"

if "--stage" in sys.argv and sys.argv[sys.argv.index("--stage") + 1] in ("encode", "render"):
    sys.path[:0] = [str(RESEARCH / "pylib"), str(RESEARCH / "src/src")]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend/tools"))

from PIL import Image, ImageDraw
import psutil

import benchmark_flux3_klein as base
from benchmark_flux3_klein import GIB, SEEDS, Measurement, MemorySample, align_references, finish_image
from benchmark_model_comparison import ARMS, Case, Workspace, workspaces

Prompts = Literal["plain", "magic"]
CAP_GIB = 12.5


def save_json(name: str, value: object) -> None:
    (OUTPUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def setup_gpu(required_vram_gib: float, required_ram_gib: float) -> None:
    """Budget from CUDA's own free figure: nvidia-smi also counts desktop memory WDDM moves aside."""
    import torch
    base.assert_api_unloaded()
    free, total = torch.cuda.mem_get_info()
    budget = min(CAP_GIB * GIB, free - 1.25 * GIB)
    available_ram = psutil.virtual_memory().available
    save_json("preflight.json", {"gpu": torch.cuda.get_device_name(), "cuda_free_gib": free / GIB, "allocation_budget_gib": budget / GIB,
                                "available_ram_gib": available_ram / GIB, "required_vram_gib": required_vram_gib, "required_ram_gib": required_ram_gib})
    if budget < required_vram_gib * GIB or available_ram < required_ram_gib * GIB:
        raise RuntimeError(f"Insufficient free GPU/RAM: GPU budget {budget/GIB:.2f} GiB, available RAM {available_ram/GIB:.2f} GiB")
    torch.cuda.set_per_process_memory_fraction(budget / total)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"GPU budget {budget/GIB:.2f} GiB; available RAM {available_ram/GIB:.2f} GiB", flush=True)


base.OUTPUT = OUTPUT
base.setup_gpu = setup_gpu


def prepare() -> None:
    """Copy the frozen FLUX 3 fixtures and the Klein 9B reference renders."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SOURCE / "assets", OUTPUT / "assets", dirs_exist_ok=True)
    for name in ("cases.json", "flux3-prompts.json", f"results-{KLEIN_ARM}.json"):
        shutil.copyfile(SOURCE / name, OUTPUT / name)
    (OUTPUT / "renders").mkdir(exist_ok=True)
    for path in (SOURCE / "renders").glob(f"{KLEIN_ARM}--*.png"):
        shutil.copyfile(path, OUTPUT / "renders" / path.name)
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted((OUTPUT / "assets").glob("*.png"))}
    if hashes != json.loads((SOURCE / "assets.json").read_text()):
        raise ValueError("Fixture assets differ from the FLUX 3 benchmark")
    save_json("assets.json", hashes)
    save_json("provenance.json", {"model": REPO, "model_revision": REVISION, "code": "github.com/ideogram-oss/ideogram4.6",
                                "code_commit": CODE_COMMIT, "seeds": SEEDS, "klein_reference": f"{SOURCE.name}/renders/{KLEIN_ARM}--*",
                                "prompt_protocol": "Ideogram receives the instruction-style edit prompts (qwen_prompt) that name what to change, "
                                                   "on the same workspace crops Klein edits; 'magic' rewrites them first with Ideogram's own "
                                                   "magic-prompt LoRA on its text encoder. Klein keeps the application's mask-aware prompts.",
                                "packages": {name: version(name) for name in ("torch", "transformers", "safetensors")}})
    print(f"Prepared {len(base.selected_cases(None))} cases", flush=True)


def prepared_cases(only: list[str] | None) -> tuple[list[Case], dict[str, Workspace]]:
    """The Klein arm's exact conditions: workspace crops, reference fit and 32-pixel grid."""
    cases = base.selected_cases(only)
    prepared = workspaces(OUTPUT, ARMS["klein9b"], cases)
    align_references(prepared)
    for item in prepared.values():
        item.size = tuple(n // 32 * 32 for n in item.size)
        if item.source and item.source.size != item.size:
            item.source = item.source.resize(item.size, Image.Resampling.LANCZOS)
            if item.mask:
                item.mask = item.mask.resize(item.size, Image.Resampling.LANCZOS)
    return cases, prepared


def text_only_pipeline(load_encoder: bool):
    """An Ideogram pipeline object holding the tokenizer, and the NF4 text encoder when asked."""
    import torch
    from transformers import AutoTokenizer
    from ideogram4 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig
    from ideogram4.pipeline_ideogram4_6 import _load_qwen3_vl
    pipe = Ideogram4_6Pipeline.__new__(Ideogram4_6Pipeline)
    pipe.config = Ideogram4_6PipelineConfig(weights_repo=str(WEIGHTS))
    pipe.device = torch.device("cuda")
    pipe.dtype = torch.bfloat16
    if load_encoder:
        pipe.text_tokenizer, pipe.text_encoder = _load_qwen3_vl(str(WEIGHTS), pipe.device, pipe.dtype,
                                                                tokenizer_subfolder="tokenizer", text_encoder_subfolder="text_encoder")
    else:
        pipe.text_tokenizer, pipe.text_encoder = AutoTokenizer.from_pretrained(str(WEIGHTS / "tokenizer")), None
    return pipe


def encode_features(pipe, prompt: str, has_references: bool):
    """The text features the pipeline computes for one prompt, without the reference and image slots.

    With one prompt there is no left padding and Qwen3-VL is causal, so the text positions only
    see the text: the features equal the pipeline's own, which zeroes every other position.
    """
    import torch
    from ideogram4.constants import LLM_TOKEN_INDICATOR
    tokens, count = pipe._tokenize(prompt, add_generation_prompt=not has_references)
    positions = torch.arange(count).view(1, count, 1).expand(1, count, 3).to(pipe.device)
    indicator = torch.full((1, count), LLM_TOKEN_INDICATOR, device=pipe.device)
    return pipe._encode_text(tokens[None].to(pipe.device), positions, indicator)


def captions(prompts: Prompts, cases: list[Case], prepared: dict[str, Workspace], pipe) -> dict[str, str]:
    if prompts == "plain":
        return {case.name: case.qwen_prompt for case in cases}
    from ideogram4 import Qwen3VlLoraMagicPrompt, aspect_ratio_from_size
    magic = Qwen3VlLoraMagicPrompt(pipe.text_encoder, str(WEIGHTS / "magic_prompt_lora"), seed=0)
    generate, responses = magic._generate, []
    magic._generate = lambda *args: responses.append(generate(*args)) or responses[-1]
    path = OUTPUT / "captions-magic.json"
    result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    failures_path = OUTPUT / "captions-magic-failures.json"
    failures = json.loads(failures_path.read_text(encoding="utf-8")) if failures_path.exists() else []
    for case in cases:
        if case.name in result:
            continue
        images = prepared[case.name].images()
        # The LoRA samples; an unparsable caption is recorded and retried with the next seed.
        for seed in range(3):
            magic.seed = seed
            started = time.perf_counter()
            try:
                result[case.name] = magic.expand(case.qwen_prompt, aspect_ratio=aspect_ratio_from_size(*case.size), reference_images=images or None)
            except ValueError as error:
                failures.append({"case": case.name, "seed": seed, "seconds": round(time.perf_counter() - started, 1),
                                 "error": f"{type(error).__name__}: {error}", "response": responses[-1] if responses else None})
                save_json(failures_path.name, failures)
                print(f"MAGIC FAILED {case.name} seed {seed}: {error}", flush=True)
                continue
            print(f"MAGIC {case.name} seed {seed}: {time.perf_counter() - started:.1f}s, {len(result[case.name])} chars", flush=True)
            save_json(path.name, result)
            break
        else:
            # Three unparsable captions: this case falls back to the plain prompt, as a caller would.
            result[case.name] = case.qwen_prompt
            save_json(path.name, result)
            print(f"MAGIC {case.name}: falls back to the plain prompt", flush=True)
    return result


def encode(prompts: Prompts, only: list[str] | None) -> None:
    import torch
    setup_gpu(9, 4)
    cases, prepared = prepared_cases(only)
    folder = OUTPUT / f"embeddings-{prompts}"
    folder.mkdir(exist_ok=True)
    started = time.perf_counter()
    with MemorySample() as memory:
        pipe = text_only_pipeline(load_encoder=True)
        torch.cuda.synchronize()
    protocol = {"prompts": prompts, "load_seconds": round(time.perf_counter() - started, 3), "load_peak_rss_gib": round(memory.peak_rss / GIB, 3), "cases": []}
    texts = captions(prompts, cases, prepared, pipe)
    for case in cases:
        result = Measurement(arm=f"ideogram46-encoder-{prompts}", case=case.name, seed=0)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with MemorySample() as memory, torch.inference_mode():
            features = encode_features(pipe, texts[case.name], bool(prepared[case.name].images()))
            torch.cuda.synchronize()
            result.seconds = round(time.perf_counter() - started, 3)
        memory.record(result)
        torch.save({"prompt": texts[case.name], "features": features.cpu()}, folder / f"{case.name}.pt")
        protocol["cases"].append(result.model_dump() | {"tokens": features.shape[1]})
        save_json(f"encoding-{prompts}.json", protocol)
        print(f"ENCODE {case.name}: {result.seconds}s, {features.shape[1]} tokens, {result.peak_allocated_gib} GiB", flush=True)


class CachedText:
    """Stands in for the text encoder: returns this case's cached features in the packed layout."""

    def __init__(self) -> None:
        self.features = None

    def __call__(self, token_ids, text_position_ids, indicator):
        import torch
        from ideogram4.constants import LLM_TOKEN_INDICATOR
        text = (indicator[0] == LLM_TOKEN_INDICATOR).nonzero().flatten()
        if text.numel() != self.features.shape[1] or int(text[0]) != 0:
            raise ValueError("Cached features do not match the prompt's token layout")
        packed = torch.zeros((1, token_ids.shape[1], self.features.shape[2]), dtype=torch.float32, device=token_ids.device)
        packed[:, :text.numel()] = self.features
        return packed


def load_renderer():
    import torch
    from ideogram4 import Ideogram4_6Config, Ideogram4_6Pipeline
    from ideogram4.pipeline_ideogram4_6 import _build_transformer, _load_autoencoder, _load_indexed_or_single_state_dict
    pipe = text_only_pipeline(load_encoder=False)
    state = _load_indexed_or_single_state_dict(str(WEIGHTS), pipe.config.conditional_index_filename)
    transformer = _build_transformer(Ideogram4_6Config(), state, pipe.device, pipe.dtype)
    del state
    autoencoder = _load_autoencoder(str(WEIGHTS / pipe.config.autoencoder_filename), pipe.device, pipe.dtype)
    renderer = Ideogram4_6Pipeline(transformer, None, pipe.text_tokenizer, autoencoder, pipe.config, pipe.device, pipe.dtype)
    renderer.cached_text = CachedText()
    renderer._encode_text = renderer.cached_text
    return renderer


def resident_gib(module) -> float:
    return sum(t.numel() * t.element_size() for t in (*module.parameters(), *module.buffers())) / GIB


def render(prompts: Prompts, only: list[str] | None, seeds: list[int], resume: bool) -> None:
    import torch
    tag = f"ideogram46-{prompts}"
    setup_gpu(8, 4)
    cases, prepared = prepared_cases(only)
    result_path = OUTPUT / f"results-{tag}.json"
    retained: list[Measurement] = []
    if result_path.exists():
        if not resume:
            raise FileExistsError("Existing run requires --resume")
        (OUTPUT / "attempts").mkdir(exist_ok=True)
        shutil.copyfile(result_path, OUTPUT / "attempts" / f"{tag}-{time.time_ns()}.json")
        retained = [Measurement.model_validate(r) for r in json.loads(result_path.read_text())["results"] if r["error"] is None]
    folder = OUTPUT / f"embeddings-{prompts}"
    started = time.perf_counter()
    with MemorySample() as memory:
        pipe = load_renderer()
        # One step on the first case's real inputs: the cached features fit only their own token layout.
        warm = torch.load(folder / f"{cases[0].name}.pt", weights_only=True)
        pipe.cached_text.features = warm["features"].cuda()
        images = prepared[cases[0].name].images()
        width, height = prepared[cases[0].name].size if images else cases[0].size
        with torch.inference_mode():
            pipe(warm["prompt"], reference_images=[images], height=height, width=width, num_steps=1, seed=0,
                 raise_on_caption_issues=False)
        torch.cuda.synchronize()
    protocol = {"arm": tag, "weights": f"{REPO}@{REVISION}", "steps": 12, "sampler": "V4_6_TURBO_12 (mu 1.25, std 2.25, alpha 0.25), no CFG",
                "snapback": "Ideogram's default diff snapback restores unchanged pixels for outputs the size of image 1",
                "seeds": seeds, "gpu": torch.cuda.get_device_name(),
                "timing": "Cached text features; includes reference VAE encoding, sampling, decoding, snapback and both PNG writes",
                "load_and_warmup_seconds": round(time.perf_counter() - started, 3), "load_peak_rss_gib": round(memory.peak_rss / GIB, 3),
                "resident_transformer_gib": round(resident_gib(pipe.conditional_transformer), 3),
                "resident_autoencoder_gib": round(resident_gib(pipe.autoencoder), 3)}
    print(f"Loaded {tag}: {protocol['resident_transformer_gib']} GiB transformer in {protocol['load_and_warmup_seconds']}s", flush=True)
    results = retained
    completed = {(r.case, r.seed) for r in retained}
    failures = 0
    (OUTPUT / "renders").mkdir(exist_ok=True)
    for case in cases:
        item = prepared[case.name]
        cached = torch.load(folder / f"{case.name}.pt", weights_only=True)
        pipe.cached_text.features = cached["features"].cuda()
        images = item.images()
        width, height = item.size if images else case.size
        for seed in seeds:
            if (case.name, seed) in completed:
                continue
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            result = Measurement(arm=tag, case=case.name, seed=seed)
            results.append(result)
            started = time.perf_counter()
            try:
                with MemorySample() as memory, torch.inference_mode():
                    generated = pipe(cached["prompt"], reference_images=[images], height=height, width=width,
                                     seed=seed, raise_on_caption_issues=False)[0]
                    torch.cuda.synchronize()
                    finish_image(item, generated, OUTPUT / "renders" / f"{tag}--{case.name}--{seed}", result)
                    result.seconds = round(time.perf_counter() - started, 3)
                memory.record(result)
                failures = 0
                print(f"DONE {tag} {case.name} {seed}: {result.seconds}s / {result.peak_allocated_gib} GiB", flush=True)
            except Exception as error:
                result.error = f"{type(error).__name__}: {error}"
                failures += 1
                memory.record(result)
                print(f"FAIL {tag} {case.name} {seed}: {result.error}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
            save_json(f"results-{tag}.json", {"protocol": protocol, "results": [r.model_dump() for r in results]})
            if failures >= 2:
                raise RuntimeError("Stopped after two consecutive failures; evidence retained")


def sheets() -> None:
    """One contact sheet per case: input, then every arm's seed 7 and 42."""
    from PIL import ImageFont
    arms = [tag for tag in (KLEIN_ARM, "ideogram46-plain", "ideogram46-magic") if (OUTPUT / f"results-{tag}.json").exists()]
    folder = OUTPUT / "sheets"
    folder.mkdir(exist_ok=True)
    font = ImageFont.load_default(size=22)
    for case in base.selected_cases(None):
        first = case.source or (case.references[0] if case.references else None)
        tiles = [("input", OUTPUT / "assets" / first)] if first else []
        tiles += [(f"{arm} {seed}", OUTPUT / "renders" / f"{arm}--{case.name}--{seed}.png") for arm in arms for seed in SEEDS]
        height = 420
        thumbs = []
        for label, path in tiles:
            if not path.exists():
                continue
            with Image.open(path) as image:
                thumb = image.convert("RGB")
            thumb = thumb.resize((round(thumb.width * height / thumb.height), height), Image.Resampling.LANCZOS)
            ImageDraw.Draw(thumb).text((8, 6), label, fill="white", font=font, stroke_width=2, stroke_fill="black")
            thumbs.append(thumb)
        sheet = Image.new("RGB", (sum(t.width for t in thumbs) + 8 * len(thumbs), height), "white")
        x = 0
        for thumb in thumbs:
            sheet.paste(thumb, (x, 0))
            x += thumb.width + 8
        sheet.save(folder / f"{case.name}.jpg", quality=90)
    print(f"Sheets for {len(arms)} arms in {folder}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "encode", "render", "sheets"), required=True)
    parser.add_argument("--prompts", choices=("plain", "magic"), default="plain")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "encode":
        encode(args.prompts, args.only)
    elif args.stage == "render":
        render(args.prompts, args.only, args.seeds, args.resume)
    else:
        sheets()


if __name__ == "__main__":
    main()
