from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from .config import settings
from .jobs import JobControl
from .runtime import empty_cache, selected_device

if TYPE_CHECKING:
    from transformers import Sam3Model, Sam3Processor

# Only the checkpoint and processor files needed for inference; skip README assets.
_REPO_PATTERNS = (
    "config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
# The network is rebuilt by hand from this revision's config, so another one may not load.
_REVISION = "748169829565838e710d21d136364ec94dd2094f"
_DEFAULT_PROMPT = "the main foreground subject"


class MultiMatter:
    """Promptable SAM 3 alpha matting (feyninc/multimatte) loaded natively in Transformers.

    On discrete CUDA GPUs the weights stay in CPU RAM as BF16 (~1.6 GiB) between jobs
    and move to CUDA only for the cutout pass, so FLUX.2 Klein stays resident without
    adding to its peak generation VRAM. On Apple silicon unified memory, CPU and GPU
    share RAM, so the weights stay on MPS in BF16.
    """

    model_id = "feyninc/multimatte"

    def __init__(self) -> None:
        self._model: Sam3Model | None = None
        self._processor: Sam3Processor | None = None
        self._default_prompt: str = _DEFAULT_PROMPT
        self._image_size: int = 1008
        self._device: str = "cpu"
        self._dtype: Any = None
        self._lock = Lock()

    def predict(self, image: Image.Image, text: str = "", control: JobControl | None = None) -> np.ndarray:
        """Returns an 8-bit continuous alpha matte matching ``image.size``."""
        import torch
        import torch.nn.functional as F

        rgb = image.convert("RGB")
        prompt = text.strip()
        with self._lock:
            if control:
                control.raise_if_cancelled()
            if self._model is None and control:
                control.set_phase("loading", "MultiMatte")
            self._ensure_model()
            model, processor = self._model, self._processor
            if model is None or processor is None:
                raise RuntimeError("MultiMatte model was not loaded")
            if control:
                control.set_progress(0.25)
                activity = f"Looking for “{prompt}”" if prompt else "Finding the subject"
                control.set_phase("preparing", activity)

            query = prompt or self._default_prompt
            inputs = processor(images=rgb, text=query, return_tensors="pt")
            run_device = self._device
            offload_cuda = run_device == "cuda"
            try:
                if offload_cuda:
                    # Inside the try, so a full card does not keep part of the weights.
                    empty_cache(torch)
                    model.to("cuda")
                pixel_values = inputs["pixel_values"].to(device=run_device, dtype=self._dtype)
                input_ids = inputs["input_ids"].to(device=run_device)
                attention_mask = inputs["attention_mask"].to(device=run_device)
                if control:
                    control.set_progress(0.5)
                    control.set_phase("finishing", "Refining edges")
                with torch.inference_mode():
                    outputs = model(
                        pixel_values=pixel_values,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                    )
                    matte = outputs.semantic_seg
                    if matte is None:
                        raise RuntimeError("MultiMatte returned no alpha matte")
                    logits = F.interpolate(
                        matte.float(),
                        size=(self._image_size, self._image_size),
                        mode="bilinear",
                        align_corners=False,
                    )
                    probs = logits.sigmoid()
                    alpha = F.interpolate(
                        probs,
                        size=(rgb.height, rgb.width),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    result = (alpha.clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            finally:
                if offload_cuda:
                    model.to("cpu")
                    empty_cache(torch)
        return result

    def unload(self) -> None:
        import torch

        with self._lock:
            self._model = None
            self._processor = None
            empty_cache(torch)

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        import torch

        weights_dir = self._download_weights()
        device = selected_device(torch)
        dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
        # Discrete CUDA GPUs keep weights in CPU RAM between cutouts; MPS shares unified memory.
        resting_device = "cpu" if device == "cuda" else device
        model, processor, default_prompt, image_size = _load_checkpoint(weights_dir, resting_device, dtype)
        self._model = model
        self._processor = processor
        self._default_prompt = default_prompt
        self._image_size = image_size
        self._device = device
        self._dtype = dtype

    def _download_weights(self) -> Path:
        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                self.model_id,
                revision=_REVISION,
                allow_patterns=list(_REPO_PATTERNS),
                token=settings.huggingface_token,
            )
        )


def _load_checkpoint(weights_dir: Path, device: str, dtype: Any) -> tuple[Sam3Model, Sam3Processor, str, int]:
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, CLIPTextConfig, Sam3Config, Sam3Model, Sam3Processor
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
            backbone_feature_sizes=[[int(grid * scale), int(grid * scale)] for scale in (4.0, 2.0, 1.0)],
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
    state = {key[6:] if key.startswith("model.") else key: value for key, value in raw.items()}
    model.load_state_dict(state, strict=True)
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
    default_prompt = str(cfg.get("default_prompt", _DEFAULT_PROMPT))
    return model, processor, default_prompt, image_size


multimatter = MultiMatter()
