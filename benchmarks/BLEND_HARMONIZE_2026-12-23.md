# Blend in: RMSharmonize LoRA and a wider area — 23 December 2026

Status: local evaluation completed. Recommended: give Blend in a wider area. The LoRA stays optional; nothing is integrated yet.

## Result

[RMSharmonize](https://huggingface.co/rmstools/RMSharmonize-FLUX.2-klein-9B-harmonization-lora) (18 November 2026, 0.3 GB, FLUX Non-Commercial License) is a FLUX.2 Klein 9B LoRA that fits pasted objects into a scene. It was tested against [Blend in](../docs/guide.md) as it is, on five pasted pictures. All **65 renders** succeeded, with zero changed pixels outside the mask and no new `nvlddmkm` event.

- **The area matters more than the LoRA.** Blend in selects the layer plus at most 48 px, which leaves little room for a cast shadow. With the same prompt and strength but 3.5 times that margin, 7 of 10 renders have a clear cast shadow, at the same 6 seconds.
- **The LoRA is more consistent.** With the wide area and full strength it gives a clear shadow in 8 of 10 renders, and contact shade under the boots in the other two (the man). Without it, one ball render hardly changed.
- **The LoRA changes the object more.** It redraws folds, light on cloth and facial shading. In one seed it put a dark patch around the small man's mouth. Anna stays recognisable everywhere.
- **With the narrow area the LoRA adds little**, apart from darker, better matched light in the night scene.
- **Side effect of the wide area:** Blend in also relights the scene inside it. In the night scene it lit up the wall and the poster around Anna. The LoRA does this less.
- **Full strength without the LoRA** keeps the object best, but in most renders it leaves the pasted light as it was.

Shadows were judged by eye by one reviewer, not blind.

## Numbers

RTX 5070 Ti 16 GB, Klein 9B NVFP4, 4 steps, PyTorch capped at 12 GiB. Seconds are the median over the renders and only a rough guide: the `app` arms share one cached prompt, while the other arms name the object and often encode a new prompt first. "Edges kept" is the correlation of luminance edges inside the object before and after: lower means more redrawn, which includes wanted relighting.

| Arm | Strength | Area | Renders | Edges kept | Seconds | Peak GiB |
|---|---:|---|---:|---:|---:|---:|
| `app`, Blend in as it is | 0.6 | narrow | 10 | 0.82 | 6.0 | 10.9 |
| `app-wide` | 0.6 | wide | 10 | 0.78 | 6.1 | 10.9 |
| `plain-full` | 1.0 | narrow | 5 | 0.89 | 8.1 | 11.0 |
| `plain-full-wide` | 1.0 | wide | 10 | 0.85 | 8.0 | 11.0 |
| `lora-0.6` | 0.6 | narrow | 5 | 0.78 | 8.3 | 11.2 |
| `lora-0.6-wide` | 0.6 | wide | 10 | 0.64 | 6.9 | 11.2 |
| `lora-full` | 1.0 | narrow | 5 | 0.71 | 10.7 | 8.4 |
| `lora-full-wide` | 1.0 | wide | 10 | 0.58 | 9.4 | 8.4 |

Peaks near 11 GiB include encoding a new prompt; the full-strength LoRA arms reused cached prompts. Arms with five renders ran with seed 7 only, the others with seeds 7 and 42.

## Method

- **Pictures:** the ViTMatte cutouts of the 20 November cutout test, pasted into the v1 scenes: Anna on the street, the same scene graded to dusk, the man on the garden path, a second mug beside the real one, and the terracotta ball on the counter. The real mug shows where a shadow belongs. The ball's ragged edge is a flaw of its cutout.
- **Route:** the app's own crop, inpaint and compositing steps. The mask copies `layerFootprint` in `frontend/src/layers/bitmaps.ts`.
- **Prompts:** `app` arms use Blend in's prompt. The other arms use the LoRA's training sentence, with the trigger word only when the LoRA is on.
- **LoRA folder:** the LoRA was read from `models/research-cache/rmsharmonize/`. The app recognises it as a Klein 9B LoRA, so it also works from `models/loras/`.

## Next

1. Widen the area of Blend in, mostly below and beside the object, and check it on layers near the picture's edge and close to other objects.
2. Look for a way to keep the scene's own light in that wider area, since dusk scenes suffer most.
3. Keep the LoRA as something the user can add. Its licence is non-commercial, so it should not become a built-in default without a decision on that.

Not tested: Klein 4B, LoRA strengths other than 1.0, the author's 2 steps, areas between narrow and wide, soft shadows drawn separately, and real user layers.

## Reproduce

```powershell
.\backend\.venv\Scripts\hf.exe download rmstools/RMSharmonize-FLUX.2-klein-9B-harmonization-lora --revision e7d2857e65d5e67b811d5b3ad1c4ce930dc3deb6 --local-dir models/research-cache/rmsharmonize
cd backend
.venv\Scripts\python.exe tools/benchmark_blend_harmonize.py --stage prepare
.venv\Scripts\python.exe tools/benchmark_blend_harmonize.py --stage render --seed 7
.venv\Scripts\python.exe tools/benchmark_blend_harmonize.py --stage render --seed 42
.venv\Scripts\python.exe tools/benchmark_blend_harmonize.py --stage sheets --seed 7
```

Tool: [`benchmark_blend_harmonize.py`](../backend/tools/benchmark_blend_harmonize.py). It needs the cutouts in `data/cutout-benchmark-2026-11-20/`. Results are in the ignored `data/blend-harmonize-2026-12-23/`.
