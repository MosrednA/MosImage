# Steppe-Flux.2 — 27 December 2026

Status: local evaluation completed. Not recommended for Export; Kandinsky ImageSR 2.0 Flash stays. No app code changed. The user has not judged the crops yet.

## Result

[Steppe-Flux.2](https://huggingface.co/TensorForger/Steppe-Flux.2) (MIT, 192M parameters, 385 MB) enlarges latents of the FLUX.2 VAE in one step, without a prompt. It could therefore share the VAE that Klein already keeps loaded. The default 200M one-step model ran on the six frozen sources of the [Kandinsky Flash evaluation](KANDINSKY_FLASH_2026-12-23.md): **30 settings, each rendered twice** with identical results, and no new `nvlddmkm` event. The question came from [Steppe-Wan2.1](https://huggingface.co/TensorForger/Steppe-Wan2.1), which does not support FLUX.2 latents.

- **Look:** Steppe sharpens what is there and adds little. Skin stays as smooth as the source, where Flash draws pores, beard hairs and denim weave. Smooth skin is why the user rejected the October upscalers.
- **Artifacts at detail 0.9**, the vendor's default: a fine regular mesh over the plain red jacket and speckles in the garden's leaves. At 0.7 the mesh is fainter, but skin is smoother still.
- **Text** is clean and close to Flash.
- **Speed:** 2.1 s instead of 5.7 s for the large picture beside Klein 9B.
- **Fidelity** in native 2x is higher in four of six cases, mostly because less is added.

This is one reviewer's reading of the matched crops, not a blind comparison.

## Beside Klein 9B

RTX 5070 Ti 16 GB, PyTorch capped at 12 GiB, same session. Flash is the app's own Export route at detail 2, opening included; Steppe runs at 0.9, already loaded. Times include saving the PNG. Second of two runs:

| Case | Output | Flash | Steppe | Peak allocated, Flash / Steppe |
|---|---|---:|---:|---:|
| Portrait | 1024² | 1.8 s | 0.5 s | 9.2 / 8.4 GiB |
| Man | 1664 × 2432 | 5.7 s | 2.1 s | 9.0 / 8.3 GiB |
| Largest export | 8192² | about 100 s (23 December) | 41 s | 10.3 / 8.8 GiB |

Steppe loads in 0.9 s and adds 0.4 GiB beside Klein, so it needs no streaming from disk. Klein's edit afterwards is pixel-identical to the one before, and the man is pixel-identical to the run without Klein. The 8192² picture is the garden enlarged to 4096² first: it measures time and memory, not quality.

## Fidelity

PSNR in dB against the source; higher is closer. It rewards adding nothing and does not measure how natural the picture looks. "VAE only" is the source encoded and decoded by the FLUX.2 VAE without enlarging.

| Case | Native: Flash 2 | Steppe auto | Steppe 0.7 | Steppe 0.9 | VAE only | Reconstruct: Flash 0 | Flash 4 | Steppe auto | Steppe 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Man / beard | 36.9 | 38.9 | 38.7 | 38.0 | 41.1 | 34.8 | 31.8 | 34.0 | 30.8 |
| Portrait / skin | 30.2 | 36.3 | 36.9 | 34.2 | 36.8 | 30.5 | 26.6 | 28.4 | 28.2 |
| Real photo | 33.0 | 34.8 | 34.8 | 34.7 | 34.8 | 29.6 | 26.3 | 28.6 | 26.9 |
| Denim | 28.1 | 33.0 | 33.3 | 32.4 | 33.5 | 29.2 | 25.7 | 26.9 | 26.9 |
| Garden | 29.8 | 27.7 | 28.0 | 25.9 | 32.5 | 26.1 | 22.7 | 21.4 | 21.6 |
| Text / lines | 36.8 | 35.2 | 35.0 | 34.9 | 38.3 | 29.2 | 29.2 | 30.4 | 30.3 |

The vendor's own sharpness measure does not separate the two: at 0.9 the portrait scores 0.81 against 0.78 for Flash at detail 2, while only Flash shows pores. It counts fine noise and structure alike.

## A measurement error on the way

The first run decoded results above 1024² with diffusers' VAE tiles and made Steppe look far worse than it is. Each tile gets its own normalization, so broad colours shift. On the garden, the same latents scored 25.9 dB in tiles and 31.2 dB decoded whole, which peaks at 10.1 GiB and does not fit beside Klein. Steppe's own banding of large pictures was not the cause (25.9 dB with and without).

All figures above use Export's own soft tile overlaps and its colour correction (`with_colours_of`) instead, exactly as Flash does. That raised the man from 30.9 to 38.9 dB. The garden stays at 27.7 dB there, below its whole decode. Anything else that decodes FLUX.2 latents above 1024² in tiles needs the same correction; see also the [notes on VAE tiles](../docs/notes/2026-10-11-apple-vae-tiles.md).

Not tested: the 20M and multi-step models, guidance above 1, other seeds, 4x in two passes, Steppe 2 with its AyVAE and transparency, applying it to Klein's latents before they are decoded, and Apple silicon.

## Reproduce

```powershell
git clone https://github.com/TensorForger/ComfyUI-Steppe.git models/research-cache/steppe/src
git -C models/research-cache/steppe/src checkout cc222d13a104fa80c2729422766076dccc12e586
.\backend\.venv\Scripts\hf.exe download TensorForger/Steppe-Flux.2 steppe_flux_2_200M_1step.safetensors --revision ed6867c62927f79fc6d1d5b3ab0aad33d1e2aa71 --local-dir models/research-cache/steppe/weights
cd backend
.venv\Scripts\python.exe tools/benchmark_steppe.py --stage standalone
.venv\Scripts\python.exe tools/benchmark_steppe.py --stage residency
.venv\Scripts\python.exe tools/benchmark_steppe.py --stage sheets
```

Tool: [`benchmark_steppe.py`](../backend/tools/benchmark_steppe.py). The sheets need the Flash benchmark's outputs in `data/kandinsky-flash-2026-12-23/`. Results are in the ignored `data/steppe-2026-12-27/`.
