# Kandinsky ImageSR 2.0 Flash — 23 December 2026

Status: local evaluation completed. Flash replaced the 4B model in Export at 2x the same day; see [Integration](#integration). The tables compare it with the app as it was before.

## Result

[Kandinsky ImageSR 2.0 Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash) (released 18 December 2026, MIT) is a 2B version of the [4B upscaler](KANDINSKY_SR_2026-12-16.md) behind [Export at 2x](../docs/guide.md#export). It has the same one step, the same creativity levels 0 to 8 and no prompt or seed. It ran on the same six frozen sources: **24 settings, each rendered twice** with identical results, and no new `nvlddmkm` event.

- **Quality:** in the matched crops at levels 2 and 4 the faces, beard, denim, flowers and text look nearly the same as with 4B. This is one reviewer's reading of the sheets, not a blind comparison.
- **Fidelity:** closer to the source than 4B in all six cases at level 4 (native, scaled back to the source size). In the reconstruction test it is closer in all six at level 0 and in four of six at level 4.
- **Speed:** about 40% less time than the app's current route beside Klein 9B for the large picture, and more for a small one.
- **Fully loaded it does not fit beside Klein.** Streamed block by block from disk, as the app already does with 4B, it does.

## Beside Klein 9B

RTX 5070 Ti 16 GB, PyTorch 2.14.1+cu130, Diffusers 0.41.0, PyTorch capped at 12 GiB, detail 2, same session. Times include saving the PNG.

| Case | Output | App today (4B, streamed) | Flash, streamed |
|---|---|---:|---:|
| Portrait | 1024² | 3.8 s | 2.3 s first, 1.3 s after |
| Man | 1664 × 2432 | 8.6 s | 5.2 s |

The app's figure includes opening the model, which it does for every export; opening Flash's streamed route takes another 0.3 s. Peak memory is about the same: 9.2 GiB allocated and 10.7 GiB reserved, against 9.5 and 10.8 GiB. Klein's edit afterwards is pixel-identical to the one before.

**Failed attempt:** with all of Flash on the GPU (3.8 GiB) next to Klein (5.6 GiB), the first upscale ran out of the 12 GiB budget. The VAE needs about 3.4 GiB of working memory on top. Retained in `residency/results-fully-loaded-oom.json`.

Streaming changes the output slightly: at most 10 of 255 per channel, 0.1 to 0.2 on average. The vendor's loader rounds the attention norms to bfloat16, while the streamed route uses them in float32, as stored.

## Alone

| Native 2x | Output | 4B (16 December) | Flash |
|---|---|---:|---:|
| Portrait / real photo / denim | 1024² | 1.4 s | 1.0 s |
| Man | 1664 × 2432 | 8.0–10.3 s | 4.8 s |
| Garden / text | 2048² | 12–13 s | 5.2 s |

Flash computes one shared latent for the whole picture, so it does not repeat work where tiles overlap. The gain therefore grows with the size of the picture. It peaks at 7.4 GiB allocated and 8.9 GiB reserved.

These times are **without NATTEN**, the library the vendor recommends for its neighborhood attention. NATTEN has no Windows wheel, and its Windows build is experimental. Flash then falls back to plain PyTorch attention, which is what is measured here. The Triton kernels are not available on Windows either.

## Fidelity

PSNR in dB against the source; higher is closer. It does not measure how natural the picture looks.

| Case | Reconstruct 0: 4B | Flash | Reconstruct 4: 4B | Flash | Native 4: 4B | Flash |
|---|---:|---:|---:|---:|---:|---:|
| Man / beard | 34.2 | 34.8 | 31.5 | 31.8 | 35.3 | 36.0 |
| Portrait / skin | 29.5 | 30.5 | 26.7 | 26.6 | 28.6 | 29.3 |
| Real photo | 28.8 | 29.6 | 26.3 | 26.3 | 31.1 | 31.8 |
| Denim | 27.9 | 29.2 | 25.8 | 25.7 | 25.7 | 27.2 |
| Garden | 26.0 | 26.1 | 22.4 | 22.7 | 26.9 | 28.9 |
| Text / lines | 29.1 | 29.2 | 28.4 | 29.2 | 34.0 | 36.0 |

Flash ends with a wavelet correction that pulls the low frequencies back to the input, which probably explains part of the gain.

## Integration

`backend/app/models/kandinsky_sr.py` is now a port of the Flash route: encode in tiles, one transformer pass over the whole picture, decode in tiles, then the wavelet correction. Measured with the app's code on the same machine:

| Beside Klein 9B, detail 2 | Output | Seconds, opening included | Peak allocated / reserved |
|---|---|---:|---:|
| Preview | 1024² | 1.6–3.0 | 9.2 / 10.7 GiB |
| Man | 1664 × 2432 | 5.4 | 9.0 / 9.6 GiB |
| Largest export | 8192² | 100 | 10.3 / 10.9 GiB |

- **Same picture as the vendor's code:** 0.1 to 0.2 of 255 difference on average and at most 26, on three pictures up to 3000². A 333 × 190 picture, mostly padding, differs by 0.5. Two causes are known: float32 attention norms and padding before enlarging. The VAE in bfloat16 magnifies tiny input differences: a change of 0.000001 moves single latents by almost 1.
- **Klein stays loaded** and renders pixel-identically afterwards. No new `nvlddmkm` event.
- **Preview against export:** they differ by 0.4 to 4.3 of 255 on average at four spots, the same as with 4B (0.0 to 4.3), and look the same side by side. A larger preview crop of 768 px helped at one spot only and took longer, so the crop stays 512 px.
- **What the largest size needed:** the first version ran out of the 12 GiB budget, then of system memory. The fixes were attention in bands of rows, holding the enlarged input and the result only in parts, and emptying the CUDA cache between stages. The last one took the time from 204 to 100 seconds, because the full card had spilled into system memory.

Not tested: levels other than 0, 2 and 4, 4x, 1x enhancement, the TAEF1 autoencoder, the INT8, W4A8 and GGUF builds, and Apple silicon.

## Reproduce

The `residency` stage compared the app's 4B route, so run it on commit `a5e9b9d` or earlier; later the app itself runs Flash.

```powershell
git clone https://github.com/kandinskylab/kandinsky-image-sr.git models/research-cache/kandinsky-flash/src
git -C models/research-cache/kandinsky-flash/src checkout f8119222e190be41486adda7c5153751c198ff39
.\backend\.venv\Scripts\hf.exe download kandinskylab/Kandinsky-ImageSR-2.0-Flash --revision 18fa6a871d88c80bc02c92cfe36e8d8eaf98bff6 --local-dir models/research-cache/kandinsky-flash/weights
cd backend
.venv\Scripts\python.exe tools/benchmark_kandinsky_flash.py --stage standalone
.venv\Scripts\python.exe tools/benchmark_kandinsky_flash.py --stage residency
.venv\Scripts\python.exe tools/benchmark_kandinsky_flash.py --stage sheets
```

Tool: [`benchmark_kandinsky_flash.py`](../backend/tools/benchmark_kandinsky_flash.py). It needs the 4B benchmark's outputs in `data/kandinsky-sr-2026-12-16/` for the comparison. Results are in the ignored `data/kandinsky-flash-2026-12-23/`.
