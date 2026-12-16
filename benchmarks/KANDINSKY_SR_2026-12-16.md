# Kandinsky ImageSR 2.0 — 16 December 2026

Status: local evaluation completed. Best upscaling candidate so far, and since the same day [the 2x option in Export](../docs/guide.md#export).

## Result

[Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (released 24 November 2026, MIT, 7.4 GiB BF16 transformer plus the FLUX.1 schnell VAE) ran on the six frozen sources of the [SeedVR2](SEEDVR2_3B_2026-10-10.md) and [SwinIR](UPSCALING_FIDELITY_2026-10-10.md) tests. One step, no prompt, no seed. A creativity level from 0 to 8 trades source fidelity against invented detail. All **59 outputs** succeeded, without a new `nvlddmkm` event.

- **Faces:** levels 0 and 4 add pores, forehead lines and separate beard hairs while the face stays the same person. SeedVR2 opened the eyes and gave the real photo a retouched look; Kandinsky 0–4 does not.
- **Level 4 is not neutral:** it strengthens freckles and redness on the portrait. Level 8 sharpens hard, invents eyelashes, shifts colour and tone, and starts to look over-processed.
- **Cloth and plants:** denim keeps its own weave at 0 and 4 and gets a new one at 8. Flowers keep their shape at 0 and 4 and are redrawn at 8.
- **Text:** native 2x text stays correct and crisp. Text reduced to half size first comes back malformed at every level, so small unreadable text is not recovered.
- **1x enhancement:** works, but level 0 changes little, and 4 and 8 mostly add contrast and sharpening. 2x is the stronger use.

Export starts at level 2. Levels 2 and 3 were rendered afterwards on the portrait, real photo, denim and man: level 2 adds more pores than 0 with less redness than 4.

## Fidelity

Reconstruction PSNR in dB: the source is halved, enlarged again and compared with the original. Higher is closer; it does not measure how natural the picture looks.

| Case | SwinIR Light | SeedVR2 3B | Kandinsky 0 | Kandinsky 4 | Kandinsky 8 |
|---|---:|---:|---:|---:|---:|
| Man / beard | 39.7 | 30.2 | 34.2 | 31.5 | 27.5 |
| Portrait / skin | 35.5 | 24.3 | 29.5 | 26.7 | 22.8 |
| Real photo | 34.3 | 25.0 | 28.8 | 26.3 | 22.1 |
| Denim | 32.7 | 23.0 | 27.9 | 25.8 | 22.9 |
| Garden | 31.4 | 20.2 | 26.0 | 22.4 | 16.7 |
| Text / lines | 34.8 | 26.2 | 29.1 | 28.4 | 25.8 |

At levels 0 and 4 Kandinsky is closer to the source than SeedVR2 in every case. The mean colour shift in the native renders stays within about 2 of 255 at levels 0 and 4, and reaches 6 at level 8.

## Speed and memory

RTX 5070 Ti 16 GB, PyTorch 2.14.1+cu130, Diffusers 0.41.0, SDPA, 1024 px output tiles with 25% overlap, PyTorch capped at 12 GiB. PNG save is excluded.

| Native case | Output | Tiles | Kandinsky alone | SeedVR2 3B |
|---|---|---:|---:|---:|
| Portrait / real photo, 2x | 1024² | 1 | 1.4 s | 3.5–3.7 s |
| Man, 2x | 1664 × 2432 | 6 | 8.0–10.3 s | 8.9 s |
| Garden / text, 2x | 2048² | 9 | 12–13 s | 9.0–9.3 s |
| Real photo, 4x | 2048² | 9 | 12.4 s | not tested |
| Man, 4x | 3328 × 4864 | | 33 s | not tested |

Alone, it peaks at 11.0 GiB allocated and 11.9 GiB reserved. Repeats at level 4 on the three faces are pixel-identical.

### Beside Klein 9B

The transformer does not fit on the GPU next to a loaded Klein 9B, so its blocks are streamed while Klein stays resident:

- **Diffusers group offload is not usable here.** With `use_stream` and `low_cpu_mem_usage`, available RAM fell to 0.43 GiB after one image and the run was stopped. Retained in `residency-diffusers-offload/`.
- **Reading each block from the safetensors file works.** The `BlockStreamer` in the benchmark pins only two block-sized buffers. Available RAM stayed at 6.5 GiB or more; the peak was 9.3 GiB allocated and 10.7 GiB reserved.
- **Time:** 3.6 s for a 1024² result and 20 s for the 1664 × 2432 man, against 1.4 s and 8–10 s alone.
- **Klein is unaffected:** it was not reloaded, and the edit afterwards is pixel-identical to the one before.
- **The app is faster than this benchmark:** it sends up to 16 tiles through each block before reading the next, so the man takes about 9 s beside Klein, and its tiles are pixel-identical to the reference code.
- The streamed output differs from the standalone output by at most 1 of 255 per channel.

Not tested: the vendor's INT8, W4A8 and GGUF builds (half the size or less), compilation, Apple silicon, and renders of raw Klein results fresh from the app.

## Reproduce

Vendor code and weights stay in the ignored `models/research-cache/kandinsky-imagesr2`. No extra Python package is needed. The vendor asks for Transformers 5.20, but this path does not need it and ran with 5.19.

```powershell
git clone https://github.com/kandinskylab/kandinsky-image-sr.git models/research-cache/kandinsky-imagesr2/src
git -C models/research-cache/kandinsky-imagesr2/src checkout 908daa1a26cf942b1ecb06a0b02cab5776e39bb6
.\backend\.venv\Scripts\hf.exe download kandinskylab/Kandinsky-ImageSR-2.0 --revision 44f95143faaac940723baba66e82ad01e8f0cba7 --local-dir models/research-cache/kandinsky-imagesr2/weights
cd backend
.venv\Scripts\python.exe tools/benchmark_kandinsky_sr.py --stage standalone
.venv\Scripts\python.exe tools/benchmark_kandinsky_sr.py --stage residency
.venv\Scripts\python.exe tools/benchmark_kandinsky_sr.py --stage sheets
```

Tool: [`benchmark_kandinsky_sr.py`](../backend/tools/benchmark_kandinsky_sr.py). The ignored `data/kandinsky-sr-2026-12-16/` holds every PNG, the comparison sheets, `index.html`, `results.json` with weight hashes, and the residency results.
