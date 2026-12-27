# MultiMatte cut-outs — 20 November 2026

Status: integrated as the default for Subject and Remove background; the CPU route stays available as Classic. Checked again in the app on 27 December 2026.

## Result

[MultiMatte](https://huggingface.co/feyninc/multimatte) (Apache-2.0) is a SAM 3 model that returns a soft matte in one pass. It ran on eight frozen cases against the CPU route of Grounding DINO, SAM 2.1 Tiny and ViTMatte.

- **Coverage:** it keeps the astronaut's whole suit and helmet, where the CPU route cuts off an arm and the helmet, and a pedestrian's bag. The other subjects match closely.
- **Hair:** slightly softer on fine curls than ViTMatte. That is why Classic stays.
- **People further away** can come out half transparent: one pedestrian does, where the CPU route keeps them solid.
- **Speed:** about 0.16 s of model time against 3.4–7.7 s for a new picture on the CPU.

| Case | CPU route | MultiMatte, model only | Kept: CPU | Kept: MultiMatte |
|---|---:|---:|---:|---:|
| Man | 6.2 s | 0.16 s | 25.2% | 25.3% |
| Astronaut | 3.6 s | 0.16 s | 39.6% | 53.6% |
| Portrait, curls | 7.7 s | 0.16 s | 50.5% | 50.7% |
| Anna, loose hair | 5.8 s | 0.16 s | 25.8% | 26.0% |
| Pedestrians | 4.0 s | 0.15 s | 18.8% | 20.3% |
| "smartphone" | 4.7 s | 0.16 s | 2.2% | 2.2% |
| "yellow mug" | 3.6 s | 0.16 s | 7.0% | 7.1% |
| "terracotta sphere" | 3.4 s | 0.16 s | 2.1% | 2.1% |

"Kept" is the share of the picture above half opacity. There are no reference mattes, so this shows differences, not accuracy.

## Beside Klein 9B

RTX 5070 Ti 16 GB. The weights rest in system memory (1.6 GiB, BF16) and visit the GPU for one cut-out. A warm cut-out takes 0.67 s including both moves and peaks at 7.6 GiB with Klein loaded. Klein is not reloaded and its next edit is pixel-identical. Loading into memory takes 8 s.

Because it uses the GPU, a MultiMatte cut-out joins the GPU lane and waits for a running render. Classic stays in the CPU lane.

## In the app, 27 December 2026

Through the running engine, without Klein loaded: 17 s for the first cut-out including loading, then 0.73 s. Subject and Remove background both worked in the UI. Two fixes came out of the review: the model revision is pinned, and weights that no longer fit on the GPU are moved back instead of staying there in part.

**Naming something that is not there does not fail.** Asked for "a giraffe" in the picture of the man, MultiMatte returns the man. The app never sends it text: Subject and Remove background take the main subject, and Find uses Grounding DINO. A future text cut-out needs a check for this.

Not tested: Apple silicon, and removing the background colour from soft edges in the app (the benchmark's "Halo Refine" column).

## Reproduce

```powershell
.\backend\.venv\Scripts\hf.exe download feyninc/multimatte --revision 748169829565838e710d21d136364ec94dd2094f --local-dir models/research-cache/multimatte/weights
cd backend
.venv\Scripts\python.exe tools/benchmark_cutout_models.py --stage baseline
.venv\Scripts\python.exe tools/benchmark_cutout_models.py --stage multimatte
.venv\Scripts\python.exe tools/benchmark_cutout_models.py --stage residency
.venv\Scripts\python.exe tools/benchmark_cutout_models.py --stage sheets
```

Tool: [`benchmark_cutout_models.py`](../backend/tools/benchmark_cutout_models.py). Results are in the ignored `data/cutout-benchmark-2026-11-20/`.
