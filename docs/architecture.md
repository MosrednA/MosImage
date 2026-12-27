# Architecture

Status: Current reference
Last verified: 2026-10-21

MosImage is two local processes: a FastAPI engine that owns the models, the job queue and all files, and a React UI that talks to it over HTTP on `127.0.0.1:8000`. The optional Tauri shell starts the engine itself and shows the same UI in a desktop window.

```txt
┌──────────────────────────┐   HTTP + JSON / multipart   ┌───────────────────────────────┐
│ React UI (Vite / Tauri)  │ ──────────────────────────▶ │ FastAPI engine                │
│ canvas, layers, masks    │ ◀── job status polling ──── │ routers → services → providers│
└──────────────────────────┘                             │ job queue: GPU lane, CPU lane │
                                                         │ SQLite + data/images/         │
                                                         └───────────────────────────────┘
```

## Backend (`backend/app/`)

### Request flow

1. A router in `routes/` validates the upload and parameters.
2. It submits a job to `jobs.JobManager` and returns a job id at once.
3. The job runs in `services.py` (generation, edit, inpaint, outpaint) or a specialised module (`faces.py`, `enhance.py`, `selection.py`).
4. Services call an `ImageModelProvider` from `models/registry.py` and store results through `storage.py`.
5. The UI polls `GET /api/jobs/{id}` every 250 ms until the job completes, fails or is cancelled. A result shows at once; history and model status refresh in the background.

### Routers (`routes/`)

| Module | Prefix | Endpoints |
|---|---|---|
| `generation.py` | `/api` | generate, edit, inpaint, outpaint, faces and finding them, enhance, generation history |
| `selection.py` | `/api` | point selection, select by text, subject cut-out |
| `upscale.py` | `/api` | export at 2x |
| `jobs.py` | `/api/jobs` | job status and cancellation |
| `documents.py` | `/api/v2` | documents, revisions, layer assets, layers, AI alternatives, undo/redo |
| `references.py` | `/api/v2` | loose and per-document references, subject isolation, name and role (`PATCH /references/{id}`) |
| `loras.py` | `/api` | the files in the LoRA folder and the models each one fits |
| `common.py` | | shared helpers: bounded upload reads, parameter parsing, capability, reference and LoRA checks, `http_errors()` for mapping exceptions to status codes |

`main.py` keeps only the app setup: CORS, static file serving for `/files/images/`, health, system info, engine warm-up, model load/unload and shutdown.

### Jobs

`jobs.py` runs two single-worker lanes: one for GPU work (generation, editing and MultiMatte cut-outs) and one for CPU work (SAM selection, Grounding DINO, ViTMatte). Clicking an object, Find and Classic cut-outs therefore never wait behind a render; MultiMatte cut-outs do. A job's kind sets its lane unless `submit` names one. Each job gets a `JobControl` for progress and cooperative cancellation; `subrange` hands a step its share of the bar, so model loads report as they go (the 9B text encoder per weight, the transformer per block on its way to the GPU). Finished jobs are retained for `MOSIMAGE_JOB_RETENTION_SECONDS`. Under `start.cmd`, `start.sh` or the desktop app, a supervisor restarts the engine when a cancelled GPU call does not yield within eight seconds.

### Model providers (`models/`)

Every runtime sits behind the `ImageModelProvider` protocol in `base.py`. `registry.py` keeps one large pipeline resident at a time to fit 16 GB of VRAM. Every model is FLUX.2 Klein and supports every task: generation, whole-picture edits, masked edits and expansion.

| Provider | File | Role |
|---|---|---|
| FLUX.2 Klein 9B NVFP4 | `flux2_klein_nvfp4.py`, `klein_text_encoder.py` | Quality preset |
| FLUX.2 Klein 4B NVFP4 | `flux2_klein_nvfp4.py` | Fast preset; commercially licensed |
| FLUX.2 Klein 4B BF16 | `flux2_klein.py` | For GPUs without NVFP4 support |
| FLUX.2 Klein 9B (BF16, 8-bit or 4-bit) | `flux2_klein_apple.py`, `klein_text_encoder.py`, `klein_mlx.py` | Quality preset on Apple silicon |
| FLUX.2 Klein 4B (BF16, 8-bit or 4-bit) | `flux2_klein_apple.py`, `klein_mlx.py` | Fast preset on Apple silicon; Specialized outpaint |

The device profile decides which of these the registry offers. `config.py` defaults to the CUDA profile, or on macOS to the Apple silicon profile (`preferred_device=mps`), and names each profile's Quality and Fast model; request defaults, validators and the `preset` field of `/api/models` follow it, and the UI maps its presets to the models the engine reports. `runtime.py` selects CUDA, Metal (MPS) or the CPU, with bfloat16 on either GPU. On Apple silicon CPU and GPU share memory, so the providers keep every component resident, the 9B text encoder stays in BF16 on the GPU (trimmed to the layers Klein reads) and LoRAs attach to loaded weights.

`apple_weights` chooses how a Mac holds the two large components; by default it follows unified memory (BF16 from 64 GB, 8-bit from 48 GB, else 4-bit). With `bf16` the diffusers pipelines run on MPS as above. With `q8` or `q4`, `klein_mlx.py` loads the transformer and the trimmed Qwen3 encoder in MLX and quantizes their block linears at load (affine, groups of 64); embedders, modulation and the output projection stay BF16. Two torch-shaped wrappers take their place in the same diffusers pipelines, so references, masks, the scheduler and the VAE are untouched, and tensors cross between PyTorch and MLX without a copy (DLPack). The MLX modules carry diffusers' layer names, so `KleinLora` attaches the same adapters as a low-rank residual beside the quantized weights, at any scale and detachable. PyTorch and MLX each cache freed Metal buffers; on a Mac the job runner releases both after every GPU job (`runtime.release_cached_memory`). Where Quality's peak does not fit, the Mac also warms up Fast, and `apple_vae_tiling` makes `Flux2KleinAppleProvider._configure_memory` shrink the VAE's tiles from 1024 to 512 px. `system_info` reports `warm_up_model`, and the editor starts on that model's preset.

`nvfp4_runtime.py` loads the native CUDA NVFP4 transformer, shared with the benchmark tools.

`kandinsky_sr.py` is the upscaler behind Export at 2x, a port of the MIT reference code for Kandinsky ImageSR 2.0 Flash (2B). It is not a provider and never replaces the resident model. Fully loaded it does not fit beside Klein 9B with the VAE's working memory, so `WeightsFile` reads one block at a time from the 4 GB safetensors file through two pinned buffers; blocks differ in size, so each gets fresh GPU memory. The VAE works in overlapping tiles of at most 1024 px, but the transformer runs once on the whole picture. Each patch attends to 31 × 31 neighbours, so blocks go through the picture in bands of rows with the same result, and the enlarged input and the result are only ever held in parts. The largest export, 8192 × 8192, peaks at 10.3 GiB allocated including Klein. The CUDA cache is emptied between the stages; without that the largest export spilled into system memory and took twice as long. Output differs from the reference by 0.1 to 0.2 of 255 on average (0.5 for a very small picture), because the attention norms stay in float32 and the edge is padded before enlarging. Every job loads the upscaler and gives its memory back, because loading takes about 0.2 seconds. `/api/system` reports `can_upscale`, which is false without CUDA; the UI then exports without asking for a size. `data/images/upscales/` holds only the newest result, since the app fetches it at once and saves it where the user picks.

Klein providers encode each prompt once and cache the embeddings. After a new encode they empty the CUDA cache. The 9B text encoder's weights (about 5 GiB) pass through the GPU per prompt, and Windows' system-memory fallback never makes an allocation fail. Without that step, the caching allocator kept those blocks while the denoiser's next allocations went to system RAM, about 20 times slower.

`klein_lora.py` provides reversible transformer-only low-rank residuals. `lora_pairs` reads the FLUX.2 exports Diffusers reads (ai-toolkit, ComfyUI, kohya, PEFT, Diffusers) through Diffusers' own converters, folds alpha in from `.alpha` keys or the PEFT adapter metadata, and rejects DoRA, text-encoder layers and unknown keys instead of applying part of a file. It wraps BF16 or native NVFP4 linears, validates all targets before attachment and restores original modules on detach. Residuals stack: each `LoraLinear` wraps the layer below it, and `unstack` takes any one out of the chain, whatever its position. Packed NVFP4 weights and scale buffers remain intact. App providers lazily resolve pinned, SHA-256-verified checkpoints under `models/adapters/` only for enabled options. Consistency V2 attaches at 0.6 on distilled 9B; FAL attaches at 1.1 before 4B placement/offload. The detail enhancer attaches on 9B for Enhance and Faithful Fix faces at the requested scale; it and Consistency patch the same 112 linears, so the provider detaches one before attaching the other. `EditRequest.strength` below 1 runs a whole-picture edit through the inpaint pipeline with a full mask, so only the later steps are redrawn. Ordinary jobs reset unused adapters to zero. Unload and failed initial placement release adapter references with the shared pipeline. The research-only undistilled Base 4B model is absent from the registry. The [candidate report](../benchmarks/QUALITY_CANDIDATES_2026-10-09.md) preserves compatibility evidence and visual limits.

The user's own LoRAs live in `settings.lora_dir` (`models/loras/`). `loras.py` matches each file to an architecture (`klein-4b` or `klein-9b`, which every provider's `ModelInfo` reports) by comparing its LoRA pairs, read as meta tensors, with the linear shapes of an empty transformer built from each model's config; the result is cached by path, modification time and size. Requests carry `loras: [{name, scale}]` (at most three, unique, scale up to 2); `check_loras` refuses a missing, unreadable or mismatched file before the job is queued. Every provider call runs `_configure_loras` after the built-in adapters: it detaches LoRAs no longer chosen or whose file changed, attaches new ones on top, and sets each scale. Specialized outpaint configures none, and unload drops them with the pipeline. Fix faces and Enhance pass the request's LoRAs to every crop or tile they render.

### Image processing

| Module | Purpose |
|---|---|
| `compositing.py` | Context crops, model sizing, separate generation/blend masks, colour-drift correction, seam matching, grain matching and protected compositing |
| `selection.py` | SAM 2.1 Tiny point selection, text selection and subject cut-outs |
| `detection.py` | Grounding DINO tiny text-to-box detection |
| `multimatte.py` | MultiMatte (SAM 3) cut-outs on the GPU, the default; the weights rest in system memory on CUDA |
| `matting.py` | ViTMatte edge refinement for hair and fur, for Classic cut-outs |
| `faces.py` | Face detection, crop, re-render and blend for Fix faces |
| `enhance.py` | Tile layout, tone keeping and overlap blending for Enhance |
| `upscale.py` | Transparency and the stored result for Export at 2x |

Masked edits use opaque generation coverage inside the selected footprint and the original soft alpha for final compositing. Expansion grows its generation mask by 32 pixels after resizing to model resolution, while its final blend reaches only 16 native pixels into the original. Colour-drift reference pixels exclude the larger regenerated footprint. Inpaint grows its generation mask by one 16 px token after resizing; the tone offset in that hidden ring is carried into the selection with a tolerance, so only small offsets move. Grain lost to the model is restored as seeded monochrome noise measured outside the selection. After a cancel or a rejected request the model stays loaded; other failures unload it, since GPU memory may be in an unknown state. The service chooses the named inpaint or outpaint workspace; providers receive the prepared image and mask through the existing interface. [Paired validation](../benchmarks/EDIT_MASK_RESULTS_2026-10-09.md) records visual limits, protected pixels and runtime measurements.

Optional Fine detail sends the contextual selected crop through `provider.edit` at full strength, then uses the same protected compositor. Specialized outpaint sends the full green-border canvas through `provider.outpaint` on distilled Fast4, then maps the full result into the outpaint workspace for protected seam compositing. The API rejects incompatible models, sampling and operations before queueing. Generation migration `generations.0004_quality_options` stores `consistency_lora`, `detail_crop` and `specialized_outpaint` as booleans; older records default to false. Migration `generations.0005_loras` stores the own LoRAs used as JSON; older records read as none. `qualityOptions` in EditorSettings derives effective options from the current operation while retaining previous model, sampler and strength preferences; it also keeps only the chosen LoRAs that fit the effective model, and none for Specialized outpaint. `LoraControls` lists `/api/loras`, and `generation/loras.ts` decides why a LoRA cannot be switched on.

### Storage

- `storage.py` runs SQLite with WAL and named migrations, and records generation history.
- `documents.py` stores documents, revisions, AI alternatives, undo and redo. A stale base revision raises `RevisionConflict`, which the API returns as HTTP 409.
- `layers.py` stores layer images (RGBA PNG) and masks (greyscale PNG). The opened picture is the bottom layer, `background`, which points at the document image itself; `revisions.composite_image_path` remains the canvas image that sets the size and the library thumbnail. An AI layer that replaced another keeps its `original_id`. A switched-off mask is kept with `mask_enabled: false`; stacks saved before that flag existed load with their masks on. A layer can hold up to eight same-sized `variant_paths`, the AI proposals it was applied with; `image_path` is the one shown and the others stay on disk until the document goes.
- `references.py` stores reference images, their optional isolated subjects and their role (subject, clothing, pose or style), which the Klein prompts turn into a sentence per reference.

All files live under `data/`. Only `data/images/` is served over HTTP.

## Frontend (`frontend/src/`)

`App.tsx` coordinates editor commands, keyboard handling, crop/application flow and document state through hooks and components. Model execution stays in the backend; canvas, mask and layer helpers live in their own modules.

| Folder | Contents |
|---|---|
| `api.ts` | Typed client for every endpoint |
| `engineStartup.ts`, `splash.ts` | Engine start: retrying until the engine answers and the failure text, and handing `index.html`'s loading logo to the startup screen |
| `upscale.ts` | Export at 2x: running the engine job, and which part of the picture a preview shows |
| `hooks/` | State and side effects: engine connection and warm-up (`useEngine`), job submission and polling (`useJobRunner`), the visible picture and exports (`usePicture`), selection tools (`useSelectionTools`), layers, references, result preview and keyboard/paste handling |
| `generation/` | Pure logic: what a command submits (`submission.ts`), when it can run and what the hint says (`commandState.ts`), operations, presets, aspect ratios and progress text |
| `canvas/` | Editor canvas, viewport, mask and sketch layers, crop and expansion canvases, selection and mask-brush bars |
| `layers/` | Layer stack, transform geometry, bitmap helpers (mask display, selection to layer mask) and the soft mask brush (`brush.ts`) |
| `masks/` | Mask operations and refinement. The signed distance field for soft edges runs in a Web Worker (`maskWorker.ts` via `fieldWorker.ts`), with a synchronous fallback |
| `components/` | Panels, dialogs, top bar, tool rail, proposal tray, library and the startup screen |

Most of the logic in `generation/`, `masks/` and `layers/` is pure and covered by Vitest tests next to each module.

The UI runs in Chromium (WebView2 on Windows) and in WebKit (Safari, and the macOS app). Two WebKit differences matter for pixels: its `createImageBitmap` dithers, which turned black selection pixels into faint noise, so `decodeImage` in `layers/bitmaps.ts` decodes files through an `<img>`, which is exact in both engines; and its 2D canvas has no `filter`, so layer footprints blur in script (`layers/blur.ts`) in both. A trackpad pinch arrives as Ctrl + wheel in Chromium and as gesture events in WebKit; `useViewport` zooms on both. `platform.ts` labels shortcuts with ⌘ and ⌥ on a Mac; the handlers accept Ctrl and Cmd everywhere.

## Desktop shell (`frontend/src-tauri/`)

The Tauri app starts the engine from `backend/.venv` without a console window and logs to `data/logs/engine.log`. Its window opens in the app's background colour, set in both `tauri.conf.json` and `tauri.windows.conf.json` because the Windows file replaces the window list. If an engine is already running on port 8000, the app reuses it. It restarts the engine after a crash or hard cancel. On close it shuts the engine down through `/api/shutdown`, using a per-launch token. A Windows job object also ends the engine if the app itself crashes; on macOS and Linux the engine watches its parent process (`MOSIMAGE_EXIT_WITH_PARENT`) and exits once it is gone.
