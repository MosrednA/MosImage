import { JobStatus, cancelJob, fileUrl, getJob, submitUpscale } from "./api";
import { ImageBox } from "./canvas/context";

/** The levels of detail the engine knows at 2x: 0 stays closest to the picture, 8 invents the most texture. */
export const MAX_DETAIL = 8;
/** Adds pores and fabric without the redder, freckled skin of the higher levels. */
export const DEFAULT_DETAIL = 2;
export const UPSCALE = 2;
/** The longest side the engine enlarges. */
export const MAX_UPSCALE_SIDE = 4096;
/** Small enough to be quick. The export sees more around the same spot, which changes only the finest texture. */
const PREVIEW_SIDE = 512;
const POLL_INTERVAL = 250;

/** Enlarges a picture in the engine. Aborting also cancels the job there. */
export async function upscaleImage(image: Blob, detail: number, onProgress: (job: JobStatus) => void, signal: AbortSignal): Promise<Blob> {
  const { id } = await submitUpscale(image, detail);
  const cancel = () => { void cancelJob(id).catch(() => { /* The engine is gone, and the job with it. */ }); };
  if (signal.aborted) cancel(); else signal.addEventListener("abort", cancel, { once: true });
  try {
    for (;;) {
      signal.throwIfAborted();
      const job = await getJob(id);
      signal.throwIfAborted();
      if (job.status === "failed") throw new Error(job.error ?? "Enlarging the picture failed.");
      if (job.status === "cancelled") throw new DOMException("Cancelled", "AbortError");
      if (job.status === "completed") {
        if (!job.image_url) throw new Error("The engine returned no picture.");
        const response = await fetch(fileUrl(job.image_url), { signal });
        if (!response.ok) throw new Error("Could not load the enlarged picture.");
        return await response.blob();
      }
      onProgress(job);
      await new Promise(resolve => window.setTimeout(resolve, POLL_INTERVAL));
    }
  } finally { signal.removeEventListener("abort", cancel); }
}

interface Size { width: number; height: number }
interface Point { x: number; y: number }

function clamp(value: number, low: number, high: number): number { return Math.min(Math.max(value, low), Math.max(low, high)); }

/** The part of the picture to enlarge for a preview around `spot`, in whole pixels inside the picture. */
export function previewCrop(size: Size, spot: Point): ImageBox {
  const width = Math.min(size.width, PREVIEW_SIDE), height = Math.min(size.height, PREVIEW_SIDE);
  return {
    x: Math.round(clamp(spot.x - width / 2, 0, size.width - width)),
    y: Math.round(clamp(spot.y - height / 2, 0, size.height - height)), width, height,
  };
}

/** The part of the picture a `pane` (screen pixels) shows around `spot` at the enlarged size, pixel for pixel. */
export function paneView(size: Size, spot: Point, pane: Size): ImageBox {
  const width = Math.min(size.width, pane.width / UPSCALE), height = Math.min(size.height, pane.height / UPSCALE);
  return { x: clamp(spot.x - width / 2, 0, size.width - width), y: clamp(spot.y - height / 2, 0, size.height - height), width, height };
}
