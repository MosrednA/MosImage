import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { JobStatus } from "./api";
import { paneView, previewCrop, upscaleImage } from "./upscale";

const job = { id: "job-1", kind: "upscale", status: "running", progress: .4, error: null, generation_id: null, generation_ids: [] } satisfies JobStatus;

/** Answers the submit, then each status in turn (the last one repeats), then the picture. */
function engine(statuses: Partial<JobStatus>[]) {
  const calls: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    const path = url.replace(/^https?:\/\/[^/]+/, "");
    calls.push(`${init?.method ?? "GET"} ${path}`);
    if (path.startsWith("/files/")) return new Response("pixels");
    if (path === "/api/upscale") return new Response(JSON.stringify({ ...job, status: "queued", parameters: (init?.body as FormData).get("parameters") }));
    if (path.endsWith("/cancel")) return new Response(JSON.stringify({ ...job, status: "cancelling" }));
    return new Response(JSON.stringify({ ...job, ...(statuses.length > 1 ? statuses.shift() : statuses[0]) }));
  }));
  return calls;
}

beforeEach(() => { vi.stubGlobal("window", { setTimeout: (done: () => void) => setTimeout(done, 0) }); });
afterEach(() => { vi.unstubAllGlobals(); });

describe("enlarging a picture", () => {
  it("reports progress and returns the finished picture", async () => {
    const calls = engine([{}, { status: "completed", image_url: "/files/images/upscales/a.png" }]);
    const seen: number[] = [];
    const result = await upscaleImage(new Blob(["x"]), 3, next => seen.push(next.progress), new AbortController().signal);
    expect(await result.text()).toBe("pixels");
    expect(seen).toEqual([.4]);
    expect(calls).toEqual(["POST /api/upscale", "GET /api/jobs/job-1", "GET /api/jobs/job-1", expect.stringContaining("GET /files/images/upscales/a.png")]);
  });

  it("passes on why the engine failed", async () => {
    engine([{ status: "failed", error: "Out of memory" }]);
    await expect(upscaleImage(new Blob(["x"]), 2, () => {}, new AbortController().signal)).rejects.toThrow("Out of memory");
  });

  it("cancels the job in the engine when aborted", async () => {
    const calls = engine([{}]);
    const controller = new AbortController();
    await expect(upscaleImage(new Blob(["x"]), 2, () => controller.abort(), controller.signal)).rejects.toMatchObject({ name: "AbortError" });
    expect(calls).toContain("POST /api/jobs/job-1/cancel");
  });
});

describe("the preview's place", () => {
  it("stays inside the picture", () => {
    expect(previewCrop({ width: 2000, height: 1000 }, { x: 1000, y: 500 })).toEqual({ x: 744, y: 244, width: 512, height: 512 });
    expect(previewCrop({ width: 2000, height: 1000 }, { x: 5, y: 995 })).toEqual({ x: 0, y: 488, width: 512, height: 512 });
    expect(previewCrop({ width: 300, height: 1000 }, { x: 5, y: 500 })).toEqual({ x: 0, y: 244, width: 300, height: 512 });
  });

  it("shows only pixels the enlarged part has", () => {
    const size = { width: 1400, height: 900 }, pane = { width: 360, height: 360 };
    for (const spot of [{ x: 0, y: 0 }, { x: 700, y: 450 }, { x: 1400, y: 900 }, { x: 90, y: 820 }]) {
      const crop = previewCrop(size, spot), view = paneView(size, spot, pane);
      expect(view.x).toBeGreaterThanOrEqual(crop.x);
      expect(view.y).toBeGreaterThanOrEqual(crop.y);
      expect(view.x + view.width).toBeLessThanOrEqual(crop.x + crop.width);
      expect(view.y + view.height).toBeLessThanOrEqual(crop.y + crop.height);
    }
  });
});
