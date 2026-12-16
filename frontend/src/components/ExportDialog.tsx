import { PointerEvent, useEffect, useMemo, useRef, useState } from "react";
import { JobStatus } from "../api";
import { ImageBox } from "../canvas/context";
import { ImageSize } from "../canvas/coordinates";
import { errorMessage } from "../errors";
import { describeJob } from "../generation/progress";
import { blankCanvas, canvasBlob, decodeImage } from "../layers/bitmaps";
import { DEFAULT_DETAIL, MAX_DETAIL, MAX_UPSCALE_SIDE, UPSCALE, paneView, previewCrop, upscaleImage } from "../upscale";
import { ControlDialog } from "./ControlDialog";

interface Props {
  size: ImageSize;
  /** The picture as you see it, as PNG. */
  picture: () => Promise<File>;
  /** Both save where the user picks, and answer whether they did. */
  onExport: () => Promise<boolean>;
  onExportEnlarged: (image: Blob) => Promise<boolean>;
  onClose: () => void;
}

const PANE = { width: 340, height: 340 };
/** Wait for the slider to rest before enlarging again. */
const SETTLE = 250;

interface Picture { image: HTMLImageElement; file: File; url: string }
interface Preview { crop: string; detail: number; url: string }

export function ExportDialog({ size, picture, onExport, onExportEnlarged, onClose }: Props) {
  const [enlarge, setEnlarge] = useState(false);
  const [detail, setDetail] = useState(DEFAULT_DETAIL);
  const [spot, setSpot] = useState({ x: size.width / 2, y: size.height / 2 });
  const [choosing, setChoosing] = useState(false);
  const [source, setSource] = useState<Picture | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [previewJob, setPreviewJob] = useState<JobStatus | null>(null);
  const [exportJob, setExportJob] = useState<JobStatus | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const urls = useRef(new Map<string, string>());
  const enlarged = useRef<{ detail: number; image: Blob } | null>(null);
  const exporting = useRef<AbortController | null>(null);
  const exportButton = useRef<HTMLButtonElement>(null);
  const crop = useMemo(() => previewCrop(size, spot), [size, spot]);
  const cropKey = `${crop.x},${crop.y}`;
  const view = paneView(size, spot, PANE);
  const tooLarge = Math.max(size.width, size.height) > MAX_UPSCALE_SIDE;

  // Enter exports right away, as before this dialog existed.
  useEffect(() => { exportButton.current?.focus(); }, []);
  useEffect(() => {
    const made = urls.current;
    return () => { exporting.current?.abort(); made.forEach(url => URL.revokeObjectURL(url)); };
  }, []);
  useEffect(() => {
    if (!enlarge || source) return;
    let disposed = false;
    void (async () => {
      try {
        const file = await picture();
        const image = await decodeImage(file);
        if (disposed) return;
        const url = URL.createObjectURL(file);
        urls.current.set("picture", url);
        setSource({ image, file, url });
      } catch (err) { if (!disposed) setError(errorMessage(err)); }
    })();
    return () => { disposed = true; };
  }, [enlarge]);
  useEffect(() => {
    if (!enlarge || !source || choosing || saving) return;
    const key = `${cropKey},${detail}`;
    const known = urls.current.get(key);
    if (known) { setPreview({ crop: cropKey, detail, url: known }); return; }
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setError(null);
      try {
        const part = blankCanvas(crop.width, crop.height);
        part.getContext("2d")!.drawImage(source.image, -crop.x, -crop.y);
        const url = URL.createObjectURL(await upscaleImage(await canvasBlob(part), detail, setPreviewJob, controller.signal));
        urls.current.set(key, url);
        setPreview({ crop: cropKey, detail, url });
      } catch (err) { if (!controller.signal.aborted) setError(errorMessage(err)); }
      finally { if (!controller.signal.aborted) setPreviewJob(null); }
    }, SETTLE);
    return () => { window.clearTimeout(timer); controller.abort(); setPreviewJob(null); };
  }, [enlarge, source, choosing, saving, cropKey, detail]);

  async function save() {
    setSaving(true); setError(null);
    const controller = exporting.current = new AbortController();
    try {
      if (!enlarge) { if (await onExport()) onClose(); return; }
      // Kept, so cancelling Save As costs no second run.
      if (enlarged.current?.detail !== detail) enlarged.current = { detail, image: await upscaleImage(await picture(), detail, setExportJob, controller.signal) };
      setExportJob(null);
      if (await onExportEnlarged(enlarged.current.image)) onClose();
    } catch (err) { if (!controller.signal.aborted) setError(errorMessage(err)); }
    finally { setSaving(false); setExportJob(null); }
  }
  function pick(event: PointerEvent<HTMLDivElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    setSpot({ x: (event.clientX - box.left) / box.width * size.width, y: (event.clientY - box.top) / box.height * size.height });
  }

  const progress = exportJob ? describeJob(exportJob) : null;
  const here = preview?.crop === cropKey;
  // Until the preview has caught up with the slider and the spot, it says so.
  const outdated = !(here && preview.detail === detail) && !choosing && !saving && !error;
  return <ControlDialog title="Export" description="Save the picture with its visible layers." onClose={onClose} wide={enlarge} footer={<>
    {progress && <div className="export-progress" role="status">
      <strong>{progress.title}</strong><small>{progress.detail}</small>
      {progress.percent !== null && <progress max="100" value={progress.percent} />}
    </div>}
    {saving && enlarge && <button onClick={() => exporting.current?.abort()}>Cancel</button>}
    <button ref={exportButton} className="primary" disabled={saving} onClick={() => void save()}>Export</button>
  </>}>
    <fieldset disabled={saving} className="export-options">
      <div className="segmented" role="group" aria-label="Size">
        <button aria-pressed={!enlarge} onClick={() => setEnlarge(false)}>Original</button>
        <button aria-pressed={enlarge} disabled={tooLarge} onClick={() => setEnlarge(true)}>2x with added detail</button>
      </div>
      <span className="export-size">{size.width * (enlarge ? UPSCALE : 1)} × {size.height * (enlarge ? UPSCALE : 1)} px</span>
      {tooLarge && <small>2x works up to {MAX_UPSCALE_SIDE} px per side.</small>}
      {enlarge && <label className="export-detail">Detail
        <span>Faithful</span>
        <input type="range" min="0" max={MAX_DETAIL} step="1" value={detail} onChange={event => setDetail(Number(event.target.value))} />
        <span>Textured</span><output>{detail}</output>
      </label>}
    </fieldset>
    {enlarge && <div className="export-preview">
      <div className="export-map">
        <div className="export-picture" style={{ aspectRatio: `${size.width} / ${size.height}`, width: `min(100%, ${200 * size.width / size.height}px)` }}
          onPointerDown={event => { if (saving) return; event.currentTarget.setPointerCapture(event.pointerId); setChoosing(true); pick(event); }}
          onPointerMove={event => { if (choosing) pick(event); }} onPointerUp={() => setChoosing(false)} onPointerCancel={() => setChoosing(false)}>
          {source && <img src={source.url} alt="" draggable={false} />}
          <i style={{ left: percent(view.x, size.width), top: percent(view.y, size.height), width: percent(view.width, size.width), height: percent(view.height, size.height) }} />
        </div>
        <small>Click the picture to check another spot.</small>
      </div>
      <Pane label="Original" url={source?.url} image={{ x: 0, y: 0, ...size }} view={view} />
      <Pane label={`2x · Detail ${detail}`} url={here ? preview.url : source?.url} image={here ? crop : { x: 0, y: 0, ...size }} view={view}
        status={outdated ? previewJob ? describeJob(previewJob).title : "Enlarging…" : null} />
    </div>}
    {error && <p className="field-error" role="alert">{error}</p>}
  </ControlDialog>;
}

/** A window on an image covering `image` of the picture, showing `view` at the enlarged size. */
function Pane({ label, url, image, view, status }: { label: string; url: string | undefined; image: ImageBox; view: ImageBox; status?: string | null }) {
  return <figure className="export-pane">
    <div style={{ width: view.width * UPSCALE, height: view.height * UPSCALE }}>
      {url && <img src={url} alt={label} draggable={false} style={{
        left: (image.x - view.x) * UPSCALE, top: (image.y - view.y) * UPSCALE, width: image.width * UPSCALE, height: image.height * UPSCALE,
      }} />}
      {status && <span role="status"><span className="spinner" />{status}</span>}
    </div>
    <figcaption>{label}</figcaption>
  </figure>;
}

function percent(part: number, whole: number): string { return `${part / whole * 100}%`; }
