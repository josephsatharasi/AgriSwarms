import { useRef, useState } from "react";

const API_URL = "/api/analyze";

function StatCard({ label, value, hint, tone = "slate" }) {
  const tones = {
    slate: "text-slate-900",
    green: "text-emerald-600",
    red: "text-rose-600",
    amber: "text-amber-600",
  };
  return (
    <div className="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-200">
      <p className="text-sm font-medium text-slate-500">{label}</p>
      <p className={`mt-2 text-3xl font-semibold tracking-tight ${tones[tone]}`}>{value}</p>
      {hint && <p className="mt-1 text-xs text-slate-400">{hint}</p>}
    </div>
  );
}

function ImagePanel({ title, src, placeholder }) {
  return (
    <div className="flex flex-col rounded-2xl bg-white p-4 shadow-sm ring-1 ring-slate-200">
      <p className="mb-3 text-sm font-semibold text-slate-700">{title}</p>
      <div className="flex aspect-[4/3] items-center justify-center overflow-hidden rounded-xl bg-slate-100">
        {src ? (
          <img src={src} alt={title} className="h-full w-full object-contain" />
        ) : (
          <span className="px-6 text-center text-sm text-slate-400">{placeholder}</span>
        )}
      </div>
    </div>
  );
}

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  function chooseFile(f) {
    if (!f) return;
    if (!f.type.startsWith("image/")) {
      setError("Please choose an image file.");
      return;
    }
    setError("");
    setResult(null);
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
  }

  async function analyse() {
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(API_URL, { method: "POST", body: form });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || "Something went wrong.");
      setResult(body);
    } catch (err) {
      setError(err.message || "Could not reach the server. Is the backend running?");
    } finally {
      setLoading(false);
    }
  }

  const share = result?.class_share_percent;

  return (
    <div className="min-h-screen">
      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-600 text-lg font-bold text-white">
              A
            </div>
            <div>
              <h1 className="text-lg font-semibold text-slate-900">AgriSwarms</h1>
              <p className="text-xs text-slate-500">Weed and crop recognition from drone images</p>
            </div>
          </div>
          <span className="hidden rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700 sm:inline">
            U-Net · ResNet-18 · RGB
          </span>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-8 px-4 py-8 sm:px-6">
        {/* Intro */}
        <section className="rounded-2xl bg-gradient-to-br from-emerald-600 to-teal-700 p-6 text-white shadow-sm sm:p-8">
          <h2 className="text-2xl font-semibold sm:text-3xl">Where are the weeds?</h2>
          <p className="mt-2 max-w-2xl text-sm text-emerald-50 sm:text-base">
            Upload a top-down drone photo of a field. The model labels every pixel as soil, crop or
            weed, and estimates how much of the field a targeted sprayer would need to cover.
          </p>
          <p className="mt-3 max-w-2xl text-xs text-emerald-100">
            This is a recognition system. It does not spray anything. The saving is an area estimate.
          </p>
        </section>

        {/* Upload */}
        <section className="grid gap-6 lg:grid-cols-2">
          <div className="rounded-2xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
            <h3 className="text-base font-semibold text-slate-900">1. Choose an image</h3>
            <div
              onClick={() => inputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                chooseFile(e.dataTransfer.files?.[0]);
              }}
              className={`mt-4 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-8 text-center transition ${
                dragging ? "border-emerald-500 bg-emerald-50" : "border-slate-300 hover:border-emerald-400 hover:bg-slate-50"
              }`}
            >
              <p className="text-sm font-medium text-slate-700">Drop an image here, or click to browse</p>
              <p className="mt-1 text-xs text-slate-400">JPG, PNG, WEBP or TIFF, up to 15 MB</p>
              <input
                ref={inputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => chooseFile(e.target.files?.[0])}
              />
            </div>

            {file && (
              <p className="mt-3 truncate text-xs text-slate-500">Selected: {file.name}</p>
            )}

            <button
              onClick={analyse}
              disabled={!file || loading}
              className="mt-5 w-full rounded-xl bg-emerald-600 px-4 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-slate-300"
            >
              {loading ? "Analysing..." : "2. Analyse image"}
            </button>

            {error && (
              <p className="mt-4 rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-700 ring-1 ring-rose-200">
                {error}
              </p>
            )}

            <div className="mt-6 flex flex-wrap gap-3 text-xs text-slate-600">
              <span className="flex items-center gap-2"><i className="h-3 w-3 rounded bg-emerald-600" /> Crop</span>
              <span className="flex items-center gap-2"><i className="h-3 w-3 rounded bg-rose-600" /> Weed</span>
              <span className="flex items-center gap-2"><i className="h-3 w-3 rounded bg-black" /> Soil</span>
            </div>
          </div>

          <ImagePanel
            title="Your image"
            src={previewUrl}
            placeholder="Your image will appear here"
          />
        </section>

        {/* Results */}
        {result && (
          <section className="space-y-6">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <StatCard label="Crop" value={`${share.crop}%`} hint="of the image" tone="green" />
              <StatCard label="Weed" value={`${share.weed}%`} hint={`${result.weed_pixels.toLocaleString()} pixels`} tone="red" />
              <StatCard label="Soil" value={`${share.soil}%`} hint="of the image" />
              <StatCard
                label="Estimated saving"
                value={`${result.estimated_saving_percent}%`}
                hint={`Targeted spray covers ${result.spray_share_percent}% of the field`}
                tone="amber"
              />
            </div>

            <div className="grid gap-6 md:grid-cols-2">
              <ImagePanel title="Original" src={`data:image/png;base64,${result.original_png}`} />
              <ImagePanel title="Prediction" src={`data:image/png;base64,${result.overlay_png}`} />
            </div>

            <div className="rounded-2xl bg-white p-6 text-sm text-slate-600 shadow-sm ring-1 ring-slate-200">
              <h3 className="mb-2 text-base font-semibold text-slate-900">How to read this</h3>
              <p>
                A sprayer would cover the detected weed areas plus a safety margin of{" "}
                <strong>{result.margin_px} pixels</strong>. Spraying the whole field would cover 100%,
                so the saving is the difference. This is an estimate of area, not measured chemical use.
              </p>
            </div>
          </section>
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto max-w-6xl px-4 py-6 text-center text-xs text-slate-400 sm:px-6">
          AgriSwarms · academic project · trained on sugar beet drone images
        </div>
      </footer>
    </div>
  );
}
