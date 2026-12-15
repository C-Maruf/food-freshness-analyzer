import { useEffect, useRef, useState } from "react";
import { analyzeImage } from "./api.js";
import ResultCard from "./ResultCard.jsx";

const ACCEPT = ["image/jpeg", "image/png", "image/webp"];

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);
  const abortRef = useRef(null);

  // Free the object URL when the preview changes, or the browser leaks memory.
  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);

  async function pick(f) {
    if (!f) return;
    if (!ACCEPT.includes(f.type)) {
      setError("Please choose a JPEG, PNG or WebP image.");
      return;
    }
    abortRef.current?.abort(); // cancel an older request if the user picks again
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setError("");
    setLoading(true);
    try {
      setResult(await analyzeImage(f, ctrl.signal));
    } catch (e) {
      if (e.name !== "AbortError") setError(e.message);
    } finally {
      if (abortRef.current === ctrl) setLoading(false);
    }
  }

  const shown = result?.overlay && showOverlay ? result.overlay : preview;

  return (
    <main className="page">
      <header>
        <h1>Food Freshness Analyzer</h1>
        <p className="sub">Upload a photo of an apple, banana or orange to check if it's fresh, aging or spoiled.</p>
      </header>

      <div
        className={`drop ${dragging ? "drag" : ""}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); pick(e.dataTransfer.files[0]); }}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
      >
        {shown ? (
          <img src={shown} alt={file?.name ?? "uploaded fruit"} />
        ) : (
          <div className="hint">
            <strong>Drop a photo here</strong>
            <span>or click to choose one</span>
          </div>
        )}
        {loading && <div className="spinner" aria-label="Analyzing" />}
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT.join(",")}
          capture="environment"
          hidden
          onChange={(e) => pick(e.target.files[0])}
        />
      </div>

      {result?.overlay && (
        <label className="toggle">
          <input type="checkbox" checked={showOverlay} onChange={(e) => setShowOverlay(e.target.checked)} />
          Highlight dark spots
        </label>
      )}

      {error && <p className="error">{error}</p>}
      {result && <ResultCard result={result} />}
    </main>
  );
}
