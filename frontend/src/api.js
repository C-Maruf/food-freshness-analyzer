// In production set VITE_API_URL to your backend, e.g. https://your-api.up.railway.app
// In dev it's empty, so requests go to /api and Vite proxies them to Flask.
const BASE = import.meta.env.VITE_API_URL ?? "";

export async function analyzeImage(file, signal) {
  const form = new FormData();
  form.append("image", file);
  const res = await fetch(`${BASE}/api/analyze`, { method: "POST", body: form, signal });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || `Server error (${res.status})`);
  return body;
}
