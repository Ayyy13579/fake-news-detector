import { useState, useEffect } from "react";
import "./App.css";

const EXAMPLES = [
  "Federal Reserve raises interest rates by quarter point amid inflation concerns",
  "SHOCKING: Government secretly puts mind-control chemicals in tap water, doctors silenced!",
  "Scientists discover new species of deep-sea fish near Pacific trench",
];
const pct = (x) => `${(x * 100).toFixed(1)}%`;
const load = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } };

function Words({ title, items, cls }) {
  if (!items.length) return null;
  return (
    <div>
      <h4>{title}</h4>
      <div className="chips">{items.map((w) => <span key={w.word} className={`chip ${cls}`}>{w.word}</span>)}</div>
    </div>
  );
}

function Result({ r }) {
  const cls = r.verdict.toLowerCase();
  const icon = { fake: "🛑", real: "✅", uncertain: "❓" }[cls];
  return (
    <section className="card">
      <div className={`verdict ${cls}`}>{icon} {r.verdict === "Uncertain" ? "Not sure" : `${r.verdict.toUpperCase()} NEWS`}</div>
      <p className="muted">{r.model} · confidence {pct(r.confidence)}</p>
      <div className="bar" aria-label="Fake vs real probability">
        <div className="seg fake" style={{ width: pct(r.fake) }}>{r.fake > 0.12 && pct(r.fake)}</div>
        <div className="seg real" style={{ width: pct(r.real) }}>{r.real > 0.12 && pct(r.real)}</div>
      </div>
      {r.verdict === "Uncertain" && <p className="note">The model isn't confident. Treat this result with caution.</p>}
      {r.words < 5 && <p className="note">Very short input. Longer text gives more reliable results.</p>}

      <h4>Model comparison</h4>
      <table>
        <thead><tr><th>Model</th><th>Verdict</th><th>Fake</th><th>Real</th></tr></thead>
        <tbody>
          {r.comparison.map((m) => (
            <tr key={m.model}><td>{m.model}</td><td className={m.label.toLowerCase()}>{m.label}</td><td>{pct(m.fake)}</td><td>{pct(m.real)}</td></tr>
          ))}
        </tbody>
      </table>

      <div className="grid2">
        <Words title="Words pushing toward Fake" items={r.fake_words} cls="fake" />
        <Words title="Words pushing toward Real" items={r.real_words} cls="real" />
      </div>
    </section>
  );
}

export default function App() {
  const [text, setText] = useState("");
  const [model, setModel] = useState("");
  const [meta, setMeta] = useState(null);
  const [res, setRes] = useState(null);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [history, setHistory] = useState(() => load("fnd-history", []));
  const [dark, setDark] = useState(() => load("fnd-dark", window.matchMedia("(prefers-color-scheme: dark)").matches));

  useEffect(() => { document.documentElement.dataset.theme = dark ? "dark" : "light"; localStorage.setItem("fnd-dark", dark); }, [dark]);
  useEffect(() => { fetch("/api/models").then((r) => r.json()).then(setMeta).catch(() => setErr("Cannot reach the API. Is the backend running?")); }, []);

  async function analyze(t = text) {
    if (!t.trim()) return;
    setBusy(true); setErr("");
    try {
      const r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: t, model: model || null }) });
      const d = await r.json();
      if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : "Please enter some text (max 20,000 characters).");
      setRes(d);
      const h = [{ text: t.slice(0, 110), verdict: d.verdict, full: t }, ...history].slice(0, 6);
      setHistory(h); localStorage.setItem("fnd-history", JSON.stringify(h));
    } catch (e) { setErr(e.message || "Request failed"); }
    setBusy(false);
  }

  return (
    <main>
      <header>
        <h1>🕵️ Fake News Detector</h1>
        <button className="ghost" onClick={() => setDark(!dark)} aria-label="Toggle theme">{dark ? "☀️" : "🌙"}</button>
      </header>
      <p className="muted">Paste any headline or article and the model will classify it as real or fake.</p>

      <section className="card">
        <textarea rows={6} maxLength={20000} value={text} placeholder="Paste a news headline or article here…"
          onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.ctrlKey && e.key === "Enter" && analyze()} />
        <div className="row">
          <span className="muted">{text.length.toLocaleString()} / 20,000</span>
          <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="Model">
            <option value="">Best model{meta ? ` (${meta.best})` : ""}</option>
            {meta && Object.keys(meta.models).map((m) => <option key={m}>{m}</option>)}
          </select>
          <button className="ghost" onClick={() => { setText(""); setRes(null); setErr(""); }}>Clear</button>
          <button onClick={() => analyze()} disabled={busy || !text.trim()}>{busy ? "Analyzing…" : "Analyze"}</button>
        </div>
        <div className="chips">
          {EXAMPLES.map((ex) => <button key={ex} className="chip ghost" onClick={() => { setText(ex); analyze(ex); }}>{ex.slice(0, 42)}…</button>)}
        </div>
      </section>

      {err && <p className="error" role="alert">{err}</p>}
      {res && <Result r={res} />}

      {history.length > 0 && (
        <section className="card">
          <h4>Recent checks</h4>
          {history.map((h, i) => (
            <button key={i} className="hist" onClick={() => { setText(h.full); analyze(h.full); }}>
              <span className={h.verdict.toLowerCase()}>{h.verdict}</span> {h.text}
            </button>
          ))}
        </section>
      )}

      <footer className="muted">
        This model judges <b>vocabulary and writing style</b>, not factual accuracy
        {meta && <> (trained on {meta.samples} samples)</>}. It can be wrong. Always verify with trusted sources.
      </footer>
    </main>
  );
}
