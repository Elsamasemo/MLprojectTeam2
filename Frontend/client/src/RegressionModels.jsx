import { useEffect, useState } from "react";
import { Play } from "lucide-react";

const API = "/api/regression";

//const MODELS = [
//  { key: "linear", label: "Linear Regression" },
//  { key: "nn", label: "Neural Network" },
//];
const LABELS = {
  linear_baseline: "Linear Regression - Baseline",
  linear_tuned: "Linear Regression - Tuned",
  nn_baseline: "Neural Network - Baseline",
  nn_tuned: "Neural Network - Tuned",
};
// Never ask the user for these (IDs, weights, leakage, target).
const HIDDEN = new Set([
  "RowID", "GroupID", "SampleWeight", "SampleWeights", "ADR",
  "ReservationStatus", "ReservationStatusDate",
]);

// Engineered features computed from other inputs.
const DERIVED = {
  TotalNights: (r) => (Number(r.StaysInWeekNights) || 0) + (Number(r.StaysInWeekendNights) || 0),
};

const fmt = (v) => (typeof v === "number" && !Number.isInteger(v) ? v.toFixed(4) : String(v ?? ""));

function Table({ rows, empty }) {
  if (!rows?.length) return <p className="field-note">{empty}</p>;
  const cols = Object.keys(rows[0]);
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c} style={{ textAlign: "left", padding: "6px 8px", borderBottom: "1px solid #ddd" }}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {cols.map((c) => (
                <td key={c} style={{ padding: "6px 8px", borderBottom: "1px solid #f0f0f0" }}>{fmt(r[c])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PredictForm({ model }) {
  const [schema, setSchema] = useState([]);
  const [row, setRow] = useState({});
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [info, setInfo] = useState(null);

  useEffect(() => {
    setResult(null);
    setError("");
    setSchema([]);
    setInfo(null);
    fetch(`${API}/info/${model}`).then((r) => (r.ok ? r.json() : null)).then(setInfo).catch(() => {});
    fetch(`${API}/schema/${model}`)
      .then(async (r) => {
        if (!r.ok) throw new Error((await r.json()).detail || "Model not available");
        return r.json();
      })
      .then((s) => {
        const visible = s.filter((f) => !HIDDEN.has(f.name));
        setSchema(visible);
        setRow(Object.fromEntries(visible.map((f) => [f.name, f.default ?? ""])));
      })
      .catch((e) => setError(e.message));
  }, [model]);

  const value = (f) => (f.name in DERIVED ? DERIVED[f.name](row) : row[f.name] ?? "");

  async function predict() {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const payload = {};
      for (const f of schema) {
        const v = value(f);
        payload[f.name] = f.options ? String(v) : v === "" ? null : Number(v);
      }
      const r = await fetch(`${API}/predict/${model}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Prediction failed");
      setResult(data.prediction);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      {info?.variant && (
        <p className="field-note">Trained on data variant: <b>{info.variant}</b> ({info.n_features} input columns)</p>
      )}
      {error && <p className="field-note" style={{ color: "#c0392b" }}>{error}</p>}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 10 }}>
        {schema.map((f) => (
          <label key={f.name} style={{ fontSize: 12 }}>
            {f.name}
            {f.options ? (
              <select className="select-control full-width" value={row[f.name] ?? ""}
                      onChange={(e) => setRow((r) => ({ ...r, [f.name]: e.target.value }))}>
                {f.options.map((o) => <option key={o} value={o}>{o}</option>)}
              </select>
            ) : (
              <input className="select-control full-width" type="number" step="any"
                     disabled={f.name in DERIVED} value={value(f)}
                     onChange={(e) => setRow((r) => ({ ...r, [f.name]: e.target.value }))} />
            )}
          </label>
        ))}
      </div>
      <button className="button button-primary full-width" style={{ marginTop: 12 }}
              onClick={predict} disabled={busy || !schema.length}>
        <Play size={16} /> {busy ? "Predicting…" : "Predict ADR"}
      </button>
      {result !== null && (
        <p style={{ fontSize: 20, marginTop: 12 }}>Predicted ADR: <b>{result.toFixed(2)}</b> per night</p>
      )}
    </>
  );
}

export default function RegressionModels({ selected = "" }) {
  const family = selected.split("_")[0]; // "linear" | "nn" | ""
  const [tables, setTables] = useState([]);

  useEffect(() => {
    setTables([]);
    if (!family) return;
    fetch(`${API}/tables/${family}`).then((r) => r.json()).then(setTables).catch(() => {});
  }, [family]);

  if (!selected) {
    return (
      <section className="panel" id="regression-results">
        <h3>Regression results and predictions</h3>
        <p className="field-note">Choose a model under "Model selection" above to see its results and predict ADR.</p>
      </section>
    );
  }

  return (
    <>
      <h2 id="regression-results" style={{ marginTop: 8 }}>{LABELS[selected]}</h2>
      {tables.length === 0 && (
        <section className="panel">
          <p className="field-note">No result tables yet for this model.</p>
        </section>
      )}
      {tables.map((t) => (
        <section className="panel" key={t.file}>
          <h3>{t.title}</h3>
          <p className="field-note">{t.file}</p>
          <Table rows={t.rows} empty="Empty table." />
        </section>
      ))}

      <section className="panel">
        <div className="panel-heading">
          <div>
            <h3>Predict ADR</h3>
            <p>Uses the saved {LABELS[selected]} pipeline. Nothing is retrained.</p>
          </div>
        </div>
        <PredictForm key={selected} model={selected} />
      </section>
    </>
  );
}