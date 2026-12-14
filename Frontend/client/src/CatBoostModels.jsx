import { useEffect, useState } from "react";
import { Play } from "lucide-react";
import { Table } from "./XGBoostModels";

const API = "/api/cat";
const STAGE_LABEL = {baseline: "Baseline",tuned: "Tuned",symmetrictree: "SymmetricTree",depthwise: "Depthwise",lossguide: "Lossguide",};
const num = (v, d = 2) => (typeof v === "number" ? v.toFixed(d) : "–");

async function getJson(url, options) {
  const r = await fetch(url, options);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `Request failed (${r.status})`);
  return data;
}

function useApi(url) {
  const [state, setState] = useState({ url: "", data: null, error: "" });
  useEffect(() => {
    let active = true;
    getJson(url)
      .then((data) => active && setState({ url, data, error: "" }))
      .catch((e) => active && setState({ url, data: null, error: e.message }));
    return () => { active = false; };
  }, [url]);
  return state.url === url ? state : { data: null, error: "" };
}

function ModelSummary({ stage, variant }) {
  const { data, error } = useApi(`${API}/model/${stage}/${variant}`);
  if (error) return <section className="panel"><p className="field-note">{error}</p></section>;
  if (!data) return <section className="panel"><p className="field-note">Loading model…</p></section>;

  const m = data.metrics;
  const base = data.base_metrics;
  const isBase = stage === "baseline" && variant === "base";
  const diff = m && base ? m.MAE - base.MAE : null;

  return (
    <section className="panel">
      <h3>Model performance on unseen test data</h3>
      {m ? (
        <>
          <div className="stats-grid">
            {[["MAE", num(m.MAE)], ["RMSE", num(m.RMSE)], ["R²", num(m.R2, 3)]].map(([label, value]) => (
              <article className="stat-card" key={label}>
                <div className="stat-top"><span>{label}</span></div>
                <strong>{value}</strong>
              </article>
            ))}
          </div>
          <p className="field-note">
            On average a prediction is off by {num(m.MAE)} ADR.
            {!isBase && diff !== null &&
              ` That is ${num(Math.abs(diff))} ${diff < 0 ? "better" : "worse"} than the baseline on the base data.`}
          </p>
        </>
      ) : (
        <p className="field-note">
          Not evaluated yet. Run: python evaluate_models.py catboost_{stage}
        </p>
      )}
    </section>
  );
}

function Results({ stage, variant }) {
  const { data, error } = useApi(`${API}/results/${stage}`);
  return (
    <>
      <section className="panel">
        <h3>{STAGE_LABEL[stage] || stage} variants: test results</h3>
        {error && <p className="field-note">{error}</p>}
        {data && <Table rows={data.rows} highlight={variant} />}
      </section>
      {data?.tables.map((t) => (
        <section className="panel" key={t.file}>
          <h3>{t.file}</h3>
          <Table rows={t.rows} highlight={variant} />
        </section>
      ))}
    </>
  );
}

function PredictForm({ stage, variant }) {
  const { data: schema, error: schemaError } = useApi(`${API}/schema/${variant}`);
  const [edits, setEdits] = useState({});
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [derived, setDerived] = useState([]);

  const value = (f) => edits[f.name] ?? f.default;
  const body = schema ? JSON.stringify(Object.fromEntries(schema.map((f) => [f.name, value(f)]))) : "";

  // Recalculate the locked fields shortly after any input changes.
  useEffect(() => {
    if (!body) return;
    let active = true;
    const timer = setTimeout(() => {
      getJson(`${API}/derived/${variant}`, { method: "POST", headers: { "Content-Type": "application/json" }, body })
        .then((d) => active && setDerived(d))
        .catch(() => active && setDerived([]));
    }, 400);
    return () => { active = false; clearTimeout(timer); };
  }, [body, variant]);

  async function predict() {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const data = await getJson(`${API}/predict/${stage}/${variant}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
      });
      setResult(data.prediction);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  function change(name, v) {
    setEdits((e) => ({ ...e, [name]: v }));
    setResult(null);
  }

  return (
    <section className="panel">
      <h3>Predict ADR</h3>
      <p className="field-note">Uses the saved model. Nothing is retrained.</p>
      {!schema && !schemaError && <p className="field-note">Preparing the form (slow the first time)…</p>}
      {(schemaError || error) && <p className="field-note" style={{ color: "#c0392b" }}>{schemaError || error}</p>}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 10 }}>
        {schema?.map((f) => (
          <label key={f.name} style={{ fontSize: 12 }}>
            {f.name}{!f.used && <span style={{ color: "#99a" }}> (not used by this model)</span>}
            {f.options ? (
              <select className="select-control full-width" value={value(f)} onChange={(e) => change(f.name, e.target.value)}>
                {f.options.map((o) => <option key={o} value={o}>{o}</option>)}
              </select>
            ) : (
              <input className="select-control full-width" type="number" min="0" value={value(f)}
                     onChange={(e) => change(f.name, e.target.value)} />
            )}
          </label>
        ))}
      </div>
      {derived.length > 0 && (
        <>
          <h4 style={{ marginBottom: 4 }}>Calculated automatically</h4>
          <p className="field-note">These come from your inputs through feature engineering, so they cannot be edited.</p>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 10 }}>
            {derived.map((d) => (
              <label key={d.name} style={{ fontSize: 12 }}>
                {d.name}{d.changed && " (as the model sees it)"}
                <input className="select-control full-width" value={d.value} disabled readOnly />
              </label>
            ))}
          </div>
        </>
      )}
      <button className="button button-primary full-width" style={{ marginTop: 12 }} onClick={predict} disabled={busy || !schema}>
        <Play size={16} /> {busy ? "Predicting…" : "Predict ADR"}
      </button>
      {result !== null && <p style={{ fontSize: 20, marginTop: 12 }}>Predicted ADR: <b>{result.toFixed(2)}</b> per night</p>}
    </section>
  );
}

export default function CatBoostModels({ stage, variant }) {
  if (!variant) return null;
  return (
    <>
      <h2 id="regression-results" style={{ marginTop: 8 }}>
        CatBoost - {STAGE_LABEL[stage] || stage} ({variant})
      </h2>
      <ModelSummary stage={stage} variant={variant} />
      <Results stage={stage} variant={variant} />
      <PredictForm key={`${stage}/${variant}`} stage={stage} variant={variant} />
    </>
  );
}