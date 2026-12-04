import { useEffect, useState } from "react";
import { BrainCircuit, Play } from "lucide-react";

const API = "/api/classification";
const num = (v) => (v === undefined || v === null ? "–" : Number(v).toFixed(4));

function Table({ rows, columns }) {
  if (!rows?.length) return <p className="field-note">No results yet – run the CLI first.</p>;
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
        <thead>
          <tr>
            {columns.map(([key, label]) => (
              <th key={key} style={{ textAlign: "left", padding: "6px 8px", borderBottom: "1px solid #ddd" }}>
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} style={{ background: r.selected || r.rank === 1 ? "#eef3ff" : undefined }}>
              {columns.map(([key]) => (
                <td key={key} style={{ padding: "6px 8px", borderBottom: "1px solid #f0f0f0" }}>
                  {typeof r[key] === "number" && !Number.isInteger(r[key]) ? num(r[key]) : String(r[key] ?? "")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Figures({ names }) {
  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(360px, 1fr))", gap: 12 }}>
      {names.map((f) => (
        <img key={f} src={`${API}/figure/${f}`} alt={f} style={{ width: "100%" }}
             onError={(e) => { e.currentTarget.style.display = "none"; }} />
      ))}
    </div>
  );
}

export default function Classification() {
  const [summary, setSummary] = useState(null);
  const [fields, setFields] = useState([]);
  const [booking, setBooking] = useState({});
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [models, setModels] = useState([]);
  const [trialModel, setTrialModel] = useState("xgboost");
  const [trials, setTrials] = useState(null);
  const [eda, setEda] = useState(null);

  useEffect(() => {
    fetch(`${API}/summary`).then((r) => r.json()).then(setSummary).catch((e) => setError(String(e)));
    fetch(`${API}/models`).then((r) => r.json()).then(setModels).catch((e) => setError(String(e)));
    fetch(`${API}/eda`).then((r) => r.json()).then(setEda).catch((e) => setError(String(e)));
    fetch(`${API}/fields`)
      .then((r) => r.json())
      .then((f) => {
        setFields(f);
        setBooking(Object.fromEntries(f.map((x) => [x.name, x.default])));
      })
      .catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    fetch(`${API}/trials/${trialModel}`).then((r) => r.json()).then(setTrials).catch((e) => setError(String(e)));
  }, [trialModel]);

  const update = (field, value) =>
    setBooking((b) => ({ ...b, [field.name]: field.type === "int" ? Number(value) : value }));

  async function predict() {
    setError("");
    setResult(null);
    const r = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(booking),
    });
    const data = await r.json();
    if (!r.ok) setError(data.detail || "Prediction failed");
    else setResult(data);
  }

  const sel = summary?.selected;
  const trialRows = (trials?.trials || []).map((t) => ({
    rank: t.rank,
    cv_f1: t.cv_f1,
    std: t.std,
    params: Object.entries(t.params).map(([k, v]) => `${k}=${v}`).join(", "),
  }));

  return (
    <>
      <div className="regression-banner">
        <div className="regression-icon">
          <BrainCircuit size={23} />
        </div>
        <div>
          <h2>Cancellation classification</h2>
          <p>Predict whether a booking will be cancelled, using information known at booking time.</p>
        </div>
        <span className="coming-badge">{sel ? `${sel.model_name} · ${sel.config}` : "No model saved"}</span>
      </div>

      {error && <p className="field-note" style={{ color: "#c0392b" }}>{error}</p>}

      <div className="regression-grid">
        <section className="panel">
          <div className="panel-heading">
            <div>
              <h3>Selected model</h3>
              <p>Chosen by highest 5-fold CV F1 on the training set.</p>
            </div>
          </div>
          {sel ? (
            <>
              <p><b>{sel.model_name}</b> ({sel.config}) · CV F1 {num(sel.cv_f1)}</p>
              <p className="field-note" style={{ wordBreak: "break-all" }}>Params: {JSON.stringify(sel.params)}</p>
              <Table
                rows={[sel.test]}
                columns={[["test_accuracy", "Acc"], ["test_precision", "Prec"], ["test_recall", "Rec"],
                          ["test_f1", "F1"], ["test_roc_auc", "ROC-AUC"], ["test_pr_auc", "PR-AUC"]]}
              />
            </>
          ) : (
            <p className="field-note">Run <code>python -m src.classification final</code>.</p>
          )}
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <h3>Predict a booking</h3>
              <p>Uses the saved pipeline – nothing is retrained.</p>
            </div>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, maxHeight: 360, overflowY: "auto" }}>
            {fields.map((f) => (
              <label key={f.name} style={{ fontSize: 12 }}>
                {f.name}
                {f.choices ? (
                  <select className="select-control full-width" value={booking[f.name] ?? ""}
                          onChange={(e) => update(f, e.target.value)}>
                    {f.choices.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                ) : (
                  <input className="select-control full-width" type={f.type === "int" ? "number" : "text"}
                         value={booking[f.name] ?? ""} onChange={(e) => update(f, e.target.value)} />
                )}
              </label>
            ))}
          </div>
          <button className="button button-primary full-width" onClick={predict} disabled={!sel}>
            <Play size={16} /> Predict cancellation
          </button>
          {result && (
            <p style={{ fontSize: 18, marginTop: 12 }}>
              <b>{result.label}</b> – probability of cancellation {(result.cancel_probability * 100).toFixed(1)}%
            </p>
          )}
        </section>
      </div>

      <section className="panel">
        <h3>Baseline vs tuned (5-fold CV, training set)</h3>
        <Table
          rows={summary?.comparison}
          columns={[["model", "Model"], ["config", "Config"], ["cv_accuracy", "Acc"], ["cv_precision", "Prec"],
                    ["cv_recall", "Rec"], ["cv_f1", "F1"], ["cv_roc_auc", "ROC-AUC"], ["cv_pr_auc", "PR-AUC"],
                    ["fit_time_s", "Fit s"], ["params", "Hyperparameters"]]}
        />
      </section>

      <section className="panel">
        <div className="panel-heading">
          <div>
            <h3>Hyperparameter search (tuned_3)</h3>
            <p>
              RandomizedSearchCV trials ranked by mean 5-fold CV F1
              {trials ? ` – showing top ${trialRows.length} of ${trials.n_trials} trials` : ""}.
            </p>
          </div>
          <select className="select-control" value={trialModel} onChange={(e) => setTrialModel(e.target.value)}>
            {models.map((m) => <option key={m.key} value={m.key}>{m.name}</option>)}
          </select>
        </div>
        <Table rows={trialRows} columns={[["rank", "Rank"], ["cv_f1", "CV F1"], ["std", "Std"], ["params", "Hyperparameters"]]} />
      </section>

      <section className="panel">
        <h3>Final test set (each model's best config)</h3>
        <Table
          rows={summary?.test}
          columns={[["model", "Model"], ["config", "Config"], ["test_accuracy", "Acc"], ["test_precision", "Prec"],
                    ["test_recall", "Rec"], ["test_f1", "F1"], ["test_roc_auc", "ROC-AUC"], ["test_pr_auc", "PR-AUC"]]}
        />
      </section>

      <section className="panel">
        <h3>Original vs PCA vs LDA</h3>
        <Table
          rows={summary?.pca_lda}
          columns={[["model", "Model"], ["representation", "Features"], ["cv_f1", "F1"], ["cv_roc_auc", "ROC-AUC"],
                    ["fit_time_s", "Fit s"]]}
        />
      </section>

      <section className="panel">
        <h3>Model figures</h3>
        <Figures names={["model_comparison_f1.png", "test_confusion_matrix.png", "test_roc_pr_curves.png",
                         "pca_explained_variance.png", "pca_lda_comparison.png"]} />
      </section>

      <section className="panel">
        <h3>Exploratory analysis (training set only)</h3>
        <Table
          rows={eda?.skew_outliers}
          columns={[["feature", "Feature"], ["mean", "Mean"], ["median", "Median"], ["max", "Max"],
                    ["skewness", "Skewness"], ["outliers_iqr", "Outliers (IQR)"], ["outliers_pct", "Outliers %"]]}
        />
        <p className="field-note" style={{ marginTop: 8 }}>Logistic Regression with vs without log1p on skewed features:</p>
        <Table rows={eda?.log_check} columns={[["features", "Features"], ["cv_f1", "CV F1"], ["cv_roc_auc", "ROC-AUC"]]} />
        <div style={{ marginTop: 12 }}>
          <Figures names={["eda_class_balance.png", "eda_cancel_rate_by_category.png", "eda_cancel_rate_by_number.png",
                           "eda_numeric_distributions.png", "eda_boxplots.png"]} />
        </div>
      </section>
    </>
  );
}
