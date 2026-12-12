import { useEffect, useState } from "react";
import DatasetExplorer from "./DatasetExplorer";
import Classification from "./Classification";
import RegressionModels from "./RegressionModels";
import {
  Activity,
  BarChart3,
  Boxes,
  BrainCircuit,
  ChevronDown,
  Database,
  FileChartColumn,
  FlaskConical,
  LayoutDashboard,
  Menu,
  Play,
  RefreshCw,
  Settings2,
  Upload,
} from "lucide-react";

const API = "/api";

const navigation = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Dataset Explorer", icon: Database },
  { label: "Regression", icon: BarChart3 },
  { label: "Classification", icon: BrainCircuit },
  { label: "Clustering", icon: Boxes },
  { label: "Experiments", icon: FlaskConical },
  { label: "Predictions", icon: FileChartColumn },
];

async function getApi(path) {
  const response = await fetch(`${API}${path}`);

  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `Request failed (${response.status})`);
  }

  return response.json();
}

function pretty(value) {
  return JSON.stringify(value, null, 2);
}

function getList(data, key) {
  if (Array.isArray(data)) return data;
  if (Array.isArray(data?.[key])) return data[key];
  return [];
}

function getItemName(item) {
  if (typeof item === "string") return item;
  return item?.name || item?.id || "";
}

function StatCard({ label, value, note, icon: Icon }) {
  return (
    <article className="stat-card">
      <div className="stat-top">
        <span>{label}</span>

        <span className="stat-icon">
          <Icon size={18} />
        </span>
      </div>

      <strong>{value}</strong>
      <small>{note}</small>
    </article>
  );
}

function DataPanel({ title, data, emptyText }) {
  return (
    <section className="panel">
      <div className="panel-heading">
        <h3>{title}</h3>
      </div>

      {data == null ? (
        <div className="empty-state">{emptyText}</div>
      ) : (
        <pre className="json-view">{pretty(data)}</pre>
      )}
    </section>
  );
}

export default function App() {
  const [activePage, setActivePage] = useState("Overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [variants, setVariants] = useState(null);
  const [models, setModels] = useState(null);
  const [regModels, setRegModels] = useState([]);
  const [selectedRegModel, setSelectedRegModel] = useState("");
  const [dataset, setDataset] = useState(null);

  const [selectedVariant, setSelectedVariant] = useState("");
  const [loading, setLoading] = useState(true);
  const [datasetLoading, setDatasetLoading] = useState(false);
  const [error, setError] = useState("");

  const isConnected = health?.status === "ok";

  const backendStatus = loading
    ? "Checking…"
    : isConnected
      ? "Available"
      : "Not available";

  async function loadInitialData() {
    setLoading(true);
    setError("");

    try {
      const [healthData, variantData, modelData] = await Promise.all([
        getApi("/health"),
        getApi("/variants"),
        getApi("/models"),
      ]);

      setHealth(healthData);
      setVariants(variantData);
      setModels(modelData);

      const variantList = getList(variantData, "variants");

      if (variantList.length > 0) {
        const firstVariant = getItemName(variantList[0]);

        setSelectedVariant(
          (currentVariant) => currentVariant || firstVariant
        );
      }
    } catch (err) {
      setHealth(null);
      setError(
        "Could not connect to the backend. Make sure FastAPI is running, then refresh the data."
      );
      console.error("Could not load initial data:", err);
    } finally {
      setLoading(false);
    }
  }

  async function loadDataset(variant) {
    if (!variant) {
      setDataset(null);
      return;
    }

    setDatasetLoading(true);
    setError("");

    try {
      const data = await getApi(
        `/dataset?variant=${encodeURIComponent(variant)}&part=train`
      );

      setDataset(data);
    } catch (err) {
      setDataset({ error: err.message });
      console.error("Could not load dataset:", err);
    } finally {
      setDatasetLoading(false);
    }
  }

  useEffect(() => {
    loadInitialData();
  }, []);

  useEffect(() => {
    if (selectedVariant) {
      loadDataset(selectedVariant);
    }
  }, [selectedVariant]);

  useEffect(() => {
    fetch("/api/regression/models").then((r) => r.json()).then(setRegModels).catch(() => {});
  }, []);
  const variantList = getList(variants, "variants");
  const modelList = getList(models, "models");

  const variantOptions = variantList.map(getItemName).filter(Boolean);
  const modelOptions = modelList.map(getItemName).filter(Boolean);

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark">
            <BrainCircuit size={22} />
          </div>

          <div>
            <strong>InnSight</strong>
            <span>Hotel Analytics</span>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav className="nav-list">
          {navigation.map(({ label, icon: Icon }) => (
            <button
              key={label}
              className={`nav-item ${
                activePage === label ? "active" : ""
              }`}
              onClick={() => {
                setActivePage(label);
                setSidebarOpen(false);
              }}
            >
              <Icon size={18} />
              <span>{label}</span>

              {label === "Regression" && <span className="nav-dot" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="backend-status">
            <span
              className={`status-dot ${isConnected ? "online" : ""}`}
            />

            <div>
              <strong>Backend status</strong>
              <small>{backendStatus}</small>
            </div>
          </div>

          <button className="nav-item" onClick={loadInitialData}>
            <Settings2 size={18} />
            <span>Refresh connection</span>
          </button>
        </div>
      </aside>

      {sidebarOpen && (
        <button
          className="mobile-scrim"
          aria-label="Close navigation"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <main className="main-area">
        <header className="topbar">
          <button
            className="icon-button mobile-menu"
            aria-label="Open navigation"
            onClick={() => setSidebarOpen(true)}
          >
            <Menu size={20} />
          </button>

          <div className="breadcrumbs">
            <span>Workspace</span>
            <span className="crumb-divider">/</span>
            <strong>{activePage}</strong>
          </div>

          <div className="topbar-right">
            <span className="project-badge">
              <Activity size={15} />
              Hotel Analytics
            </span>

            <div className="avatar">ML</div>
          </div>
        </header>

        <div className="page-content">
          <div className="page-heading">
            <div>
              <div className="eyebrow">HOTEL DATA INSIGHTS</div>

              <h1>
                {activePage === "Overview"
                  ? "Welcome to InnSight"
                  : activePage}
              </h1>

              <p>
                Understand booking patterns, explore hotel data, and make
                smarter predictions.
              </p>
            </div>

            <button
              className="button button-secondary"
              onClick={loadInitialData}
              disabled={loading}
            >
              <RefreshCw size={16} />
              {loading ? "Refreshing…" : "Refresh data"}
            </button>
          </div>

          {error && (
            <div className="alert alert-error">
              <strong>Unable to load data</strong>
              <span>{error}</span>
            </div>
          )}

          {activePage === "Overview" && (
            <div className="overview-page">
              <div
                className="overview-brain-background"
                aria-hidden="true"
              >
                <BrainCircuit />
              </div>

              <div className="stats-grid">
                <StatCard
                  label="Dataset"
                  value="City Hotel"
                  note="Hotel reservation data"
                  icon={Database}
                />

                <StatCard
                  label="Prediction target"
                  value="ADR"
                  note="Estimate reservation prices"
                  icon={BarChart3}
                />

                <StatCard
                  label="Backend"
                  value={backendStatus}
                  note="Connection to the prediction service"
                  icon={Activity}
                />
              </div>

              <div className="section-title">
                <div>
                  <h2>Explore the system</h2>
                  <p>
                    Choose an analysis task to explore hotel reservation data.
                  </p>
                </div>
              </div>

              <div className="task-grid">
                {[
                  {
                    title: "Regression",
                    text: "Predict the average daily rate (ADR) of a hotel reservation.",
                    icon: BarChart3,
                  },
                  {
                    title: "Classification",
                    text: "Predict whether a hotel reservation will be cancelled.",
                    icon: BrainCircuit,
                  },
                  {
                    title: "Clustering",
                    text: "Group similar reservations to discover booking patterns.",
                    icon: Boxes,
                  },
                ].map(({ title, text, icon: Icon }) => (
                  <button
                    className="task-card"
                    key={title}
                    onClick={() => setActivePage(title)}
                  >
                    <div className="task-icon">
                      <Icon size={21} />
                    </div>

                    <h3>{title}</h3>
                    <p>{text}</p>

                    <span className="task-link">
                      Explore <span>→</span>
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {activePage === "Dataset Explorer" && (
              <DatasetExplorer variants={variants} />
          )}

          {activePage === "Regression" && (
            <>
              <div className="regression-banner">
                <div className="regression-icon">
                  <BarChart3 size={23} />
                </div>

                <div>
                  <h2>ADR regression</h2>
                  <p>
                    Configure a model, train or load an experiment, and
                    evaluate predictions.
                  </p>
                </div>

                <span className="coming-badge">Workspace setup</span>
              </div>

              <div className="regression-grid">
                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Dataset configuration</h3>
                      <p>Choose the data variant used for the workflow.</p>
                    </div>
                  </div>

                  <label className="field-label">Dataset variant</label>

                  <select
                    className="select-control full-width"
                    value={selectedVariant}
                    onChange={(event) =>
                      setSelectedVariant(event.target.value)
                    }
                  >
                    <option value="">Select variant</option>

                    {variantOptions.map((variant) => (
                      <option key={variant} value={variant}>
                        {variant}
                      </option>
                    ))}
                  </select>

                  <div className="field-note">
                    The selected variant is loaded from the backend.
                  </div>

                  <button
                    className="button button-primary full-width"
                    onClick={() => loadDataset(selectedVariant)}
                    disabled={!selectedVariant || datasetLoading}
                  >
                    <RefreshCw size={16} />
                    {datasetLoading
                      ? "Loading dataset…"
                      : "Load dataset summary"}
                  </button>
                </section>

                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Model selection</h3>
                      <p>
                        Available regression models returned by the backend.
                      </p>
                    </div>
                  </div>

                  <label className="field-label">Model</label>

                                    <select
                    className="select-control full-width"
                    value={selectedRegModel}
                    onChange={(e) => setSelectedRegModel(e.target.value)}
                  >
                    <option value="">Select a model</option>

                    {regModels.map((m) => (
                      <option key={m.id} value={m.id} disabled={!m.available}>
                        {m.name}{m.available ? "" : " (not saved yet)"}
                      </option>
                    ))}
                  </select>

                  <div className="field-note">
                    Training controls and hyperparameter configuration are the
                    next implementation step.
                  </div>

                  <button
                    className="button button-primary full-width"
                    disabled={!selectedRegModel}
                    onClick={() =>
                      document
                        .getElementById("regression-results")
                        ?.scrollIntoView({ behavior: "smooth" })
                    }
                  >
                    <Play size={16} />
                    Open model and predict
                  </button>
                </section>
              </div>

              <DataPanel
                title="Dataset summary"
                data={dataset}
                emptyText="Select a dataset variant to inspect its summary."
              />

              <DataPanel
                title="Available models and default parameters"
                data={models}
                emptyText="Loading model information…"
              />

              <RegressionModels selected={selectedRegModel} />
            </>
          )}
          {activePage === "Classification" && <Classification />}
          {![
            "Overview",
            "Dataset Explorer",
            "Regression",
            "Classification",
          ].includes(activePage) && (
            <section className="empty-workspace">
              <div className="empty-workspace-icon">
                <FlaskConical size={28} />
              </div>

              <h2>{activePage} workspace</h2>

              <p>
                This section is part of the app navigation. We’ll connect its
                workflow after the regression milestone.
              </p>

              <button
                className="button button-primary"
                onClick={() => setActivePage("Regression")}
              >
                Open regression <ChevronDown size={16} />
              </button>
            </section>
          )}

          <footer className="page-footer">
            <span>
              InnSight <span className="footer-dot">·</span> Hotel Insights
            </span>
            <span>Hotel booking demand · ADR prediction</span>
          </footer>
        </div>
      </main>
    </div>
  );
}