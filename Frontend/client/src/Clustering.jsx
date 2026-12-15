
import { useEffect, useState } from "react";
import {
  BrainCircuit,
  BarChart3,
  Network,
  Users,
  RefreshCw,
} from "lucide-react";

const API = "/api/clustering";

// Format column names for display.
const formatLabel = (key) =>
  String(key)
    .replaceAll("_", " ")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/\b\w/g, (c) => c.toUpperCase());

// Format values displayed in tables.
const formatValue = (value) => {
  if (value === null || value === undefined) return "—";

  if (typeof value === "number") {
    return Number.isInteger(value)
      ? value.toLocaleString()
      : value.toFixed(4);
  }

  return String(value);
};

// Reusable table component.
function DataTable({ rows, title }) {
  if (!Array.isArray(rows) || rows.length === 0) return null;

  const columns = [
    ...new Set(rows.flatMap((row) => Object.keys(row))),
  ];

  return (
    <section className="panel">
      <div className="panel-heading">
        <h3>{title}</h3>
        <span>{rows.length} records</span>
      </div>

      <div style={{ overflowX: "auto" }}>
        <table
          style={{
            width: "100%",
            borderCollapse: "collapse",
            fontSize: "0.88rem",
          }}
        >
          <thead>
            <tr>
              {columns.map((column) => (
                <th
                  key={column}
                  style={{
                    textAlign: "left",
                    padding: "12px",
                    borderBottom: "1px solid var(--border-color, #ddd)",
                    whiteSpace: "nowrap",
                  }}
                >
                  {formatLabel(column)}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {rows.map((row, index) => (
              <tr key={index}>
                {columns.map((column) => (
                  <td
                    key={column}
                    style={{
                      padding: "11px 12px",
                      borderBottom: "1px solid var(--border-color, #eee)",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {formatValue(row[column])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

// Reusable metric card.
function MetricCard({ icon: Icon, label, value, description }) {
  return (
    <div className="panel" style={{ minWidth: 0 }}>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 10,
        }}
      >
        <Icon size={20} />
        <span>{label}</span>
      </div>

      <h2 style={{ margin: "12px 0 4px" }}>{value}</h2>
      <small>{description}</small>
    </div>
  );
}

export default function Clustering() {
  const [summary, setSummary] = useState(null);
  const [profiles, setProfiles] = useState(null);
  const [selectedK, setSelectedK] = useState(6);

  const [loading, setLoading] = useState(true);
  const [profileLoading, setProfileLoading] = useState(false);
  const [error, setError] = useState("");

  // Load algorithm comparison and experiment results.
  useEffect(() => {
    let cancelled = false;

    async function loadSummary() {
      setLoading(true);
      setError("");

      try {
        const response = await fetch(`${API}/summary`);

        if (!response.ok) {
          throw new Error(
            `Could not load clustering summary (${response.status})`
          );
        }

        const data = await response.json();

        if (!cancelled) {
          setSummary(data);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err.message || "Failed to load clustering results.");
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    loadSummary();

    return () => {
      cancelled = true;
    };
  }, []);

  // Load cluster profiles whenever K changes.
  useEffect(() => {
    let cancelled = false;

    async function loadProfiles() {
      setProfileLoading(true);
      setProfiles(null);

      try {
        const response = await fetch(`${API}/profiles/${selectedK}`);

        if (!response.ok) {
          throw new Error(
            `Could not load K=${selectedK} profiles (${response.status})`
          );
        }

        const data = await response.json();

        if (!cancelled) {
          setProfiles(data);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err.message || "Failed to load cluster profiles.");
        }
      } finally {
        if (!cancelled) {
          setProfileLoading(false);
        }
      }
    }

    loadProfiles();

    return () => {
      cancelled = true;
    };
  }, [selectedK]);

  if (loading) {
    return (
      <div className="panel">
        Loading clustering results...
      </div>
    );
  }

  if (error && !summary) {
    return (
      <div className="panel">
        <h3>Unable to load Clustering</h3>
        <p>{error}</p>

        <button
          className="button button-primary"
          onClick={() => window.location.reload()}
        >
          <RefreshCw size={16} /> Retry
        </button>
      </div>
    );
  }

  // Extract all available comparison tables from the API response.
  const summarySections = Object.entries(summary || {}).filter(
    ([, value]) => Array.isArray(value) && value.length > 0
  );

  const clusterCount = profiles?.cluster_sizes?.length ?? "—";

  const totalBookings = (profiles?.cluster_sizes || []).reduce(
    (sum, cluster) =>
      sum + (Number(cluster.NumberOfRows) || 0),
    0
  );

  return (
    <div>
      {/* Page introduction */}
      <div className="regression-banner">
        <div className="regression-icon">
          <BrainCircuit size={28} />
        </div>

        <div>
          <h2>Clustering Analysis</h2>
          <p>
            Discover groups of similar hotel bookings using K-Means,
            Agglomerative Clustering, and DBSCAN.
          </p>
        </div>
      </div>

      {/* Overview metrics */}
      <div className="regression-grid">
        <MetricCard
          icon={Network}
          label="Algorithms"
          value="3"
          description="K-Means, Agglomerative, DBSCAN"
        />

        <MetricCard
          icon={Users}
          label="Selected K"
          value={selectedK}
          description="K-Means cluster profile"
        />

        <MetricCard
          icon={BarChart3}
          label="Clusters"
          value={clusterCount}
          description="In the selected K-Means profile"
        />

        <MetricCard
          icon={Users}
          label="Profiled Bookings"
          value={totalBookings.toLocaleString()}
          description="Sum of the displayed cluster sizes"
        />
      </div>

      {/* Cluster profiles */}
      <section className="panel">
        <div className="panel-heading">
          <h3>Cluster Profiles</h3>
          <span>Explore the characteristics of each group</span>
        </div>

        <div className="field-note">
          Select the number of clusters to inspect its booking profiles.
        </div>

        <select
          className="select-control"
          value={selectedK}
          onChange={(event) =>
            setSelectedK(Number(event.target.value))
          }
          style={{ maxWidth: 220, marginBottom: 18 }}
        >
          <option value={6}>K-Means — K = 6</option>
          <option value={7}>K-Means — K = 7</option>
        </select>

        {profileLoading ? (
          <p>Loading cluster profiles...</p>
        ) : profiles ? (
          <>
            <DataTable
              rows={profiles.cluster_sizes}
              title={`Cluster Sizes — K=${selectedK}`}
            />

            <DataTable
              rows={profiles.numerical_profiles}
              title="Numerical Feature Profiles"
            />

            <DataTable
              rows={profiles.categorical_profiles}
              title="Most Common Categorical Values"
            />
          </>
        ) : (
          <p>No profile data available.</p>
        )}
      </section>

      {/* Clustering visualizations */}
      <section className="panel">
        <div className="panel-heading">
          <h3>Clustering Visualizations</h3>
        </div>

        <div className="regression-grid">
          <div>
            <h4>PCA Cluster Visualization</h4>

            <p className="field-note">
              A two-dimensional PCA view of the clustering results.
            </p>

            <img
              src={`${API}/visualizations/clustering_pca.png`}
              alt="Clustering PCA visualization"
              style={{
                width: "100%",
                borderRadius: 10,
              }}
            />
          </div>

          <div>
            <h4>Hierarchical Clustering Dendrogram</h4>

            <p className="field-note">
              A tree representation of hierarchical cluster merging.
            </p>

            <img
              src={`${API}/visualizations/clustering_dendrogram.png`}
              alt="Agglomerative clustering dendrogram"
              style={{
                width: "100%",
                borderRadius: 10,
              }}
            />
          </div>
        </div>
      </section>

      {/* Algorithm and experiment comparisons */}
      <section>
        <div className="panel-heading">
          <h3>Algorithm and Experiment Comparisons</h3>
        </div>

        {summarySections.map(([key, rows]) => (
          <DataTable
            key={key}
            rows={rows}
            title={formatLabel(key)}
          />
        ))}
      </section>

      {/* API error message */}
      {error && (
        <div className="panel" style={{ marginTop: 16 }}>
          <p>{error}</p>
        </div>
      )}
    </div>
  );
}
