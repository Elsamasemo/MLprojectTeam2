import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Database,
  ChevronLeft,
  ChevronRight,
  Download,
  FileSpreadsheet,
  Filter,
  Layers3,
  RefreshCw,
  Search,
  Sparkles,
  Table2,
  X,
} from "lucide-react";

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  LineChart,
  Line,
  ScatterChart,
  Scatter,
  ReferenceLine,
} from "recharts";

const API = "/api";

async function request(path) {
  const response = await fetch(`${API}${path}`);

  if (!response.ok) {
    const text = await response.text();
    let message = text;
    try {
      message = JSON.parse(text).detail || text;
    } catch {
      /* plain text error */
    }
    throw new Error(message || `Request failed (${response.status})`);
  }

  return response.json();
}

function formatNumber(value) {
  if (value === null || value === undefined || value === "") return "—";

  const number = Number(value);

  if (!Number.isFinite(number)) return String(value);

  return number.toLocaleString(undefined, {
    maximumFractionDigits: 3,
  });
}

function titleCase(value) {
  return String(value)
    .replaceAll("_", " ")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function extractList(data, key) {
  if (Array.isArray(data)) return data;
  if (Array.isArray(data?.[key])) return data[key];
  return [];
}

function MetricCard({ label, value, icon: Icon, description }) {
  return (
    <article className="explorer-metric">
      <div className="explorer-metric-top">
        <span>{label}</span>
        <Icon size={18} />
      </div>

      <strong>{formatNumber(value)}</strong>

      {description && <small>{description}</small>}
    </article>
  );
}

function LoadingState({ text = "Loading data..." }) {
  return (
    <div className="explorer-state">
      <RefreshCw className="spin-icon" size={21} />
      <span>{text}</span>
    </div>
  );
}

function ErrorState({ message, retry }) {
  return (
    <div className="explorer-error">
      <AlertTriangle size={20} />

      <div>
        <strong>Unable to load this information</strong>
        <p>{message}</p>

        {retry && (
          <button className="button button-secondary" onClick={retry}>
            <RefreshCw size={15} />
            Retry
          </button>
        )}
      </div>
    </div>
  );
}

function EmptyState({ text }) {
  return <div className="explorer-empty">{text}</div>;
}

/* =========================================================
   CHART RENDERER
========================================================= */

function Insights({ items }) {
  if (!items?.length) return null;

  return (
    <ul className="chart-insights">
      {items.map((text, index) => (
        <li key={index}>{text}</li>
      ))}
    </ul>
  );
}

function Heatmap({ labels = [], matrix = [] }) {
  const color = (value) =>
    value >= 0
      ? `rgba(73, 103, 232, ${Math.min(1, Math.abs(value))})`
      : `rgba(226, 85, 85, ${Math.min(1, Math.abs(value))})`;

  return (
    <div className="heatmap-wrap">
      <table className="heatmap">
        <thead>
          <tr>
            <th />
            {labels.map((label) => (
              <th key={label}>
                <span>{titleCase(label)}</span>
              </th>
            ))}
          </tr>
        </thead>

        <tbody>
          {labels.map((row, i) => (
            <tr key={row}>
              <th>{titleCase(row)}</th>

              {(matrix[i] || []).map((value, j) => (
                <td
                  key={j}
                  title={`${titleCase(row)} vs ${titleCase(labels[j])}: ${value}`}
                  style={{
                    background: color(value),
                    color: Math.abs(value) > 0.55 ? "#fff" : "#172033",
                  }}
                >
                  {Number(value).toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function BoxPlot({ groups = [] }) {
  const W = 640;
  const H = 300;
  const m = { top: 12, right: 12, bottom: 80, left: 54 };

  const lo = Math.min(...groups.map((g) => g.lo));
  const hi = Math.max(...groups.map((g) => g.hi));
  const pad = (hi - lo) * 0.06 || 1;
  const min = lo - pad;
  const max = hi + pad;

  const y = (v) =>
    m.top + (H - m.top - m.bottom) * (1 - (v - min) / (max - min));

  const step = (W - m.left - m.right) / groups.length;
  const boxW = Math.min(38, step * 0.6);
  const ticks = Array.from({ length: 5 }, (_, i) => min + ((max - min) * i) / 4);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="boxplot-svg">
      {ticks.map((tick) => (
        <g key={tick}>
          <line
            x1={m.left}
            x2={W - m.right}
            y1={y(tick)}
            y2={y(tick)}
            stroke="#e8edf4"
          />
          <text x={m.left - 6} y={y(tick) + 3} fontSize="10" textAnchor="end" fill="#778198">
            {formatNumber(tick)}
          </text>
        </g>
      ))}

      {groups.map((g, i) => {
        const cx = m.left + step * i + step / 2;
        const label = String(g.label).length > 14 ? `${String(g.label).slice(0, 13)}…` : g.label;

        return (
          <g key={g.label}>
            <title>
              {`${g.label} (n=${g.n}) median ${formatNumber(g.med)}, Q1 ${formatNumber(g.q1)}, Q3 ${formatNumber(g.q3)}`}
            </title>
            <line x1={cx} x2={cx} y1={y(g.hi)} y2={y(g.lo)} stroke="#596fe4" />
            <rect
              x={cx - boxW / 2}
              y={y(g.q3)}
              width={boxW}
              height={Math.max(1, y(g.q1) - y(g.q3))}
              fill="#596fe433"
              stroke="#596fe4"
              rx="3"
            />
            <line
              x1={cx - boxW / 2}
              x2={cx + boxW / 2}
              y1={y(g.med)}
              y2={y(g.med)}
              stroke="#e37b91"
              strokeWidth="2.5"
            />
            <text
              x={cx}
              y={H - m.bottom + 14}
              fontSize="10"
              fill="#4b5871"
              textAnchor="end"
              transform={`rotate(-35 ${cx} ${H - m.bottom + 14})`}
            >
              {label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function ChartRenderer({ result }) {
  if (!result) {
    return <EmptyState text="Configure your chart to display the analysis." />;
  }

  const kind = result.type;

  if (kind === "heatmap") {
    return <Heatmap labels={result.labels} matrix={result.matrix} />;
  }

  if (kind === "box") {
    return result.groups?.length ? (
      <BoxPlot groups={result.groups} />
    ) : (
      <EmptyState text="No data is available for this box plot." />
    );
  }

  if (kind === "scatter") {
    const points = (result.points || []).map(([x, y]) => ({ x, y }));

    if (!points.length) {
      return <EmptyState text="No data is available for this scatter plot." />;
    }

    return (
      <ResponsiveContainer width="100%" height={300}>
        <ScatterChart margin={{ top: 10, right: 16, bottom: 24, left: 6 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis
            type="number"
            dataKey="x"
            name={result.xlabel}
            domain={["auto", "auto"]}
            tick={{ fontSize: 10 }}
            label={{ value: titleCase(result.xlabel), position: "insideBottom", offset: -12, fontSize: 11 }}
          />
          <YAxis
            type="number"
            dataKey="y"
            name={result.ylabel}
            domain={["auto", "auto"]}
            tick={{ fontSize: 10 }}
          />
          <Tooltip cursor={{ strokeDasharray: "3 3" }} />
          <Scatter data={points} fill="#596fe4" fillOpacity={0.4} />

          {result.fit && result.fitx && (
            <ReferenceLine
              segment={[
                { x: result.fitx[0], y: result.fit[0] },
                { x: result.fitx[1], y: result.fit[1] },
              ]}
              stroke="#e37b91"
              strokeWidth={2}
              ifOverflow="extendDomain"
            />
          )}
        </ScatterChart>
      </ResponsiveContainer>
    );
  }

  const labels = result.labels || [];
  const values = result.values || [];

  const data = labels.map((label, index) => ({
    name: String(label),
    value: Number(values[index] ?? 0),
  }));

  if (!data.length) {
    return (
      <EmptyState
        text={result.message || "No chart data is available for this selection."}
      />
    );
  }

  const axes = (
    <>
      <CartesianGrid strokeDasharray="3 3" vertical={false} />

      <XAxis
        dataKey="name"
        tick={{ fontSize: 10 }}
        interval="preserveStartEnd"
        angle={data.length > 8 ? -30 : 0}
        textAnchor={data.length > 8 ? "end" : "middle"}
        height={data.length > 8 ? 60 : 30}
      />

      <YAxis tick={{ fontSize: 10 }} />

      <Tooltip />
    </>
  );

  if (kind === "line") {
    return (
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={data}>
          {axes}

          <Line
            type="monotone"
            dataKey="value"
            stroke="#596fe4"
            strokeWidth={2.5}
            dot={{ r: 3 }}
          />
        </LineChart>
      </ResponsiveContainer>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={300}>
      <BarChart data={data} barCategoryGap={kind === "hist" ? 1 : "20%"}>
        {axes}

        <Bar dataKey="value" fill="#596fe4" radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

const chartTypes = [
  { value: "hist", label: "Histogram" },
  { value: "count", label: "Category Count" },
  { value: "bar", label: "Bar Chart" },
  { value: "line", label: "Line Chart" },
  { value: "box", label: "Box Plot" },
  { value: "scatter", label: "Scatter Plot" },
  { value: "heatmap", label: "Correlation Heatmap" },
];

const TIME_NAME = /month|year|week|day|date|season|quarter/i;
const PREFERRED_CATEGORY = /segment|channel|customer|roomtype|meal|deposit|hotel|month/i;

/* Works out which columns suit which chart. IDs are never offered. */
function buildChartOptions(columnMetadata, overview) {
  const list = Object.values(columnMetadata || {}).filter(
    (column) => column?.name && !column.is_id
  );

  const corr = overview?.corr || {};

  const target =
    overview?.target?.name ||
    list.find((column) => column.name.toLowerCase() === "adr")?.name ||
    "";

  // target first, then the features most related to it
  const relevance = (column) =>
    column.name === target ? -2 : -Math.abs(corr[column.name] ?? 0);

  const byRelevance = (items) =>
    [...items].sort((a, b) => relevance(a) - relevance(b));

  const numeric = byRelevance(
    list.filter((column) => column.type === "numeric" && column.unique >= 2)
  );

  // numeric with many distinct values (not flags / small counts)
  const continuous = numeric.filter((column) => column.unique > 12);

  // readable categories: 2 to 30 distinct values
  const category = list
    .filter(
      (column) =>
        column.name !== target && column.unique >= 2 && column.unique <= 30
    )
    .sort(
      (a, b) =>
        Number(PREFERRED_CATEGORY.test(b.name)) -
        Number(PREFERRED_CATEGORY.test(a.name))
    );

  const timeLike = list.filter(
    (column) =>
      column.unique >= 2 &&
      TIME_NAME.test(column.name) &&
      (column.type === "numeric" || column.unique <= 30)
  );

  const ordered = [
    ...timeLike,
    ...numeric.filter((column) => !timeLike.includes(column)),
  ];

  const names = (items) => items.map((column) => column.name);

  return {
    ready: list.length > 0,
    target,
    unique: Object.fromEntries(list.map((column) => [column.name, column.unique])),
    numeric: names(numeric),
    continuous: names(continuous),
    category: names(category),
    ordered: names(ordered),
    heatmapDefault: names(numeric).slice(0, 8),
  };
}

/* What each chart needs, and the features that fit it */
function getChartRules(o) {
  const yField = { label: "Numerical value (Y)", options: o.numeric };

  return {
    hist: {
      x: { label: "Numerical feature", options: o.continuous },
      guide: "Shows how one numerical feature is spread out. Good for spotting skew and outliers.",
    },
    count: {
      x: { label: "Categorical feature", options: o.category, showCount: true },
      guide: "Counts how many rows fall in each category.",
    },
    bar: {
      x: { label: "Category (X)", options: o.category, showCount: true },
      y: yField,
      agg: true,
      guide: "Compares a numerical feature across categories (average, median or total).",
    },
    box: {
      x: { label: "Category (X)", options: o.category, showCount: true },
      y: yField,
      guide: "Shows the spread of a numerical feature inside each category. The box is the middle 50% and the red line is the median.",
    },
    line: {
      x: { label: "Ordered feature (X)", options: o.ordered },
      y: yField,
      agg: true,
      guide: "Shows how a numerical feature changes along an ordered feature such as month or year.",
    },
    scatter: {
      x: { label: "Numerical feature (X)", options: o.continuous },
      y: { label: "Numerical feature (Y)", options: o.continuous },
      guide: "Shows the relationship between two numerical features, with a trend line.",
    },
    heatmap: {
      multi: { label: "Features to compare", options: o.numeric, max: 12 },
      guide: "Shows how strongly numerical features move together. Blue means they rise together, red means opposite.",
    },
  };
}

/* Returns a helpful message when the selection cannot produce this chart, otherwise "" */
function getChartProblem(config, rule) {
  if (!rule) return "";

  if (rule.multi) {
    if (!rule.multi.options.length) {
      return "This dataset has no numerical features to compare.";
    }

    const cols = config.cols || [];

    if (cols.length < 2) return "Select at least 2 features to compare.";

    if (cols.some((name) => !rule.multi.options.includes(name))) {
      return "Some selected features are not available in this dataset. Use the suggested features.";
    }

    return "";
  }

  for (const key of ["x", "y"]) {
    const field = rule[key];

    if (!field) continue;

    if (!field.options.length) {
      return "This dataset has no suitable feature for this chart. Try another chart type.";
    }

    if (!config[key]) {
      return `Choose a ${field.label.toLowerCase()} to continue.`;
    }

    if (!field.options.includes(config[key])) {
      return `"${config[key]}" is not available here. Choose another feature.`;
    }
  }

  if (rule.x && rule.y && config.x === config.y) {
    return "X and Y must be different features.";
  }

  return "";
}

/* Four starter charts that usually give a useful first look */
function buildSuggestions(o, rules) {
  const t = o.target && o.continuous.includes(o.target) ? o.target : o.continuous[0];

  if (!t) return [];

  const base = { x: "", y: "", cols: [], agg: "mean" };

  const box = o.category.find((name) => o.unique[name] <= 12);
  const time = o.ordered.find((name) => TIME_NAME.test(name));
  const partner = o.continuous.find((name) => name !== t);

  const candidates = [
    { ...base, type: "hist", x: t },
    box && { ...base, type: "box", x: box, y: t },
    time && time !== t && { ...base, type: "line", x: time, y: t },
    o.numeric.length >= 2 && { ...base, type: "heatmap", cols: o.heatmapDefault },
    partner && { ...base, type: "scatter", x: partner, y: t },
  ].filter(Boolean);

  return candidates
    .filter((config) => !getChartProblem(config, rules[config.type]))
    .slice(0, 4);
}

/* =========================================================
   COLUMN FILTER
========================================================= */

function ColumnFilter({
  column,
  metadata,
  value,
  onApply,
  onClose,
  style,
}) {
  const values = (
    metadata?.values ||
    metadata?.categories ||
    []
  ).map((item) => {
    if (typeof item === "object" && item !== null) {
      return {
        value: String(item.value ?? item.label ?? ""),
        count: item.count,
      };
    }

    return {
      value: String(item ?? ""),
      count: undefined,
    };
  });

  const [query, setQuery] = useState("");

  const [selected, setSelected] = useState(() =>
    Array.isArray(value?.values)
      ? value.values.map(String)
      : values.map((item) => item.value)
  );

  const [includeMissing, setIncludeMissing] = useState(
    value?.include_missing ?? false
  );

  const isNumeric = metadata?.type === "numeric";
  const [min, setMin] = useState(value?.min ?? "");
  const [max, setMax] = useState(value?.max ?? "");

  const filteredValues = values.filter((item) =>
    item.value.toLowerCase().includes(query.toLowerCase())
  );

  function toggleValue(label) {
    setSelected((current) =>
      current.includes(label)
        ? current.filter((item) => item !== label)
        : [...current, label]
    );
  }

  function selectAll() {
    setSelected(values.map((item) => item.value));
  }

  function clearAll() {
    setSelected([]);
    setIncludeMissing(false);
    setMin("");
    setMax("");
  }

  function apply() {
    if (isNumeric) {
      const range = {};

      if (min !== "" && Number.isFinite(Number(min))) range.min = Number(min);
      if (max !== "" && Number.isFinite(Number(max))) range.max = Number(max);

      if (Object.keys(range).length && includeMissing) {
        range.include_missing = true;
      }

      onApply(Object.keys(range).length ? range : null);
      onClose();
      return;
    }

    const allSelected = selected.length === values.length;

    const filter = {};

    if (!allSelected) {
      filter.values = selected;
    }

    if (includeMissing) {
      filter.include_missing = true;
    }

    onApply(
      Object.keys(filter).length ? filter : null
    );

    onClose();
  }

  return (
    <div
      className="column-filter-popup"
      style={style}
      onClick={(event) => event.stopPropagation()}
    >
      <div className="column-filter-heading">
        <strong>Filter by {titleCase(column)}</strong>

        <button
          className="column-filter-close"
          onClick={onClose}
          aria-label="Close filter"
        >
          <X size={15} />
        </button>
      </div>

      {isNumeric ? (
        <div className="column-filter-range">
          <p className="column-filter-hint">
            Show rows where the value is between:
          </p>

          <div className="column-filter-range-inputs">
            <label>
              Min
              <input
                type="number"
                value={min}
                placeholder={formatNumber(metadata?.min)}
                onChange={(event) => setMin(event.target.value)}
              />
            </label>

            <label>
              Max
              <input
                type="number"
                value={max}
                placeholder={formatNumber(metadata?.max)}
                onChange={(event) => setMax(event.target.value)}
              />
            </label>
          </div>

          <small>
            Available range: {formatNumber(metadata?.min)} to{" "}
            {formatNumber(metadata?.max)}
          </small>
        </div>
      ) : (
        <>
          <div className="column-filter-search">
            <Search size={14} />

            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search values..."
            />
          </div>

          <div className="column-filter-actions">
            <button onClick={selectAll}>Select All</button>
            <button onClick={clearAll}>Clear</button>
          </div>

          <div className="column-filter-values">
            {filteredValues.map((item, index) => (
              <label key={`${item.value}-${index}`}>
                <input
                  type="checkbox"
                  checked={selected.includes(item.value)}
                  onChange={() => toggleValue(item.value)}
                />

                <span>{item.value || "(Empty)"}</span>

                {item.count !== undefined && (
                  <small>{formatNumber(item.count)}</small>
                )}
              </label>
            ))}

            {!filteredValues.length && (
              <p className="column-filter-empty">No matching values found.</p>
            )}
          </div>
        </>
      )}

      <label className="column-filter-missing">
        <input
          type="checkbox"
          checked={includeMissing}
          onChange={(event) =>
            setIncludeMissing(event.target.checked)
          }
        />

        (Blanks)
      </label>

      <div className="column-filter-footer">
        <button
          className="column-filter-cancel"
          onClick={onClose}
        >
          Cancel
        </button>

        <button
          className="column-filter-apply"
          onClick={apply}
        >
          Apply
        </button>
      </div>
    </div>
  );
}

/* =========================================================
   DATASET TABLE (raw H2 data)
========================================================= */

function DatasetTable({
  data,
  columns,
  columnMetadata,
  loading,
  search,
  setSearch,
  page,
  setPage,
  pageSize,
  setPageSize,
  sortBy,
  setSortBy,
  sortDir,
  setSortDir,
  totalRows,
  filteredRows,
  totalPages,
  filters,
  setFilters,
  onDownload,
}) {
  const rows = data || [];

  const [openFilter, setOpenFilter] = useState(null);

  function sortColumn(column) {
    if (sortBy === column) {
      setSortDir(sortDir === "asc" ? "desc" : "asc");
    } else {
      setSortBy(column);
      setSortDir("asc");
    }

    setPage(1);
  }

  function applyFilter(column, filter) {
    setFilters((current) => {
      const updated = { ...current };

      if (filter) {
        updated[column] = filter;
      } else {
        delete updated[column];
      }

      return updated;
    });

    setPage(1);
  }

  function clearAllFilters() {
    setFilters({});
    setPage(1);
  }

  const activeFilterCount = Object.keys(filters).length;

  const startRow =
    filteredRows === 0 ? 0 : (page - 1) * pageSize + 1;

  const endRow = Math.min(page * pageSize, filteredRows);

  return (
    <section className="panel explorer-table-panel">
      <div className="explorer-table-toolbar">
        <div>
          <h3>Original H2 dataset</h3>

          <p>
            Rows {formatNumber(startRow)}–{formatNumber(endRow)} of{" "}
            {formatNumber(filteredRows)} matching records
            {" · "}
            {formatNumber(totalRows)} total records
          </p>
        </div>

        <div className="explorer-table-controls">
          <div className="explorer-search">
            <Search size={16} />

            <input
              value={search}
              onChange={(event) => {
                setSearch(event.target.value);
                setPage(1);
              }}
              placeholder="Search all columns..."
            />

            {search && (
              <button
                aria-label="Clear search"
                onClick={() => {
                  setSearch("");
                  setPage(1);
                }}
              >
                <X size={14} />
              </button>
            )}
          </div>

          <select
            className="select-control"
            value={pageSize}
            onChange={(event) => {
              setPageSize(Number(event.target.value));
              setPage(1);
            }}
          >
            {[25, 50, 100, 250, 500].map((size) => (
              <option key={size} value={size}>
                {size} rows
              </option>
            ))}
          </select>

          <button className="button button-secondary" onClick={onDownload}>
            <Download size={15} />
            Download CSV
          </button>
        </div>
      </div>

      {activeFilterCount > 0 && (
        <div className="active-filters-bar">
          <span>
            <Filter size={14} />

            {activeFilterCount} active{" "}
            {activeFilterCount === 1 ? "filter" : "filters"}
          </span>

          {Object.keys(filters).map((column) => (
            <button
              key={column}
              className="active-filter-chip"
              onClick={() => applyFilter(column, null)}
            >
              {titleCase(column)}
              <X size={13} />
            </button>
          ))}

          <button
            className="clear-filters-button"
            onClick={clearAllFilters}
          >
            Clear all
          </button>
        </div>
      )}

      <div className="explorer-table-wrap">
        {loading ? (
          <LoadingState text="Loading dataset records..." />
        ) : rows.length === 0 ? (
          <EmptyState text="No records match your current search and filters." />
        ) : (
          <table className="explorer-table">
            <thead>
              <tr>
                {columns.map((column) => {
                  const active = Boolean(filters[column]);

                  return (
                    <th key={column}>
                      <div className="table-header-content">
                        <button
                          className="table-sort-button"
                          onClick={() => sortColumn(column)}
                        >
                          {titleCase(column)}

                          {sortBy === column && (
                            <span>
                              {sortDir === "asc" ? " ↑" : " ↓"}
                            </span>
                          )}
                        </button>

                        <div className="column-filter-container">
                          <button
                            className={`column-filter-button ${
                              active ? "active" : ""
                            }`}
                            aria-label={`Filter ${column}`}
                            title={`Filter ${column}`}
                            onClick={(event) => {
                              if (openFilter?.column === column) {
                                setOpenFilter(null);
                                return;
                              }

                              const rect = event.currentTarget.getBoundingClientRect();

                              const dropdownWidth = 270;
                              const dropdownHeight = 390;

                              const left = Math.max(
                                8,
                                Math.min(
                                  rect.left,
                                  window.innerWidth - dropdownWidth - 8
                                )
                              );

                              const top =
                                rect.bottom + dropdownHeight + 8 > window.innerHeight
                                  ? Math.max(8, rect.top - dropdownHeight - 6)
                                  : rect.bottom + 6;

                              setOpenFilter({
                                column,
                                style: {
                                  top: `${top}px`,
                                  left: `${left}px`,
                                },
                              });
                            }}
                          >
                            <Filter size={13} />
                          </button>

                          {openFilter?.column === column && (
                            <ColumnFilter
                              column={column}
                              metadata={columnMetadata?.[column]}
                              value={filters[column]}
                              style={openFilter.style}
                              onApply={(filter) => applyFilter(column, filter)}
                              onClose={() => setOpenFilter(null)}
                            />
                          )}
                        </div>
                      </div>
                    </th>
                  );
                })}
              </tr>
            </thead>

            <tbody>
              {rows.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {columns.map((column) => (
                    <td
                      key={column}
                      title={String(row[column] ?? "")}
                    >
                      {row[column] === null ||
                      row[column] === undefined
                        ? "—"
                        : String(row[column])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="explorer-pagination">
        <span>
          Page {page} of {Math.max(totalPages, 1)}
        </span>

        <div>
          <button
            className="icon-button"
            disabled={page <= 1 || loading}
            onClick={() => setPage(1)}
            aria-label="First page"
            title="First page"
          >
            «
          </button>

          <button
            className="icon-button"
            disabled={page <= 1 || loading}
            onClick={() =>
              setPage((current) => Math.max(1, current - 1))
            }
            aria-label="Previous page"
          >
            <ChevronLeft size={19} />
          </button>

          <button
            className="icon-button"
            disabled={page >= totalPages || loading}
            onClick={() =>
              setPage((current) =>
                Math.min(totalPages, current + 1)
              )
            }
            aria-label="Next page"
          >
            <ChevronRight size={19} />
          </button>

          <button
            className="icon-button"
            disabled={page >= totalPages || loading}
            onClick={() => setPage(totalPages)}
            aria-label="Last page"
            title="Last page"
          >
            »
          </button>
        </div>
      </div>
    </section>
  );
}

/* =========================================================
   MAIN DATASET EXPLORER
========================================================= */

export default function DatasetExplorer({ variants }) {
  const [section, setSection] = useState("table");

  /* Used by the charts only */
  const [variant, setVariant] = useState("");
  const [part, setPart] = useState("all");

  /* Raw table state (independent of variant / part) */
  const [rowsData, setRowsData] = useState(null);
  const [rawMeta, setRawMeta] = useState({});
  const [edaFiles, setEdaFiles] = useState(null);

  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(25);
  const [search, setSearch] = useState("");
  const [sortBy, setSortBy] = useState("");
  const [sortDir, setSortDir] = useState("asc");
  const [filters, setFilters] = useState({});

  /* Chart state (cleaned variants) */
  const [columnMetadata, setColumnMetadata] = useState({});

  const [chartConfigs, setChartConfigs] = useState([
    { type: "hist", x: "", y: "", cols: [], agg: "mean" },
  ]);

  const [overview, setOverview] = useState(null);

  const [chartResults, setChartResults] = useState([]);
  const [chartLoading, setChartLoading] = useState(false);

  /* Loading and error state */
  const [loading, setLoading] = useState({ rows: false, eda: false });
  const [errors, setErrors] = useState({});

  /* =======================================================
     VARIANTS (charts only)
  ======================================================= */

  const variantList = useMemo(
    () =>
      extractList(variants, "variants")
        .map((item) =>
          typeof item === "string"
            ? item
            : item?.name || item?.id
        )
        .filter(Boolean),
    [variants]
  );

  useEffect(() => {
    if (!variant && variantList.length) {
      setVariant(variantList[0]);
    }
  }, [variantList, variant]);

  const columns = rowsData?.columns || [];

  const chartOptions = useMemo(
    () => buildChartOptions(columnMetadata, overview),
    [columnMetadata, overview]
  );

  const rules = useMemo(() => getChartRules(chartOptions), [chartOptions]);

  function defaultConfig(type) {
    const rule = rules[type];

    const config = { type, x: "", y: "", cols: [], agg: "mean" };

    if (rule?.x) config.x = rule.x.options[0] || "";

    if (rule?.y) {
      config.y = rule.y.options.find((name) => name !== config.x) || "";
    }

    if (rule?.multi) config.cols = chartOptions.heatmapDefault;

    return config;
  }

  // fill in sensible defaults once the column information is available
  useEffect(() => {
    if (!chartOptions.ready) return;

    setChartConfigs((current) =>
      current.map((config) => {
        const rule = rules[config.type];

        const missing =
          (rule?.x && !config.x) ||
          (rule?.y && !config.y) ||
          (rule?.multi && !config.cols?.length);

        return missing ? defaultConfig(config.type) : config;
      })
    );
  }, [chartOptions]);

  /* =======================================================
     RAW TABLE: rows, column info for filters, download
  ======================================================= */

  async function loadRows() {
    setLoading((current) => ({ ...current, rows: true }));
    setErrors((current) => ({ ...current, rows: "" }));

    try {
      const params = new URLSearchParams({
        part: "raw",
        page: String(page),
        page_size: String(pageSize),
        search,
        sort_by: sortBy,
        sort_dir: sortDir,
        filters: JSON.stringify(filters),
      });

      setRowsData(await request(`/dataset/rows?${params}`));
    } catch (error) {
      setErrors((current) => ({ ...current, rows: error.message }));
    } finally {
      setLoading((current) => ({ ...current, rows: false }));
    }
  }

  async function loadRawMeta() {
    try {
      const result = await request("/dataset/columns?part=raw");

      setRawMeta(
        Object.fromEntries(
          (result.columns || []).map((column) => [column.name, column])
        )
      );
    } catch (error) {
      console.error("Unable to load raw column metadata:", error);
    }
  }

  function downloadRaw() {
    window.open(`${API}/dataset/download?part=raw`, "_blank");
  }

  /* =======================================================
     CHARTS: column info and overview for the chosen variant
  ======================================================= */

  async function loadColumnMetadata() {
    if (!variant) return;

    try {
      const params = new URLSearchParams({ variant, part });
      const result = await request(`/dataset/columns?${params}`);

      setColumnMetadata(
        Object.fromEntries(
          (result.columns || []).map((column) => [column.name, column])
        )
      );
    } catch (error) {
      console.error("Unable to load column metadata:", error);
    }
  }

  async function loadOverview() {
    if (!variant) return;

    try {
      const params = new URLSearchParams({ variant, part });

      setOverview(await request(`/overview?${params}`));
    } catch (error) {
      setOverview(null);
    }
  }

  /* =======================================================
     EDA FILES
  ======================================================= */

  async function loadEdaFiles() {
    setLoading((current) => ({ ...current, eda: true }));
    setErrors((current) => ({ ...current, eda: "" }));

    try {
      setEdaFiles(await request("/eda/files"));
    } catch (error) {
      setErrors((current) => ({ ...current, eda: error.message }));
    } finally {
      setLoading((current) => ({ ...current, eda: false }));
    }
  }

  /* =======================================================
     EFFECTS
  ======================================================= */

  useEffect(() => {
    loadRawMeta();
  }, []);

  useEffect(() => {
    if (section === "table") loadRows();

    if (section === "visuals" && !edaFiles) loadEdaFiles();
  }, [section, page, pageSize, search, sortBy, sortDir, filters]);

  useEffect(() => {
    if (variant) loadColumnMetadata();
  }, [variant, part]);

  useEffect(() => {
    if (section === "visuals" && variant) loadOverview();
  }, [section, variant, part]);

  // changing the variant or partition only resets the charts
  useEffect(() => {
    setColumnMetadata({});
    setOverview(null);
    setChartResults([]);
  }, [variant, part]);

  /* =======================================================
     CHART CONFIGURATION
  ======================================================= */

  function updateChart(index, key, value) {
    setChartConfigs((current) =>
      current.map((config, i) =>
        i === index
          ? { ...config, [key]: value }
          : config
      )
    );
  }

  function addChart() {
    if (chartConfigs.length >= 4) return;

    setChartConfigs((current) => [...current, defaultConfig("hist")]);
  }

  function removeChart(index) {
    setChartConfigs((current) =>
      current.filter((_, i) => i !== index)
    );

    setChartResults((current) =>
      current.filter((_, i) => i !== index)
    );
  }

  async function generateCharts(configs = chartConfigs) {
    setChartLoading(true);
    setChartResults([]);

    const results = await Promise.all(
      configs.map(async (config) => {
        try {
          const params = new URLSearchParams({
            variant,
            part,
            type: config.type,
            x: config.x || "",
            y: config.y || "",
            agg: config.agg || "mean",
            cols: (config.cols || []).join(","),
          });

          const result = await request(`/chart?${params}`);

          return { result, error: "" };
        } catch (error) {
          return { result: null, error: error.message };
        }
      })
    );

    setChartResults(results);
    setChartLoading(false);
  }

  function suggestCharts() {
    const next = buildSuggestions(chartOptions, rules);

    if (!next.length) return;

    setChartConfigs(next);
    generateCharts(next);
  }

  function assetUrl(path) {
    return `${API}/eda/file/${String(path)
      .split("/")
      .map(encodeURIComponent)
      .join("/")}`;
  }

  const tabItems = [
    { id: "table", label: "View Dataset", icon: Table2 },
    { id: "visuals", label: "Visual Analysis", icon: BarChart3 },
  ];

  const files = extractList(edaFiles, "files");

  /* =======================================================
     RENDER
  ======================================================= */

  return (
    <div className="dataset-explorer">
      {/* INTRO */}

      <section className="explorer-intro">
        <div>
          <div className="explorer-kicker">
            <Layers3 size={15} />
            DATA WORKSPACE
          </div>

          <h2>Explore your hotel dataset</h2>

          <p>
            Browse the original H2 records, then analyse the cleaned
            variants with charts.
          </p>
        </div>

        <div className="explorer-intro-icon">
          <DatabaseIcon />
        </div>
      </section>

      {/* NAVIGATION TABS */}

      <div className="explorer-tabs">
        {tabItems.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            className={`explorer-tab ${section === id ? "active" : ""}`}
            onClick={() => setSection(id)}
          >
            <Icon size={17} />
            {label}
          </button>
        ))}
      </div>

      {/* =================================================
          VIEW DATASET: original H2 data, no variant needed
      ================================================= */}

      {section === "table" && (
        <>
          <div className="explorer-overview-metrics">
            <MetricCard
              label="Total records"
              value={rowsData?.total_rows}
              icon={Database}
              description="Original H2 file"
            />

            <MetricCard
              label="Filtered records"
              value={rowsData?.filtered_rows}
              icon={Filter}
              description="Matching your search and filters"
            />

            <MetricCard
              label="Features"
              value={columns.length}
              icon={Layers3}
              description="Available columns"
            />

            <MetricCard
              label="Current page"
              value={page}
              icon={Table2}
              description={`Page size: ${pageSize}`}
            />
          </div>

          {errors.rows ? (
            <ErrorState message={errors.rows} retry={loadRows} />
          ) : (
            <DatasetTable
              data={rowsData?.rows}
              columns={columns}
              columnMetadata={rawMeta}
              loading={loading.rows}
              search={search}
              setSearch={setSearch}
              page={page}
              setPage={setPage}
              pageSize={pageSize}
              setPageSize={setPageSize}
              sortBy={sortBy}
              setSortBy={setSortBy}
              sortDir={sortDir}
              setSortDir={setSortDir}
              totalRows={rowsData?.total_rows || 0}
              filteredRows={rowsData?.filtered_rows || 0}
              totalPages={rowsData?.total_pages || 1}
              filters={filters}
              setFilters={setFilters}
              onDownload={downloadRaw}
            />
          )}
        </>
      )}

      {/* =================================================
          VISUAL ANALYSIS: cleaned variants + EDA report
      ================================================= */}

      {section === "visuals" && (
        <>
          <section className="explorer-selection panel">
            <div className="explorer-select-field">
              <label>Dataset variant (cleaned data)</label>

              <select
                className="select-control"
                value={variant}
                onChange={(event) => setVariant(event.target.value)}
              >
                <option value="">Select variant</option>

                {variantList.map((item) => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
              </select>
            </div>

            <div className="explorer-select-field">
              <label>Partition</label>

              <select
                className="select-control"
                value={part}
                onChange={(event) => setPart(event.target.value)}
              >
                <option value="all">All data (train + test)</option>
                <option value="train">Training data</option>
                <option value="test">Testing data</option>
              </select>
            </div>
          </section>

          {!variant ? (
            <EmptyState text="Select a dataset variant to build charts." />
          ) : (
            <>
              <section className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Chart configuration</h3>

                    <p>Build up to four charts using the selected dataset.</p>
                  </div>

                  <div className="chart-heading-actions">
                    <button
                      className="button button-secondary"
                      onClick={suggestCharts}
                      disabled={!chartOptions.ready || chartLoading}
                    >
                      <Sparkles size={15} />
                      Suggest charts for me
                    </button>

                    <button
                      className="button button-secondary"
                      onClick={addChart}
                      disabled={chartConfigs.length >= 4}
                    >
                      + Add chart
                    </button>
                  </div>
                </div>

                <div className="chart-config-grid">
                  {chartConfigs.map((config, index) => (
                    <div className="chart-config-card" key={index}>
                      <div className="chart-config-heading">
                        <strong>Chart {index + 1}</strong>

                        {chartConfigs.length > 1 && (
                          <button
                            className="icon-button"
                            onClick={() => removeChart(index)}
                            aria-label={`Remove chart ${index + 1}`}
                          >
                            <X size={17} />
                          </button>
                        )}
                      </div>

                      <label>Chart type</label>

                      <select
                        className="select-control full-width"
                        value={config.type}
                        onChange={(event) =>
                          setChartConfigs((current) =>
                            current.map((item, i) =>
                              i === index
                                ? defaultConfig(event.target.value)
                                : item
                            )
                          )
                        }
                      >
                        {chartTypes.map((type) => (
                          <option key={type.value} value={type.value}>
                            {type.label}
                          </option>
                        ))}
                      </select>

                      {(() => {
                        const rule = rules[config.type];
                        const problem = getChartProblem(config, rule);

                        const renderSelect = (key, field) => (
                          <>
                            <label>{field.label}</label>

                            <select
                              className="select-control full-width"
                              value={config[key]}
                              onChange={(event) =>
                                updateChart(index, key, event.target.value)
                              }
                            >
                              {!config[key] && (
                                <option value="">Select a feature</option>
                              )}

                              {config[key] &&
                                !field.options.includes(config[key]) && (
                                  <option value={config[key]} disabled>
                                    {config[key]} (unavailable)
                                  </option>
                                )}

                              {field.options.map((name) => (
                                <option key={name} value={name}>
                                  {titleCase(name)}
                                  {field.showCount
                                    ? ` · ${chartOptions.unique[name]} values`
                                    : ""}
                                </option>
                              ))}
                            </select>
                          </>
                        );

                        return (
                          <>
                            <p className="chart-guide">{rule?.guide}</p>

                            {rule?.x && renderSelect("x", rule.x)}

                            {rule?.y && renderSelect("y", rule.y)}

                            {rule?.agg && (
                              <>
                                <label>Show</label>

                                <select
                                  className="select-control full-width"
                                  value={config.agg}
                                  onChange={(event) =>
                                    updateChart(index, "agg", event.target.value)
                                  }
                                >
                                  <option value="mean">Average</option>
                                  <option value="median">Median</option>
                                  <option value="sum">Total</option>
                                </select>
                              </>
                            )}

                            {rule?.multi && (
                              <>
                                <label>
                                  {rule.multi.label} ({config.cols?.length || 0}{" "}
                                  selected, 2 to {rule.multi.max})
                                </label>

                                <div className="heatmap-picker">
                                  {rule.multi.options.map((name) => {
                                    const checked = (config.cols || []).includes(name);

                                    const full =
                                      !checked &&
                                      (config.cols || []).length >= rule.multi.max;

                                    return (
                                      <label
                                        key={name}
                                        className={`heatmap-chip ${checked ? "on" : ""}`}
                                      >
                                        <input
                                          type="checkbox"
                                          checked={checked}
                                          disabled={full}
                                          onChange={() =>
                                            updateChart(
                                              index,
                                              "cols",
                                              checked
                                                ? config.cols.filter((n) => n !== name)
                                                : [...(config.cols || []), name]
                                            )
                                          }
                                        />
                                        {titleCase(name)}
                                      </label>
                                    );
                                  })}
                                </div>

                                <button
                                  className="button button-secondary"
                                  onClick={() =>
                                    updateChart(
                                      index,
                                      "cols",
                                      chartOptions.heatmapDefault
                                    )
                                  }
                                >
                                  Use suggested features
                                </button>
                              </>
                            )}

                            {problem && (
                              <p className="chart-warning">{problem}</p>
                            )}
                          </>
                        );
                      })()}
                    </div>
                  ))}
                </div>

                <button
                  className="button button-primary"
                  onClick={() => generateCharts()}
                  disabled={
                    chartLoading ||
                    chartConfigs.some((config) =>
                      getChartProblem(config, rules[config.type])
                    )
                  }
                >
                  <BarChart3 size={16} />

                  {chartLoading ? "Generating charts..." : "Generate charts"}
                </button>
              </section>

              {chartLoading && (
                <LoadingState text="Generating visualizations..." />
              )}

              {chartResults.length > 0 && (
                <div
                  className={`chart-results-grid charts-${chartResults.length}`}
                >
                  {chartResults.map((item, index) => (
                    <section
                      className={`panel chart-result-card ${
                        item.result?.type === "heatmap" ? "wide" : ""
                      }`}
                      key={index}
                    >
                      <div className="panel-heading">
                        <div>
                          <h3>{item.result?.title || `Chart ${index + 1}`}</h3>

                          <p>
                            {
                              chartTypes.find(
                                (type) =>
                                  type.value === chartConfigs[index]?.type
                              )?.label
                            }
                          </p>
                        </div>
                      </div>

                      {item.error ? (
                        <ErrorState message={item.error} />
                      ) : (
                        <>
                          <ChartRenderer result={item.result} />

                          <Insights items={item.result?.summary} />
                        </>
                      )}
                    </section>
                  ))}
                </div>
              )}
            </>
          )}

          {/* EDA REPORT: original H2 data */}

          <section className="panel">
            <div className="panel-heading">
              <div>
                <h3>EDA report (original H2 data)</h3>

                <p>
                  Plots and tables from the exploration of the original
                  dataset. They do not change with the variant selected above.
                </p>
              </div>

              <button
                className="button button-secondary"
                onClick={loadEdaFiles}
                disabled={loading.eda}
              >
                <RefreshCw size={15} />
                Refresh files
              </button>
            </div>

            {errors.eda ? (
              <ErrorState message={errors.eda} retry={loadEdaFiles} />
            ) : loading.eda ? (
              <LoadingState text="Loading EDA report..." />
            ) : files.length === 0 ? (
              <EmptyState text="No EDA files were found." />
            ) : (
              <div className="eda-groups">
                {Object.entries(
                  files.reduce((groups, file) => {
                    const key = file.category || "Other";
                    (groups[key] = groups[key] || []).push(file);
                    return groups;
                  }, {})
                ).map(([category, items]) => (
                  <div className="eda-group" key={category}>
                    <h4>{titleCase(category)}</h4>

                    <div className="eda-files-grid">
                      {items.map((file, index) => {
                        const path = file.path || file.name;
                        const isImage = String(path)
                          .toLowerCase()
                          .endsWith(".png");

                        return isImage ? (
                          <a
                            key={index}
                            className="eda-image-card"
                            href={assetUrl(path)}
                            target="_blank"
                            rel="noreferrer"
                          >
                            <img
                              src={assetUrl(path)}
                              alt={file.name}
                              loading="lazy"
                            />
                            <strong>{file.name}</strong>
                          </a>
                        ) : (
                          <a
                            key={index}
                            className="eda-file-card"
                            href={assetUrl(path)}
                            target="_blank"
                            rel="noreferrer"
                          >
                            <FileSpreadsheet size={20} />
                            <span>
                              <strong>{file.name || path}</strong>
                            </span>
                          </a>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}

function DatabaseIcon() {
  return <Activity size={28} />;
}