/* QuantFactor AI — Interactive Studio Frontend */

const PALETTE = [
  "#38bdf8", "#22c55e", "#a855f7", "#f59e0b", "#f43f5e",
  "#14b8a6", "#818cf8", "#fb7185", "#eab308", "#06b6d4", "#ec4899"
];

const charts = {};
let catalog = null;
let lastBacktest = null;

// Uploaded CSV text (ticker, name, sector) is untrusted: escape it before using innerHTML.
function escapeHtml(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

function fmtPct(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

function fmtSignedPct(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  const sign = v >= 0 ? "+" : "";
  return `${sign}${(v * 100).toFixed(digits)}%`;
}

function fmtNum(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toFixed(digits);
}

function destroyChart(id) {
  if (charts[id]) {
    charts[id].destroy();
    delete charts[id];
  }
}

function baseChartOptions(yPct = false) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { labels: { color: "#cbd5e1", boxWidth: 12, font: { size: 11 } } },
    },
    scales: {
      x: { ticks: { color: "#94a3b8", maxTicksLimit: 10 }, grid: { color: "rgba(148,163,184,0.08)" } },
      y: {
        ticks: {
          color: "#94a3b8",
          callback: (val) => (yPct ? `${(val * 100).toFixed(0)}%` : val),
        },
        grid: { color: "rgba(148,163,184,0.1)" },
      },
    },
  };
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  return res.json();
}

/* -------------------- INIT & CONTROLS -------------------- */
async function init() {
  setupTabs();
  const [health, cat] = await Promise.all([api("/api/health"), api("/api/catalog")]);
  catalog = cat;
  document.getElementById("dataset-badge").textContent =
    `${health.dataset_source} | ${health.date_range[0]} – ${health.date_range[1]}`;

  populateControls(cat);
  setupEventListeners();

  // Initial loads
  await Promise.all([runBacktest(), loadFactorAnalytics(), runScreen()]);
}

function setupTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "compare" && !charts["compare"]) {
        runCompare();
      }
    });
  });
}

function populateControls(cat) {
  const defaults = new Set(["value", "quality", "momentum", "volatility", "growth"]);
  const chipWrap = document.getElementById("factor-checkboxes");
  chipWrap.innerHTML = "";
  cat.factor_styles.forEach((f) => {
    const checked = defaults.has(f.id);
    const lbl = document.createElement("label");
    lbl.className = `chip ${checked ? "checked" : ""}`;
    lbl.innerHTML = `<input type="checkbox" value="${f.id}" ${checked ? "checked" : ""}/> ${f.id.replace("_", " ")}`;
    lbl.querySelector("input").addEventListener("change", (e) => {
      lbl.classList.toggle("checked", e.target.checked);
    });
    chipWrap.appendChild(lbl);
  });

  const fillSelect = (id, items, defaultVal) => {
    const el = document.getElementById(id);
    el.innerHTML = items.map((i) => `<option value="${i.id}">${i.label}</option>`).join("");
    if (defaultVal) el.value = defaultVal;
  };
  fillSelect("weighting-method", cat.weighting_methods, "risk_parity");
  fillSelect("timing-mode", cat.timing_modes, "partial_timing");
  fillSelect("rebalance-mode", cat.rebalance_modes, "periodic");

  // Screener sliders
  const sliders = document.getElementById("screener-sliders");
  sliders.innerHTML = "";
  const defaultW = { value: 25, quality: 25, momentum: 20, volatility: 15, growth: 15 };
  cat.factor_styles.forEach((f) => {
    const v = defaultW[f.id] || 0;
    const div = document.createElement("div");
    div.className = "slider-item";
    div.innerHTML = `
      <div class="slider-head">
        <span>${f.label}</span>
        <strong id="sv-${f.id}">${v}%</strong>
      </div>
      <input type="range" min="0" max="50" step="5" value="${v}" data-factor="${f.id}" />
    `;
    const inp = div.querySelector("input");
    inp.addEventListener("input", () => {
      document.getElementById(`sv-${f.id}`).textContent = `${inp.value}%`;
    });
    sliders.appendChild(div);
  });
}

function setupEventListeners() {
  document.getElementById("btn-run-backtest").addEventListener("click", runBacktest);
  document.getElementById("btn-refresh-factors").addEventListener("click", loadFactorAnalytics);
  document.getElementById("btn-run-compare").addEventListener("click", runCompare);
  document.getElementById("btn-run-screen").addEventListener("click", runScreen);
  document.getElementById("btn-upload-csv").addEventListener("click", uploadCsv);
  document.getElementById("btn-reset-data").addEventListener("click", async () => {
    await api("/api/reset-dataset", { method: "POST" });
    const h = await api("/api/health");
    document.getElementById("dataset-badge").textContent =
      `${h.dataset_source} | ${h.date_range[0]} – ${h.date_range[1]}`;
    await Promise.all([runBacktest(), loadFactorAnalytics(), runScreen()]);
  });
}

function getSelectedFactors() {
  return Array.from(document.querySelectorAll("#factor-checkboxes input:checked")).map((i) => i.value);
}

/* -------------------- TAB 1: BACKTEST -------------------- */
async function runBacktest() {
  const selected = getSelectedFactors();
  if (selected.length === 0) {
    alert("Please select at least one factor style.");
    return;
  }
  const btn = document.getElementById("btn-run-backtest");
  btn.textContent = "Running Backtest...";
  btn.disabled = true;

  try {
    const payload = {
      selected_factors: selected,
      weighting_method: document.getElementById("weighting-method").value,
      timing_mode: document.getElementById("timing-mode").value,
      combination_mode: document.getElementById("combination-mode").value,
      rebalance_mode: document.getElementById("rebalance-mode").value,
      top_n: Number(document.getElementById("top-n").value),
      max_weight: Number(document.getElementById("max-weight").value) / 100,
      transaction_cost_bps: Number(document.getElementById("cost-bps").value),
      timing_tilt: Number(document.getElementById("timing-tilt").value),
      sector_neutral: document.getElementById("sector-neutral").checked,
      crash_protection: document.getElementById("crash-protection").checked,
    };

    const data = await api("/api/backtest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    lastBacktest = data;
    renderBacktest(data);
    renderRiskAndAttribution(data);
  } catch (err) {
    alert(`Backtest failed: ${err.message}`);
  } finally {
    btn.textContent = "Run Walk-Forward Backtest";
    btn.disabled = false;
  }
}

function renderBacktest(data) {
  const m = data.metrics;
  const kpis = [
    { label: "CAGR (Net)", val: fmtSignedPct(m.cagr), sub: `BM: ${fmtSignedPct(m.benchmark_cagr)}`, cls: m.cagr >= 0 ? "pos" : "neg" },
    { label: "Sharpe Ratio", val: fmtNum(m.sharpe_ratio, 3), sub: `Sortino: ${fmtNum(m.sortino_ratio, 2)}`, cls: "accent" },
    { label: "Information Ratio", val: fmtNum(m.information_ratio, 3), sub: `TE: ${fmtPct(m.tracking_error)}`, cls: m.information_ratio >= 0 ? "pos" : "neg" },
    { label: "Alpha (Ann.)", val: fmtSignedPct(m.alpha_ann), sub: `Beta: ${fmtNum(m.beta, 2)}`, cls: m.alpha_ann >= 0 ? "pos" : "neg" },
    { label: "Max Drawdown", val: fmtPct(m.max_drawdown), sub: `BM MDD: ${fmtPct(m.benchmark_mdd)}`, cls: "neg" },
    { label: "Monthly Turnover", val: fmtPct(m.avg_monthly_turnover, 1), sub: `Win Rate: ${fmtPct(m.win_rate, 1)}`, cls: "" },
  ];

  document.getElementById("kpi-cards").innerHTML = kpis
    .map(
      (k) => `<div class="kpi"><div class="kpi-label">${k.label}</div><div class="kpi-val ${k.cls}">${k.val}</div><div class="kpi-sub">${k.sub}</div></div>`
    )
    .join("");

  const lastRegime = data.regime_history[data.regime_history.length - 1] || "—";
  const lastScale = data.crash_scale_history[data.crash_scale_history.length - 1] ?? 1.0;
  document.getElementById("regime-summary").textContent =
    `Latest Regime: ${lastRegime} | Crash Guard Active Scale: ${(lastScale * 100).toFixed(0)}%`;

  // Equity curve
  destroyChart("equity");
  charts["equity"] = new Chart(document.getElementById("chart-equity"), {
    type: "line",
    data: {
      labels: data.dates,
      datasets: [
        { label: "Multi-Factor Portfolio", data: data.equity_curve, borderColor: "#38bdf8", backgroundColor: "rgba(56,189,248,0.12)", fill: true, borderWidth: 2.2, pointRadius: 0 },
        { label: "Cap-Weighted Benchmark", data: data.benchmark_curve, borderColor: "#94a3b8", borderDash: [5, 4], borderWidth: 1.8, pointRadius: 0 },
      ],
    },
    options: baseChartOptions(false),
  });

  // Drawdown
  destroyChart("drawdown");
  charts["drawdown"] = new Chart(document.getElementById("chart-drawdown"), {
    type: "line",
    data: {
      labels: data.dates,
      datasets: [
        { label: "Drawdown", data: data.drawdowns, borderColor: "#f43f5e", backgroundColor: "rgba(244,63,94,0.18)", fill: true, borderWidth: 1.6, pointRadius: 0 },
      ],
    },
    options: baseChartOptions(true),
  });

  // Dynamic Factor Weights Stacked Area
  destroyChart("factor-weights");
  const fKeys = Object.keys(data.factor_weights_history);
  charts["factor-weights"] = new Chart(document.getElementById("chart-factor-weights"), {
    type: "line",
    data: {
      labels: data.dates,
      datasets: fKeys.map((k, i) => ({
        label: k,
        data: data.factor_weights_history[k],
        borderColor: PALETTE[i % PALETTE.length],
        backgroundColor: PALETTE[i % PALETTE.length] + "55",
        fill: true,
        borderWidth: 1.2,
        pointRadius: 0,
      })),
    },
    options: {
      ...baseChartOptions(true),
      scales: {
        x: { ticks: { color: "#94a3b8", maxTicksLimit: 8 }, grid: { color: "rgba(148,163,184,0.08)" } },
        y: { stacked: true, min: 0, max: 1, ticks: { color: "#94a3b8", callback: (v) => `${(v * 100).toFixed(0)}%` } },
      },
    },
  });

  // Holdings table
  const tbody = document.querySelector("#table-holdings tbody");
  tbody.innerHTML = data.latest_holdings
    .slice(0, 25)
    .map(
      (h) => `
      <tr>
        <td><strong>${escapeHtml(h.ticker)}</strong></td>
        <td>${escapeHtml(h.name)}</td>
        <td>${escapeHtml(h.sector)}</td>
        <td class="accent">${fmtPct(h.weight, 2)}</td>
        <td class="${h.composite_score >= 0 ? "pos" : "neg"}">${fmtNum(h.composite_score, 2)}</td>
        <td>$${fmtNum(h.market_cap_b, 1)}B</td>
        <td>$${fmtNum(h.adv_m, 1)}M</td>
      </tr>`
    )
    .join("");
}

/* -------------------- TAB 2: 10-FACTOR LAB -------------------- */
async function loadFactorAnalytics() {
  const data = await api("/api/factors/analytics");
  const tbody = document.querySelector("#table-factor-stats tbody");
  tbody.innerHTML = data.factors
    .map((f) => {
      const s = data.analytics[f];
      const imp = data.lasso_importance[f] ?? 0;
      return `
        <tr>
          <td><strong>${data.labels[f]}</strong></td>
          <td class="${s.ic_mean >= 0 ? "pos" : "neg"}">${fmtNum(s.ic_mean, 4)}</td>
          <td>${fmtNum(s.rank_ic_mean, 4)}</td>
          <td>${fmtNum(s.ic_t_stat, 2)}</td>
          <td>${fmtPct(s.hit_rate, 1)}</td>
          <td class="${s.ls_ann_return >= 0 ? "pos" : "neg"}">${fmtSignedPct(s.ls_ann_return)}</td>
          <td>${fmtNum(s.ls_sharpe, 2)}</td>
          <td class="accent"><strong>${fmtNum(s.information_ratio, 2)}</strong></td>
          <td>${fmtPct(s.tracking_error, 2)}</td>
          <td>${fmtPct(s.avg_monthly_turnover, 1)}</td>
          <td>${fmtPct(imp, 1)}</td>
        </tr>`;
    })
    .join("");

  // L/S Factor curves
  destroyChart("factor-ls");
  charts["factor-ls"] = new Chart(document.getElementById("chart-factor-ls"), {
    type: "line",
    data: {
      labels: data.dates,
      datasets: data.factors.map((f, i) => ({
        label: f,
        data: data.cumulative_ls_curves[f],
        borderColor: PALETTE[i % PALETTE.length],
        borderWidth: 1.7,
        pointRadius: 0,
      })),
    },
    options: baseChartOptions(false),
  });

  // Lasso Importance bar
  destroyChart("lasso-imp");
  charts["lasso-imp"] = new Chart(document.getElementById("chart-lasso-imp"), {
    type: "bar",
    data: {
      labels: data.factors,
      datasets: [
        {
          label: "Lasso L1 Factor Importance",
          data: data.factors.map((f) => data.lasso_importance[f] ?? 0),
          backgroundColor: data.factors.map((_, i) => PALETTE[i % PALETTE.length] + "cc"),
          borderRadius: 6,
        },
      ],
    },
    options: baseChartOptions(true),
  });

  // Correlation Heatmap Table
  let html = "<table><thead><tr><th>Factor</th>";
  data.factors.forEach((f) => (html += `<th>${f.slice(0, 6)}</th>`));
  html += "</tr></thead><tbody>";
  data.factors.forEach((f, i) => {
    html += `<tr><td><strong>${f}</strong></td>`;
    data.correlation_matrix[i].forEach((val) => {
      const alpha = Math.min(0.65, Math.abs(val) * 0.75);
      const bg = val >= 0 ? `rgba(56, 189, 248, ${alpha})` : `rgba(244, 63, 94, ${alpha})`;
      html += `<td class="corr-cell" style="background:${bg}">${val.toFixed(2)}</td>`;
    });
    html += "</tr>";
  });
  html += "</tbody></table>";
  document.getElementById("corr-heatmap-wrap").innerHTML = html;
}

/* -------------------- TAB 3: COMPARE 11 STRATEGIES -------------------- */
async function runCompare() {
  const selected = getSelectedFactors();
  const btn = document.getElementById("btn-run-compare");
  btn.textContent = "Benchmarking 11 Strategies...";
  btn.disabled = true;

  try {
    const data = await api("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ selected_factors: selected.length ? selected : ["value", "quality", "momentum", "volatility", "growth"] }),
    });
    const sorted = [...data.strategies].sort((a, b) => b.sharpe_ratio - a.sharpe_ratio);

    destroyChart("compare");
    charts["compare"] = new Chart(document.getElementById("chart-compare"), {
      type: "line",
      data: {
        labels: sorted[0].dates,
        datasets: sorted.map((s, i) => ({
          label: s.method,
          data: s.equity_curve,
          borderColor: PALETTE[i % PALETTE.length],
          borderWidth: i < 3 ? 2.4 : 1.4,
          pointRadius: 0,
        })),
      },
      options: baseChartOptions(false),
    });

    const tbody = document.querySelector("#table-compare tbody");
    tbody.innerHTML = sorted
      .map(
        (s) => `
        <tr>
          <td><strong>${s.method}</strong></td>
          <td>${s.timing_mode}</td>
          <td class="${s.cagr >= 0 ? "pos" : "neg"}">${fmtSignedPct(s.cagr)}</td>
          <td class="${s.excess_cagr >= 0 ? "pos" : "neg"}">${fmtSignedPct(s.excess_cagr)}</td>
          <td>${fmtPct(s.ann_volatility)}</td>
          <td class="accent"><strong>${fmtNum(s.sharpe_ratio, 3)}</strong></td>
          <td>${fmtNum(s.sortino_ratio, 2)}</td>
          <td>${fmtNum(s.information_ratio, 3)}</td>
          <td class="neg">${fmtPct(s.max_drawdown)}</td>
          <td>${fmtPct(s.avg_monthly_turnover, 1)}</td>
        </tr>`
      )
      .join("");
  } finally {
    btn.textContent = "Run 11-Strategy Benchmark";
    btn.disabled = false;
  }
}

/* -------------------- TAB 4: RISK, ATTRIBUTION & STRESS -------------------- */
function renderRiskAndAttribution(data) {
  const risk = data.attribution.risk_decomposition;
  const fattr = data.attribution.factor_attribution;
  const brinson = data.attribution.brinson_attribution;
  const stress = data.attribution.stress_tests;
  const m = data.metrics;

  const rkpis = [
    { label: "Total Risk (Ex-Ante)", val: fmtPct(risk.total_ann_vol), sub: `Sys: ${fmtPct(risk.systematic_risk_share, 1)} | Idio: ${fmtPct(risk.idiosyncratic_risk_share, 1)}`, cls: "accent" },
    { label: "Predicted Tracking Error", val: fmtPct(risk.predicted_tracking_error), sub: `Realized TE: ${fmtPct(m.tracking_error)}`, cls: "" },
    { label: "Monthly VaR / CVaR (95%)", val: `${fmtPct(m.var_95_monthly)} / ${fmtPct(m.cvar_95_monthly)}`, sub: `99% CVaR: ${fmtPct(m.cvar_99_monthly)}`, cls: "neg" },
    { label: "Factor Contribution", val: fmtSignedPct(fattr.total_factor_contribution), sub: `Idio Alpha: ${fmtSignedPct(fattr.idiosyncratic_alpha)}`, cls: fattr.total_factor_contribution >= 0 ? "pos" : "neg" },
    { label: "Brinson Selection", val: fmtSignedPct(brinson.selection_effect), sub: `Allocation: ${fmtSignedPct(brinson.allocation_effect)}`, cls: brinson.selection_effect >= 0 ? "pos" : "neg" },
  ];
  document.getElementById("risk-kpis").innerHTML = rkpis
    .map((k) => `<div class="kpi"><div class="kpi-label">${k.label}</div><div class="kpi-val ${k.cls}">${k.val}</div><div class="kpi-sub">${k.sub}</div></div>`)
    .join("");

  // Factor attribution bar chart
  destroyChart("factor-attr");
  const attrLabels = [...Object.keys(fattr.factor_contributions), "Idiosyncratic Alpha"];
  const attrVals = [...Object.values(fattr.factor_contributions), fattr.idiosyncratic_alpha];
  charts["factor-attr"] = new Chart(document.getElementById("chart-factor-attr"), {
    type: "bar",
    data: {
      labels: attrLabels,
      datasets: [
        {
          label: "Cumulative Active Return Contribution",
          data: attrVals,
          backgroundColor: attrVals.map((v) => (v >= 0 ? "rgba(34,197,94,0.75)" : "rgba(244,63,94,0.75)")),
          borderRadius: 6,
        },
      ],
    },
    options: baseChartOptions(true),
  });

  // Brinson sector chart
  destroyChart("brinson");
  const secs = Object.keys(brinson.by_sector);
  charts["brinson"] = new Chart(document.getElementById("chart-brinson"), {
    type: "bar",
    data: {
      labels: secs.map((s) => s.slice(0, 10)),
      datasets: [
        { label: "Allocation", data: secs.map((s) => brinson.by_sector[s].allocation), backgroundColor: "#38bdf8cc", borderRadius: 4 },
        { label: "Selection", data: secs.map((s) => brinson.by_sector[s].selection), backgroundColor: "#a855f7cc", borderRadius: 4 },
      ],
    },
    options: baseChartOptions(true),
  });

  // Stress table
  document.querySelector("#table-stress tbody").innerHTML = stress.scenarios
    .map(
      (sc) => `
      <tr>
        <td><strong>${sc.name}</strong></td>
        <td>${sc.type}</td>
        <td class="${sc.market_shock >= 0 ? "pos" : "neg"}">${fmtSignedPct(sc.market_shock, 1)}</td>
        <td class="${sc.estimated_portfolio_return >= 0 ? "pos" : "neg"}"><strong>${fmtSignedPct(sc.estimated_portfolio_return, 1)}</strong></td>
        <td class="${sc.relative_vs_benchmark >= 0 ? "pos" : "neg"}">${fmtSignedPct(sc.relative_vs_benchmark, 1)}</td>
      </tr>`
    )
    .join("");

  const rev = stress.reverse_stress_test;
  const mc = stress.monte_carlo_tail;
  document.getElementById("tail-risk-box").innerHTML = `
    <div class="info-row"><span>Reverse Stress Target Loss</span><strong class="neg">${fmtPct(rev.target_loss, 1)}</strong></div>
    <div class="info-row"><span>Implied Market Shock to Trigger Target</span><strong class="neg">${fmtPct(rev.implied_market_shock, 1)}</strong></div>
    <div class="info-row"><span>Implied VIX Stress Level</span><strong>${rev.implied_vix_level}</strong></div>
    <div class="info-row"><span>Dominant Factor Vulnerability</span><strong class="accent">${rev.dominant_vulnerability}</strong></div>
    <div class="info-row"><span>Monte Carlo (${mc.simulations} sims, ${mc.distribution}) Median 1Y</span><strong class="pos">${fmtSignedPct(mc.median_1y_return, 1)}</strong></div>
    <div class="info-row"><span>Monte Carlo 5% Tail (VaR95 1Y) / CVaR95 1Y</span><strong class="neg">${fmtPct(mc.p05_1y_return, 1)} / ${fmtPct(mc.cvar_05_1y, 1)}</strong></div>
    <div class="info-row"><span>Probability of 1Y Loss &gt; 10%</span><strong>${fmtPct(mc.prob_loss_gt_10pct, 1)}</strong></div>
  `;
}

/* -------------------- TAB 5: SCREENER & CSV -------------------- */
async function runScreen() {
  const weights = {};
  document.querySelectorAll("#screener-sliders input[type='range']").forEach((inp) => {
    const v = Number(inp.value);
    if (v > 0) weights[inp.dataset.factor] = v;
  });
  const secSel = document.getElementById("screen-sector");
  const sectorFilter = secSel.value || null;

  const data = await api("/api/screen", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ factor_weights: weights, sector_filter: sectorFilter, top_n: 25 }),
  });

  if (secSel.options.length <= 1) {
    data.sectors.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = s;
      secSel.appendChild(opt);
    });
  }

  document.querySelector("#table-screener tbody").innerHTML = data.stocks
    .map(
      (st, idx) => `
      <tr>
        <td>${idx + 1}</td>
        <td><strong>${escapeHtml(st.ticker)}</strong></td>
        <td>${escapeHtml(st.name)}</td>
        <td>${escapeHtml(st.sector)}</td>
        <td class="accent"><strong>${fmtNum(st.composite_score, 2)}</strong></td>
        <td class="${st.garp_score >= 0 ? "pos" : "neg"}">${fmtNum(st.garp_score, 2)}</td>
        <td>${fmtPct(st.dupont.roe, 1)}</td>
        <td>${fmtPct(st.dupont.profit_margin, 1)}</td>
        <td>${fmtNum(st.dupont.asset_turnover, 2)}x</td>
        <td>$${fmtNum(st.market_cap_b, 1)}B</td>
      </tr>`
    )
    .join("");
}

async function uploadCsv() {
  const input = document.getElementById("csv-file-input");
  const status = document.getElementById("upload-status");
  if (!input.files || !input.files.length) {
    status.textContent = "Please choose a CSV file first.";
    return;
  }
  const form = new FormData();
  form.append("file", input.files[0]);
  status.textContent = "Uploading and parsing CSV...";
  try {
    const res = await api("/api/upload-csv", { method: "POST", body: form });
    status.textContent = `Loaded ${res.source} (${res.date_range[0]} – ${res.date_range[1]})`;
    document.getElementById("dataset-badge").textContent =
      `${res.source} | ${res.date_range[0]} – ${res.date_range[1]}`;
    await Promise.all([runBacktest(), loadFactorAnalytics(), runScreen()]);
  } catch (err) {
    status.textContent = `Upload error: ${err.message}`;
  }
}

window.addEventListener("DOMContentLoaded", init);
