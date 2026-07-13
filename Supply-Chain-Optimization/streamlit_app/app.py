"""
Supply Chain Optimization — Streamlit Dashboard
================================================
Multi-tab interactive dashboard that queries the FastAPI backend and
renders results with Plotly interactive charts.

Tabs
----
1. Overview          — System health, artefact status, KPI cards
2. Demand Forecast   — LSTM forecast curve vs actuals
3. Network Health    — Anomaly score distribution + GNN node risk heatmap
4. What-If Simulation— Scenario builder + KPI comparison + timeline
5. Inventory Advisor — RL/PPO reorder recommendation form

Run
---
    cd Supply-Chain-Optimization
    streamlit run streamlit_app/app.py
"""

import time
from typing import Any, Dict, List, Optional

import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title = "Supply Chain Intelligence Hub",
    page_icon  = "⛓️",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Inject custom CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ─── Google Font ─── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ─── Root palette ─── */
:root {
    --bg-primary:   #0d1117;
    --bg-card:      #161b22;
    --bg-card2:     #1c2333;
    --accent-cyan:  #00d4ff;
    --accent-purple:#7c5af0;
    --accent-green: #2dce89;
    --accent-orange:#ff6b35;
    --accent-red:   #ef4444;
    --text-primary: #e6edf3;
    --text-muted:   #8b949e;
    --border:       rgba(255,255,255,0.06);
}

/* ─── App background ─── */
.stApp {
    background: var(--bg-primary);
    color: var(--text-primary);
}

/* ─── Sidebar ─── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* ─── KPI metric cards ─── */
div[data-testid="metric-container"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.35);
    transition: transform 0.2s;
}
div[data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    border-color: var(--accent-cyan);
}

/* ─── Section headings ─── */
h1 { color: var(--accent-cyan) !important; }
h2, h3 { color: var(--text-primary) !important; }

/* ─── Tab styling ─── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card);
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: var(--text-muted);
    border-radius: 8px;
    font-weight: 500;
    padding: 8px 18px;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, var(--accent-purple), var(--accent-cyan));
    color: white !important;
}

/* ─── Buttons ─── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent-purple) 0%, var(--accent-cyan) 100%);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 10px 24px;
    transition: opacity 0.2s, transform 0.1s;
}
.stButton > button:hover { opacity: 0.88; transform: translateY(-1px); }

/* ─── Input widgets ─── */
.stTextInput input, .stNumberInput input, .stSelectbox select,
.stTextArea textarea {
    background: var(--bg-card2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
}

/* ─── Plotly chart wrapper ─── */
.stPlotlyChart { border-radius: 12px; overflow: hidden; }

/* ─── Status badge helpers ─── */
.badge-ok   { color: var(--accent-green);  font-weight: 600; }
.badge-miss { color: var(--accent-red);    font-weight: 600; }
.badge-warn { color: var(--accent-orange); font-weight: 600; }

/* ─── Hero banner ─── */
.hero {
    background: linear-gradient(135deg, #0d1117 0%, #1a1040 50%, #0d1117 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -50%;  left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle at 30% 40%,
        rgba(124,90,240,0.12) 0%, transparent 60%),
        radial-gradient(circle at 70% 60%,
        rgba(0,212,255,0.10) 0%, transparent 60%);
    pointer-events: none;
}
.hero h1 { font-size: 2rem; margin: 0; }
.hero p  { color: var(--text-muted); margin-top: 8px; font-size: 1rem; }

/* ─── Card container ─── */
.info-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Constants & helpers
# ─────────────────────────────────────────────────────────────────────────────

PLOTLY_THEME = "plotly_dark"
CHART_BG     = "rgba(0,0,0,0)"


def _plotly_layout(fig: go.Figure, title: str = "", height: int = 400) -> go.Figure:
    """Apply consistent dark layout to all Plotly figures."""
    fig.update_layout(
        title          = dict(text=title, font=dict(size=16, color="#e6edf3")),
        template       = PLOTLY_THEME,
        paper_bgcolor  = CHART_BG,
        plot_bgcolor   = CHART_BG,
        height         = height,
        margin         = dict(l=20, r=20, t=50, b=30),
        font           = dict(family="Inter", color="#8b949e"),
        legend         = dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)"),
    )
    return fig


def _gradient_color(val: float, low: float = 0.0, high: float = 1.0) -> str:
    """Map a normalised value to a green→red hex colour."""
    t     = max(0.0, min(1.0, (val - low) / max(high - low, 1e-8)))
    r     = int(239 * t + 45 * (1 - t))
    g     = int(68  * t + 212 * (1 - t))
    b     = int(68  * t + 137 * (1 - t))
    return f"rgb({r},{g},{b})"


# ─────────────────────────────────────────────────────────────────────────────
# API Client
# ─────────────────────────────────────────────────────────────────────────────

def _api(
    method:   str,
    endpoint: str,
    base_url: str,
    payload:  Optional[Dict] = None,
    timeout:  int            = 120,
) -> Optional[Dict]:
    """Generic API call with structured error handling."""
    url = f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"
    try:
        if method.upper() == "GET":
            resp = requests.get(url, timeout=timeout)
        else:
            resp = requests.post(url, json=payload, timeout=timeout)

        if resp.status_code == 200:
            return resp.json()
        else:
            err = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            st.error(
                f"**API Error {resp.status_code}** at `{endpoint}`\n\n"
                f"{err.get('detail', resp.text[:300])}"
            )
            return None
    except requests.exceptions.ConnectionError:
        st.error(
            f"**Cannot reach API** at `{url}`.\n\n"
            "Make sure the FastAPI server is running:\n"
            "```\nuvicorn api.main:app --port 8000\n```"
        )
        return None
    except requests.exceptions.Timeout:
        st.error(f"**Request timed out** at `{endpoint}` (>{timeout}s).")
        return None
    except Exception as exc:
        st.error(f"**Unexpected error**: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    API_URL = st.text_input(
        "FastAPI Base URL",
        value="http://localhost:8000",
        help="URL of the running FastAPI backend",
    )
    st.divider()

    # Health ping
    if st.button("🔌 Check Connection", use_container_width=True):
        data = _api("GET", "/health", API_URL, timeout=5)
        if data:
            st.success(f"Connected ✓  v{data.get('version', '?')}")

    st.divider()
    st.markdown("### 📋 Quick Links")
    st.markdown(f"[API Docs]({API_URL}/docs)  ·  [ReDoc]({API_URL}/redoc)")
    st.divider()
    st.markdown(
        "<div style='color:#8b949e;font-size:0.78rem;'>"
        "Multi-Agent Supply Chain<br>Optimization System v1.0"
        "</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Hero Banner
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero">
  <h1>⛓️ Supply Chain Intelligence Hub</h1>
  <p>
    Multi-Agent AI platform integrating LSTM Demand Forecasting ·
    IsolationForest Anomaly Detection · Graph Neural Network Risk Analysis ·
    PPO Inventory Optimization · SimPy What-If Simulation
  </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────

TAB_OVERVIEW, TAB_FORECAST, TAB_NETWORK, TAB_SIM, TAB_INV = st.tabs([
    "🏠 Overview",
    "📈 Demand Forecast",
    "🕸️ Network Health",
    "🔬 What-If Simulation",
    "📦 Inventory Advisor",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════

with TAB_OVERVIEW:
    st.markdown("### 🗂️ System Status & Artefact Readiness")

    col_refresh, _ = st.columns([1, 5])
    with col_refresh:
        refresh = st.button("🔄 Refresh Status", use_container_width=True)

    status_data = _api("GET", "/artifacts/status", API_URL)

    if status_data:
        total_exp = status_data.get("total_expected", 0)
        total_pres = status_data.get("total_present", 0)
        readiness  = status_data.get("readiness_pct", 0)

        # KPI cards row
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📁 Total Artefacts",   total_exp)
        c2.metric("✅ Present",            total_pres)
        c3.metric("❌ Missing",            total_exp - total_pres)
        c4.metric("🎯 Pipeline Readiness", f"{readiness:.0f}%")

        # Readiness progress bar
        st.progress(int(readiness), text=f"Pipeline {readiness:.0f}% complete")

        # Artefact table
        st.markdown("#### Artefact File Status")
        rows = []
        for fname, info in status_data.get("artefacts", {}).items():
            ok    = info.get("exists", False)
            sz    = f"{info.get('size_kb', 0):.1f} KB" if ok else "—"
            rows.append({
                "File":    fname,
                "Status":  "✅ Present" if ok else "❌ Missing",
                "Size":    sz,
            })

        import pandas as pd
        df_status = pd.DataFrame(rows)
        st.dataframe(
            df_status.style.applymap(
                lambda v: "color: #2dce89" if "Present" in str(v) else (
                    "color: #ef4444" if "Missing" in str(v) else ""
                ),
                subset=["Status"],
            ),
            use_container_width=True,
            hide_index=True,
        )

    # All metrics
    st.markdown("---")
    st.markdown("### 📊 Aggregated Model Metrics")
    metrics_all = _api("GET", "/metrics/all", API_URL)
    if metrics_all:
        for stage, data in metrics_all.items():
            if data.get("status") == "not_available":
                continue
            with st.expander(f"**{stage.upper()}** metrics", expanded=False):
                if "error" in data:
                    st.warning(f"Error loading: {data['error']}")
                else:
                    # Show scalar values as metrics
                    scalars = {k: v for k, v in data.items() if isinstance(v, (int, float))}
                    if scalars:
                        cols = st.columns(min(len(scalars), 4))
                        for i, (k, v) in enumerate(list(scalars.items())[:8]):
                            cols[i % 4].metric(k.replace("_", " ").title(), f"{v:.4f}" if isinstance(v, float) else v)
                    # Show dict values
                    dicts = {k: v for k, v in data.items() if isinstance(v, dict)}
                    for k, v in dicts.items():
                        st.json(v, expanded=False)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — DEMAND FORECAST
# ═══════════════════════════════════════════════════════════════════════════════

with TAB_FORECAST:
    st.markdown("### 📈 LSTM Demand Forecasting")
    st.caption("Micro-LSTM trained on daily order quantity aggregations from the DataCo dataset.")

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 1])
    with col_ctrl1:
        n_steps = st.slider("Forecast horizon (steps)", 7, 180, 60, 7)
    with col_ctrl2:
        show_actuals = st.checkbox("Overlay actuals", value=True)
    with col_ctrl3:
        st.markdown("<br>", unsafe_allow_html=True)
        run_forecast = st.button("▶ Run Forecast", use_container_width=True)

    if run_forecast or "forecast_data" not in st.session_state:
        with st.spinner("Querying demand forecast..."):
            data = _api("POST", "/forecast", API_URL,
                        payload={"n_steps": n_steps, "use_actuals": show_actuals})
            if data:
                st.session_state["forecast_data"] = data

    if "forecast_data" in st.session_state:
        fd = st.session_state["forecast_data"]
        steps    = fd.get("steps", [])
        forecast = fd.get("forecast", [])
        actuals  = fd.get("actuals") or []

        # ── Main forecast chart ───────────────────────────────────────────
        fig = go.Figure()

        if actuals and show_actuals:
            fig.add_trace(go.Scatter(
                x=steps, y=actuals,
                name="Actuals",
                line=dict(color="#8b949e", width=1.5, dash="dot"),
                mode="lines",
            ))

        fig.add_trace(go.Scatter(
            x=steps, y=forecast,
            name="LSTM Forecast",
            line=dict(color="#00d4ff", width=2.5),
            mode="lines",
            fill="tonexty" if (actuals and show_actuals) else None,
            fillcolor="rgba(0,212,255,0.06)",
        ))

        # Confidence band (±10% synthetic)
        upper = [v * 1.10 for v in forecast]
        lower = [v * 0.90 for v in forecast]
        fig.add_trace(go.Scatter(
            x=steps + steps[::-1],
            y=upper + lower[::-1],
            fill="toself",
            fillcolor="rgba(0,212,255,0.08)",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=True,
            name="±10% Band",
        ))

        _plotly_layout(fig, "Demand Forecast — Order Quantity", height=420)
        fig.update_xaxes(title_text="Step", gridcolor="rgba(255,255,255,0.05)")
        fig.update_yaxes(title_text="Quantity", gridcolor="rgba(255,255,255,0.05)")
        st.plotly_chart(fig, use_container_width=True)

        # ── KPI Row ───────────────────────────────────────────────────────
        if forecast:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mean Forecast",  f"{sum(forecast)/len(forecast):.1f}")
            c2.metric("Peak Forecast",  f"{max(forecast):.1f}")
            c3.metric("Min Forecast",   f"{min(forecast):.1f}")
            c4.metric("Steps Returned", len(steps))

        # ── Histogram ──────────────────────────────────────────────────────
        col_h1, col_h2 = st.columns(2)
        with col_h1:
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=forecast, nbinsx=20,
                name="Forecast Distribution",
                marker_color="#00d4ff",
                opacity=0.8,
            ))
            _plotly_layout(fig_hist, "Forecast Value Distribution", height=280)
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_h2:
            if actuals and show_actuals:
                fig_scatter = go.Figure()
                n = min(len(forecast), len(actuals))
                fig_scatter.add_trace(go.Scatter(
                    x=actuals[:n], y=forecast[:n],
                    mode="markers",
                    marker=dict(color="#7c5af0", size=5, opacity=0.7),
                    name="Forecast vs Actual",
                ))
                # Identity line
                mn = min(min(actuals[:n]), min(forecast[:n]))
                mx = max(max(actuals[:n]), max(forecast[:n]))
                fig_scatter.add_trace(go.Scatter(
                    x=[mn, mx], y=[mn, mx],
                    mode="lines",
                    line=dict(color="#8b949e", dash="dash"),
                    name="Perfect Fit",
                ))
                _plotly_layout(fig_scatter, "Forecast vs Actuals Scatter", height=280)
                st.plotly_chart(fig_scatter, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — NETWORK HEALTH
# ═══════════════════════════════════════════════════════════════════════════════

with TAB_NETWORK:
    st.markdown("### 🕸️ Network Health — Anomaly Detection & GNN Risk")

    col_a, col_b = st.columns([1, 1])

    # ── Anomaly Detection ──────────────────────────────────────────────────
    with col_a:
        st.markdown("#### 🚨 Shipping Anomaly Detector (IsolationForest)")
        top_n = st.slider("Top-N anomalies to inspect", 5, 100, 20, key="anom_topn")
        threshold = st.number_input("Custom score threshold (blank = auto)",
                                    value=0.0, format="%.4f", key="anom_thresh")

        if st.button("▶ Detect Anomalies", use_container_width=True, key="btn_anom"):
            payload = {"top_n": top_n, "threshold": threshold if threshold != 0.0 else None}
            with st.spinner("Running anomaly detection..."):
                anom = _api("POST", "/detect_anomaly", API_URL, payload=payload)
                if anom:
                    st.session_state["anom_data"] = anom

        if "anom_data" in st.session_state:
            ad = st.session_state["anom_data"]

            # KPI cards
            ca1, ca2, ca3 = st.columns(3)
            ca1.metric("Total Samples",   ad.get("total_samples", "—"))
            ca2.metric("Anomalies Found", ad.get("n_anomalies", "—"))
            ca3.metric("Anomaly Rate",    f"{ad.get('anomaly_rate_pct', 0):.2f}%")

            # Score distribution bar chart
            ss = ad.get("score_stats", {})
            stat_keys   = ["min", "p25", "mean", "p75", "max"]
            stat_vals   = [ss.get(k, 0) for k in stat_keys]
            colours      = ["#ef4444", "#ff6b35", "#00d4ff", "#2dce89", "#2dce89"]
            fig_stat = go.Figure(go.Bar(
                x=stat_keys, y=stat_vals,
                marker_color=colours,
                text=[f"{v:.4f}" for v in stat_vals],
                textposition="outside",
            ))
            _plotly_layout(fig_stat, "Anomaly Score Distribution (decision_function)", height=280)
            st.plotly_chart(fig_stat, use_container_width=True)

            # Top anomaly scores
            top_scores = ad.get("top_anomaly_scores", [])
            top_idx    = ad.get("top_anomaly_indices", [])
            if top_scores:
                fig_top = go.Figure(go.Bar(
                    x=[f"#{i}" for i in top_idx],
                    y=top_scores,
                    marker=dict(
                        color=top_scores,
                        colorscale=[[0, "#ef4444"], [1, "#ff6b35"]],
                        showscale=False,
                    ),
                ))
                _plotly_layout(fig_top, f"Top-{len(top_scores)} Most Anomalous Samples", height=250)
                fig_top.update_yaxes(title_text="Anomaly Score (lower = more anomalous)")
                st.plotly_chart(fig_top, use_container_width=True)

    # ── GNN Network Risk ──────────────────────────────────────────────────
    with col_b:
        st.markdown("#### 🧠 GNN Supply Network Risk (SupplyChainGCN)")

        if st.button("▶ Load Network Health", use_container_width=True, key="btn_gnn"):
            with st.spinner("Querying GNN node risk scores..."):
                gnn = _api("GET", "/network_health", API_URL)
                if gnn:
                    st.session_state["gnn_data"] = gnn

        if "gnn_data" in st.session_state:
            gd = st.session_state["gnn_data"]

            # KPI cards
            cg1, cg2, cg3, cg4 = st.columns(4)
            cg1.metric("Nodes",       gd.get("n_nodes",           "—"))
            cg2.metric("Edges",       gd.get("n_edges",           "—"))
            cg3.metric("High Risk",   gd.get("n_high_risk_nodes", "—"))
            cg4.metric("GCN Acc",     f"{gd.get('test_accuracy', 0):.2%}")

            # Model metrics bar
            metrics_bar = {
                "Accuracy":  gd.get("test_accuracy",  0),
                "F1 Score":  gd.get("test_f1",        0),
                "Precision": gd.get("test_precision", 0),
                "Recall":    gd.get("test_recall",    0),
            }
            fig_gcn = go.Figure(go.Bar(
                x=list(metrics_bar.keys()),
                y=list(metrics_bar.values()),
                marker=dict(
                    color=list(metrics_bar.values()),
                    colorscale=[[0, "#ef4444"], [0.5, "#ff6b35"], [1, "#2dce89"]],
                    showscale=False,
                ),
                text=[f"{v:.3f}" for v in metrics_bar.values()],
                textposition="outside",
            ))
            _plotly_layout(fig_gcn, "GCN Classification Metrics", height=260)
            fig_gcn.update_yaxes(range=[0, 1.1])
            st.plotly_chart(fig_gcn, use_container_width=True)

            # Risk node table & chart
            top_nodes = gd.get("top_risk_nodes", [])
            if top_nodes:
                names   = [n.get("node", f"Node {i}")  for i, n in enumerate(top_nodes)]
                r_probs = [n.get("risk_prob", 0)        for n in top_nodes]
                labels  = ["HIGH" if n.get("label") == 1 else "LOW" for n in top_nodes]
                colours = ["#ef4444" if l == "HIGH" else "#2dce89" for l in labels]

                fig_nodes = go.Figure(go.Bar(
                    x=r_probs,
                    y=names,
                    orientation="h",
                    marker_color=colours,
                    text=[f"{p:.3f}" for p in r_probs],
                    textposition="inside",
                ))
                _plotly_layout(fig_nodes, "Node Risk Probability (P=High Risk)", height=350)
                fig_nodes.update_xaxes(range=[0, 1.05], title_text="Risk Probability")
                st.plotly_chart(fig_nodes, use_container_width=True)

    # ── Network stats combined ─────────────────────────────────────────────
    if "gnn_data" in st.session_state:
        gd = st.session_state["gnn_data"]
        st.markdown("#### 🌍 Supply Network Composition")
        sizes  = [gd.get("n_markets", 1), gd.get("n_regions", 1), gd.get("n_segments", 1)]
        labels = ["Markets", "Regions", "Customer Segments"]
        colours = ["#7c5af0", "#00d4ff", "#2dce89"]
        fig_pie = go.Figure(go.Pie(
            labels=labels,
            values=sizes,
            hole=0.55,
            marker=dict(colors=colours, line=dict(color="#0d1117", width=2)),
            textinfo="label+percent",
        ))
        _plotly_layout(fig_pie, "Graph Node Type Distribution", height=320)
        st.plotly_chart(fig_pie, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — WHAT-IF SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════

with TAB_SIM:
    st.markdown("### 🔬 What-If Scenario Simulation Engine")
    st.caption(
        "SimPy discrete-event simulation integrated with GNN risk analysis and PPO policy recommendations."
    )

    col_form, col_results = st.columns([1, 2])

    with col_form:
        st.markdown("#### 📝 Scenario Builder")

        scenario_type = st.selectbox(
            "Scenario Type",
            options=[
                "Natural Language (type below)",
                "Supplier Delay",
                "Demand Surge",
                "Warehouse Capacity Reduction",
                "Shipping Disruption",
            ],
            key="sim_type",
        )

        if scenario_type == "Natural Language (type below)":
            scenario_text = st.text_area(
                "Describe your scenario",
                value="Supplier delayed by 2 weeks",
                height=80,
                key="sim_nl",
            )
            scenario_payload: Any = scenario_text

        elif scenario_type == "Supplier Delay":
            delay = st.slider("Delay (days)", 1, 60, 14, key="sim_delay")
            nodes = st.text_input("Affected Nodes (comma-sep, optional)", key="sim_nodes_delay")
            scenario_payload = {
                "type": "supplier_delay",
                "delay_days": delay,
                "affected_nodes": [n.strip() for n in nodes.split(",") if n.strip()] or None,
            }

        elif scenario_type == "Demand Surge":
            surge = st.slider("Demand surge (%)", 5, 100, 30, key="sim_surge")
            scenario_payload = {"type": "demand_surge", "surge_pct": surge}

        elif scenario_type == "Warehouse Capacity Reduction":
            red = st.slider("Capacity reduction (%)", 5, 80, 40, key="sim_cap")
            scenario_payload = {"type": "warehouse_capacity_reduction", "reduction_pct": red}

        else:
            extra = st.slider("Extra shipping days", 1, 30, 7, key="sim_ship")
            scenario_payload = {"type": "shipping_disruption", "extra_days": extra}

        sim_dur = st.slider("Simulation horizon (days)", 30, 365, 90, key="sim_dur")

        run_sim = st.button("▶ Run Simulation", use_container_width=True, key="btn_sim")

    with col_results:
        if run_sim:
            with st.spinner("Running SimPy simulation + GNN + RL analysis..."):
                sim_data = _api(
                    "POST", "/simulate_disruption", API_URL,
                    payload={"scenario": scenario_payload, "sim_duration": sim_dur},
                )
                if sim_data:
                    st.session_state["sim_data"] = sim_data

        if "sim_data" in st.session_state:
            sd = st.session_state["sim_data"]

            st.markdown(f"#### Results — `{sd.get('scenario_type', '').replace('_', ' ').title()}`")
            st.caption(f"Wall-clock time: {sd.get('wall_time_s', 0):.2f}s")

            # KPI comparison cards
            kpis   = sd.get("kpis",          {})
            bkpis  = sd.get("baseline_kpis", {})
            deltas = sd.get("delta_kpis",    {})

            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Service Level",
                f"{kpis.get('service_level', 0):.1%}",
                delta=f"{deltas.get('service_level_delta_pct', 0):+.1f}%",
                delta_color="normal",
            )
            c2.metric(
                "Stockout Rate",
                f"{kpis.get('stockout_rate', 0):.1%}",
                delta=f"{deltas.get('stockout_rate_delta_pct', 0):+.1f}%",
                delta_color="inverse",
            )
            c3.metric(
                "Disruption Cost",
                f"${deltas.get('estimated_disruption_cost', 0):,.0f}",
            )
            c4.metric(
                "Extra Stockouts",
                f"{deltas.get('additional_stockout_units', 0):.0f} units",
            )

            # Scenario vs Baseline comparison chart
            kpi_keys    = ["service_level", "stockout_rate", "total_fulfilled", "n_reorders"]
            kpi_labels  = ["Service Level", "Stockout Rate", "Units Fulfilled", "Reorders"]
            base_vals   = [bkpis.get(k, 0) for k in kpi_keys]
            scen_vals   = [kpis.get(k, 0)  for k in kpi_keys]

            fig_comp = go.Figure()
            fig_comp.add_trace(go.Bar(
                name="Baseline", x=kpi_labels, y=base_vals,
                marker_color="#2dce89", opacity=0.85,
            ))
            fig_comp.add_trace(go.Bar(
                name="Scenario", x=kpi_labels, y=scen_vals,
                marker_color="#ef4444", opacity=0.85,
            ))
            fig_comp.update_layout(barmode="group")
            _plotly_layout(fig_comp, "Scenario vs Baseline KPI Comparison", height=320)
            st.plotly_chart(fig_comp, use_container_width=True)

            # GNN + RL side by side
            cg, cr = st.columns(2)
            with cg:
                gi = sd.get("gnn_impact", {})
                st.markdown("**GNN Network Impact**")
                st.metric("High-Risk Nodes", gi.get("high_risk_count", "N/A"))
                st.metric("Mean Risk Score",  f"{gi.get('mean_risk_prob', 0):.4f}")
                st.metric("Affected Avg Risk", f"{gi.get('affected_avg_risk', 0):.4f}")
                nodes_scored = gi.get("n_nodes_scored", "—")
                st.caption(f"Nodes scored: {nodes_scored}  |  GNN: {'✅' if gi.get('gnn_available') else '⚠️ unavailable'}")

            with cr:
                rl = sd.get("rl_recommendation", {})
                st.markdown("**RL Reorder Recommendation**")
                should_r = rl.get("should_reorder", False)
                st.metric(
                    "Decision",
                    "🔴 REORDER NOW" if should_r else "🟢 HOLD STOCK",
                )
                st.metric("Recommended Qty", f"{rl.get('recommended_qty', 0):.1f} units")
                st.caption(f"RL: {'✅ PPO policy' if rl.get('rl_available') else '⚠️ unavailable'}")

            # Delta waterfall
            st.markdown("#### 📉 Impact Breakdown")
            delta_items = {
                "Service Level Δ (%)":     deltas.get("service_level_delta_pct", 0),
                "Stockout Rate Δ (%)":      deltas.get("stockout_rate_delta_pct", 0),
                "Add. Stockout Units":      deltas.get("additional_stockout_units", 0),
                "Extra Reorders":           deltas.get("reorder_delta", 0),
                "Est. Disruption Cost ($)": deltas.get("estimated_disruption_cost", 0),
            }
            fig_delta = go.Figure(go.Bar(
                x=list(delta_items.values()),
                y=list(delta_items.keys()),
                orientation="h",
                marker_color=[
                    "#2dce89" if v >= 0 else "#ef4444"
                    for v in delta_items.values()
                ],
                text=[f"{v:+.2f}" for v in delta_items.values()],
                textposition="outside",
            ))
            _plotly_layout(fig_delta, "Delta KPIs (Scenario − Baseline)", height=270)
            st.plotly_chart(fig_delta, use_container_width=True)

            st.info(
                f"**Timeline events captured:** {sd.get('timeline_events', 0)} "
                f"(see `artifacts/simulation_timeline.json` for full log)"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — INVENTORY ADVISOR
# ═══════════════════════════════════════════════════════════════════════════════

with TAB_INV:
    st.markdown("### 📦 PPO Inventory Optimization Advisor")
    st.caption(
        "Query the trained PPO reinforcement learning policy for a reorder recommendation "
        "given current supply-chain state."
    )

    col_inputs, col_out = st.columns([1, 1])

    with col_inputs:
        st.markdown("#### 📥 Current State")

        curr_inv    = st.slider("Current Inventory (units)", 0, 500, 150, key="inv_curr")
        demand_fc   = st.slider("Demand Forecast (next step)", 0.0, 200.0, 25.0, 0.5, key="inv_dem")
        anomaly_sig = st.slider("Anomaly Signal [0 = normal, 1 = high risk]", 0.0, 1.0, 0.1, 0.01, key="inv_anom")
        days_since  = st.slider("Days Since Last Reorder", 0.0, 30.0, 7.0, 0.5, key="inv_days")
        in_transit  = st.slider("In-Transit Units", 0.0, 200.0, 0.0, 5.0, key="inv_transit")
        max_inv     = st.number_input("Warehouse Capacity", value=500.0, step=50.0, key="inv_maxcap")
        max_ord     = st.number_input("Max Order Quantity",  value=200.0, step=25.0, key="inv_maxord")

        run_opt = st.button("▶ Get Reorder Recommendation", use_container_width=True, key="btn_opt")

    with col_out:
        st.markdown("#### 🤖 PPO Recommendation")

        # State gauge charts
        fig_gauges = go.Figure()
        gauges = [
            ("Inventory", curr_inv / max(max_inv, 1), "#00d4ff"),
            ("Anomaly",   anomaly_sig,                 "#ef4444"),
            ("In-Transit", in_transit / max(max_inv, 1), "#ff6b35"),
        ]
        for i, (name, val, colour) in enumerate(gauges):
            fig_gauges.add_trace(go.Indicator(
                mode   = "gauge+number",
                value  = round(val * 100, 1),
                title  = dict(text=name, font=dict(size=13)),
                number = dict(suffix="%"),
                gauge  = dict(
                    axis    = dict(range=[0, 100], tickcolor="#8b949e"),
                    bar     = dict(color=colour),
                    bgcolor = "rgba(255,255,255,0.04)",
                    bordercolor = "rgba(255,255,255,0.08)",
                    steps   = [
                        dict(range=[0,   30], color="rgba(45,206,137,0.15)"),
                        dict(range=[30,  70], color="rgba(255,107,53,0.10)"),
                        dict(range=[70, 100], color="rgba(239,68,68,0.15)"),
                    ],
                ),
                domain = dict(
                    x=[i / 3, (i + 1) / 3 - 0.02],
                    y=[0, 1],
                ),
            ))

        fig_gauges.update_layout(
            template      = PLOTLY_THEME,
            paper_bgcolor = CHART_BG,
            plot_bgcolor  = CHART_BG,
            height        = 200,
            margin        = dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_gauges, use_container_width=True)

        if run_opt:
            payload = {
                "current_inventory":  curr_inv,
                "demand_forecast":    demand_fc,
                "anomaly_signal":     anomaly_sig,
                "days_since_reorder": days_since,
                "in_transit":         in_transit,
                "max_inventory":      max_inv,
                "max_order_qty":      max_ord,
            }
            with st.spinner("Querying PPO policy..."):
                opt = _api("POST", "/optimize_inventory", API_URL, payload=payload)
                if opt:
                    st.session_state["opt_data"] = opt

        if "opt_data" in st.session_state:
            od = st.session_state["opt_data"]

            should_r = od.get("should_reorder", False)
            qty      = od.get("recommended_qty", 0)

            # Decision banner
            if should_r:
                st.markdown(
                    f"""
                    <div style='background:linear-gradient(135deg,rgba(239,68,68,0.15),rgba(255,107,53,0.10));
                    border:1px solid rgba(239,68,68,0.4);border-radius:12px;padding:20px;text-align:center;'>
                    <div style='font-size:2rem;'>🔴</div>
                    <div style='font-size:1.4rem;font-weight:700;color:#ef4444;'>REORDER RECOMMENDED</div>
                    <div style='font-size:2rem;font-weight:700;color:#fff;margin-top:8px;'>{qty:.1f} units</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div style='background:linear-gradient(135deg,rgba(45,206,137,0.15),rgba(0,212,255,0.10));
                    border:1px solid rgba(45,206,137,0.4);border-radius:12px;padding:20px;text-align:center;'>
                    <div style='font-size:2rem;'>🟢</div>
                    <div style='font-size:1.4rem;font-weight:700;color:#2dce89;'>HOLD STOCK — NO REORDER</div>
                    <div style='font-size:1rem;color:#8b949e;margin-top:8px;'>Inventory levels adequate</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)

            # Details
            co1, co2 = st.columns(2)
            co1.metric("Recommended Qty", f"{qty:.1f} units")
            co2.metric("RL Policy", "✅ PPO" if od.get("rl_available") else "⚠️ Rule-Based")

            if od.get("qty_bin") is not None:
                st.progress(
                    int(od["qty_bin"] / 9 * 100),
                    text=f"Order quantity bin: {od['qty_bin']}/9",
                )

            with st.expander("💬 Reasoning"):
                st.info(od.get("reasoning", "No reasoning available."))

            # Inventory waterfall visualisation
            st.markdown("#### 📊 Projected Inventory (After Reorder)")
            projected_after = curr_inv + qty - demand_fc
            waterfall_labels = ["Current", "Demand", "Order",   "After Order"]
            waterfall_vals   = [curr_inv,  -demand_fc, qty,      projected_after]
            wf_colours       = ["#00d4ff",  "#ef4444", "#2dce89", "#7c5af0"]

            fig_wf = go.Figure(go.Bar(
                x=waterfall_labels,
                y=waterfall_vals,
                marker_color=wf_colours,
                text=[f"{v:+.1f}" for v in waterfall_vals],
                textposition="outside",
            ))
            _plotly_layout(fig_wf, "Inventory Position Waterfall", height=280)
            fig_wf.add_hline(
                y=max_inv * 0.20,
                line_dash="dash",
                line_color="#ff6b35",
                annotation_text="Reorder Point (20%)",
            )
            st.plotly_chart(fig_wf, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div style='text-align:center;color:#8b949e;padding:24px;font-size:0.8rem;margin-top:32px;
border-top:1px solid rgba(255,255,255,0.06);'>
  Multi-Agent Supply Chain Optimization System &nbsp;|&nbsp;
  LSTM · IsolationForest · GCN · PPO · SimPy &nbsp;|&nbsp;
  Built with FastAPI + Streamlit + Plotly
</div>
""", unsafe_allow_html=True)
