"""DRISHTI AI — Industrial Disruption Early-Warning & Decision-Support Dashboard."""

from __future__ import annotations

import html
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import (
    DATA_DIR,
    FEATURES,
    MACHINE_IDS,
    RUNTIME_DATA_DIR,
    SCENARIOS,
)
from src.model import train_or_load_model
from src.risk_engine import detect_failure_modes, explain, recommend, score_factory
from src.simulator import build_demo_history, build_factory, simulate_rescue
from src.storage import append_csv_record, read_csv_history

st.set_page_config(
    page_title="Drishti AI | Industrial Risk Intelligence",
    page_icon="🏭",
    layout="wide",
)

DATA_DIR.mkdir(exist_ok=True)
RUNTIME_DATA_DIR.mkdir(exist_ok=True)

st.markdown(
    """
<style>
.block-container {padding-top: 2.4rem; padding-bottom: 2.5rem; max-width: 1500px;}
header[data-testid="stHeader"] {background: transparent;}
.stApp {background-color:#f4f7fb;background-image:linear-gradient(rgba(16,42,67,.045) 1px,transparent 1px),linear-gradient(90deg,rgba(16,42,67,.045) 1px,transparent 1px),linear-gradient(135deg,#f7f9fc 0%,#eef3f8 55%,#f8fafc 100%);background-size:28px 28px,28px 28px,100% 100%;}
div[data-testid="stMetric"] {background:#ffffff;border:1px solid #dbe4ef;padding:16px 18px;border-radius:18px;box-shadow:0 6px 18px rgba(15,23,42,.06);}
div[data-testid="stMetricValue"] {font-size:1.85rem;font-weight:800;color:#102a43;}
.commandbar {box-sizing:border-box;width:100%;overflow:hidden;background:linear-gradient(110deg,#102a43,#1d4966);padding:22px 26px;border-radius:16px;color:white;margin:12px 2px 20px 2px;box-shadow:0 10px 28px rgba(16,42,67,.18);}
.commandbar small {color:#cbd9e6;letter-spacing:.08em;text-transform:uppercase;}
.machine-card {background:#fff;border:1px solid #dce4ec;border-radius:14px;padding:12px 10px;text-align:center;min-height:92px;box-shadow:0 3px 10px rgba(15,23,42,.04);}
.machine-card b {font-size:1.05rem;color:#172b4d;}
.machine-card span {font-size:.83rem;color:#526477;}
.section-kicker {color:#334155;font-size:.86rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase;border-bottom:2px solid #cbd5e1;padding-bottom:6px;margin:20px 0 12px 0;}
.timeline {border-left:3px solid #cbd5e1;margin:8px 0 8px 8px;padding:2px 0 2px 18px;}
.timeline-item {position:relative;margin:0 0 14px 0;color:#334155;}
.timeline-item:before {content:'';position:absolute;left:-25px;top:5px;width:11px;height:11px;border-radius:50%;background:#0f766e;border:2px solid white;box-shadow:0 0 0 2px #99f6e4;}
.best-plan {background:#ecfdf5;border:1px solid #86efac;border-radius:14px;padding:14px 16px;margin-bottom:10px;}
.small-note {color:#64748b;font-size:.85rem;}
.hint-pill {background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;padding:8px 12px;margin:6px 0;color:#1e3a8a;font-size:.9rem;}
section[data-testid="stSidebar"] {background:linear-gradient(180deg,#e3edf7 0%,#f4f7fb 55%,#ffffff 100%);border-right:2px solid #c3d2e3;}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {color:#102a43;}
section[data-testid="stSidebar"] label {color:#1d4966;font-weight:700;}
section[data-testid="stSidebar"] div[data-testid="stAlert"] p {font-size:.86rem;line-height:1.35;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading validated ML pipeline...")
def get_model_bundle(selection_metric: str = "F1"):
    return train_or_load_model(selection_metric=selection_metric)


# --------------------------- SESSION STATE ---------------------------
st.session_state.setdefault("target_machine", "M04")
st.session_state.setdefault("selected_machine", "M04")
st.session_state.setdefault("feedback_count", 0)
st.session_state.setdefault("last_rescue_context", None)

# --------------------------- SIDEBAR ---------------------------
with st.sidebar:
    st.header("Command controls")
    scenario = st.selectbox(
        "Disruption scenario",
        SCENARIOS,
        index=0,
        key="scenario_choice_interview",
    )
    loss_per_unit = st.number_input(
        "Loss per Unit (₹)",
        min_value=1,
        max_value=100000,
        value=250,
        step=50,
        help="Illustrative unit-margin loss assumption used to estimate financial exposure and ROI.",
    )
    selection_metric = st.selectbox(
        "Model selection metric",
        ["F1", "F2", "PR-AUC"],
        index=0,
        help="Validation-set metric used to choose among candidate classifiers. Use F2 to prioritize recall.",
    )

    st.divider()
    is_demo_showcase = scenario == "All risk categories (demo)"
    if st.button(
        "🎲 Randomize Disruption Machine",
        width="stretch",
        disabled=is_demo_showcase,
    ):
        choices = [m for m in MACHINE_IDS if m != st.session_state.target_machine]
        st.session_state.target_machine = str(np.random.choice(choices))
        st.session_state.selected_machine = st.session_state.target_machine
        st.session_state.last_rescue_context = None
        st.rerun()

    if is_demo_showcase:
        st.caption("Showcase mode pins fixed machines (M01/M02/M09/M04/M07) to show all risk bands.")
    else:
        st.caption(f"Injected disruption target: **{st.session_state.target_machine}**")

    st.divider()
    st.markdown("**Architecture highlights**")
    st.write("• Physics-informed AI4I features (ΔT, power, overstrain)")
    st.write("• 4-model validation comparison (incl. balanced HGB)")
    st.write("• Six-factor risk engine + ROI-aware rescue simulator")
    st.caption("Factory floor values and rescue costs are illustrative simulations.")

model, model_metrics = get_model_bundle(selection_metric)
cache_label = "Validated cache hit" if model_metrics.get("loaded_from_cache") else "Freshly trained & saved"
st.sidebar.success(f"Model: {model_metrics['selected_model_name']}")
st.sidebar.caption(
    f"{cache_label} · {selection_metric} = {model_metrics['best_validation_score']:.3f} (val) "
    f"· {model_metrics['test_size']:,} untouched test rows"
)

# --------------------------- SCORING ---------------------------
factory = build_factory(scenario, st.session_state.target_machine, loss_per_unit)
scored = score_factory(factory, model).sort_values("machine_id").reset_index(drop=True)

critical_count = int((scored["status"] == "Critical").sum())
at_risk_count = int((scored["risk_score"] >= 50).sum())
raw_efficiency = (scored["production_output"].sum() / scored["planned_output"].sum()) * 100.0
efficiency = float(max(0.0, raw_efficiency))
total_impact = int(scored["estimated_financial_impact"].sum())
plant_health = max(0.0, 100.0 - float(scored["risk_score"].mean()))

now = datetime.now()
shift_name = "Shift A" if 6 <= now.hour < 14 else ("Shift B" if 14 <= now.hour < 22 else "Shift C")

st.markdown(
    f"""
<div class="commandbar"><div style="display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap">
<div><small>Factory intelligence platform</small><div style="font-size:1.95rem;font-weight:800;letter-spacing:.04em">◈ DRISHTI AI</div><div style="color:#d7e5ef">See Trouble Before It Stops You.</div></div>
<div><small>Live plant health</small><div style="font-size:2rem;font-weight:800">{plant_health:.1f}%</div></div>
<div><small>Operations window</small><div style="font-size:1.1rem;font-weight:700">{html.escape(shift_name)} · {now.strftime('%d %b %Y')}</div><div style="color:#d7e5ef">{now.strftime('%I:%M:%S %p')}</div></div>
<div><small>Active ML model</small><div style="font-size:1rem;font-weight:700">{html.escape(model_metrics['selected_model_name'])}</div><div style="color:#d7e5ef">Decision threshold: {model_metrics['active_threshold']:.2f}</div></div>
</div></div>
""",
    unsafe_allow_html=True,
)

# --------------------------- 01 EXECUTIVE OVERVIEW ---------------------------
st.markdown('<div class="section-kicker">01 / Executive overview</div>', unsafe_allow_html=True)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Machines monitored", str(len(MACHINE_IDS)), "Factory floor")
k2.metric("High / critical alerts", at_risk_count, f"{critical_count} critical")
k3.metric("Production efficiency", f"{efficiency:.1f}%")
k4.metric("Estimated exposure", f"₹{total_impact:,.0f}", f"₹{loss_per_unit:,} per unit")
st.caption(
    "Plant estimated exposure equals the sum of individual machine financial impacts below "
    "(illustrative estimate based on delayed units × loss per unit)."
)

# --------------------------- 02 FACTORY FLOOR ---------------------------
st.markdown('<div class="section-kicker">02 / Factory floor · machine status map</div>', unsafe_allow_html=True)
st.caption("Select any machine card to inspect its health, failure-mode signatures, and rescue ROI.")
if is_demo_showcase:
    st.caption(
        "Showcase scenario uses stronger simulated inputs only to display all risk bands together; "
        "model training and evaluation metrics are unaffected."
    )

color_map = {"Low": "#dcfce7", "Moderate": "#fef9c3", "High": "#ffedd5", "Critical": "#fee2e2"}
text_map = {"Low": "#166534", "Moderate": "#854d0e", "High": "#9a3412", "Critical": "#991b1b"}

for r in range(2):
    cols = st.columns(5)
    for j in range(5):
        machine = MACHINE_IDS[r * 5 + j]
        mrow = scored[scored["machine_id"] == machine].iloc[0]
        with cols[j]:
            bg = color_map[mrow["status"]]
            fg = text_map[mrow["status"]]
            selected = st.session_state.selected_machine == machine
            border = "3px solid #2563eb" if selected else "1px solid #dce4ec"
            st.markdown(
                f'<div class="machine-card" style="background:{bg};border:{border}">'
                f'<b>{html.escape(machine)}</b><br>'
                f'<span style="color:{fg};font-weight:700">● {html.escape(mrow["status"].upper())}</span><br>'
                f'<span style="color:{fg}">{mrow["risk_score"]:.1f} / 100</span></div>',
                unsafe_allow_html=True,
            )
            if st.button(f"Inspect {machine}", key=f"select_{machine}", width="stretch"):
                st.session_state.selected_machine = machine
                st.rerun()

selected_machine = st.session_state.selected_machine
row = scored[scored["machine_id"] == selected_machine].iloc[0]

# --------------------------- 03 DISRUPTION INTELLIGENCE ---------------------------
st.markdown('<div class="section-kicker">03 / Disruption intelligence</div>', unsafe_allow_html=True)
left, right = st.columns([1, 1.35])
with left:
    st.subheader(f"{selected_machine} · Machine health")
    st.metric("Operational risk score", f"{row['risk_score']:.1f}/100", row["status"])
    st.metric("ML failure probability", f"{row['machine_risk']:.1f}%")
    st.caption(
        "ML probability comes from the physics-featured AI4I 2020 model. "
        "The operational risk score blends ML risk with production, quality, material, workforce, and maintenance factors."
    )
    m_c1, m_c2 = st.columns(2)
    m_c1.metric("Units at risk", f"{int(row['estimated_lost_units']):,}")
    m_c2.metric("Financial impact", f"₹{int(row['estimated_financial_impact']):,.0f}")

with right:
    st.markdown("**Why this machine was flagged**")
    st.write(explain(row))

    failure_hints = detect_failure_modes(row)
    if failure_hints:
        st.markdown("**Physics-aligned failure-mode signatures (rule-based hints)**")
        for hint in failure_hints:
            st.markdown(f'<div class="hint-pill">⚡ {html.escape(hint)}</div>', unsafe_allow_html=True)

    st.markdown("**Recommended response**")
    for action in recommend(row):
        st.write("→ " + action)

    # Breakdown chart of the 6 operational risk components
    factor_df = pd.DataFrame(
        {
            "Factor": ["Machine (ML)", "Production", "Quality", "Material", "Workforce", "Maintenance"],
            "Score": [
                round(float(row["machine_risk"]), 1),
                round(float(row["production_risk"]), 1),
                round(float(row["quality_risk"]), 1),
                round(float(row["material_risk"]), 1),
                round(float(row["workforce_risk"]), 1),
                round(float(row["maintenance_risk"]), 1),
            ],
        }
    )
    factor_fig = px.bar(
        factor_df,
        x="Score",
        y="Factor",
        orientation="h",
        title=f"{selected_machine} · six-factor risk breakdown (0–100)",
        color="Score",
        color_continuous_scale=["#16a34a", "#eab308", "#ef4444"],
        range_color=(0, 100),
    )
    factor_fig.update_layout(
        height=230,
        xaxis_range=[0, 100],
        coloraxis_showscale=False,
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=35, b=10),
    )
    st.plotly_chart(factor_fig, width="stretch")

st.markdown("**Disruption timeline · illustrative event progression**")
t0 = (now - timedelta(hours=6)).strftime("%I:%M %p").lstrip("0")
t1 = (now - timedelta(hours=4)).strftime("%I:%M %p").lstrip("0")
t2 = (now - timedelta(hours=2)).strftime("%I:%M %p").lstrip("0")
t3 = now.strftime("%I:%M %p").lstrip("0")
if scenario == "Normal operation":
    timeline = [
        (t0, "Normal", "Baseline sensor readings"),
        (t1, "Stable", "No major deviation"),
        (t2, "Monitoring", "Routine checks continue"),
        (t3, f"{row['status']} · {row['risk_score']:.1f}", "Current calculated machine risk"),
    ]
elif is_demo_showcase:
    timeline = [
        (t0, "Normal", "Baseline operating condition"),
        (t1, "Early drift", "Showcase stresses applied across M02/M09/M04/M07"),
        (t2, "Band spread active", "Simultaneous Low / Moderate / High / Critical demo states"),
        (t3, f"{row['status']} · {row['risk_score']:.1f}", f"Current assessment for {selected_machine}"),
    ]
else:
    timeline = [
        (t0, "Normal", "Baseline operating condition"),
        (t1, "Early drift", "Thermal, power, or operational signal drifting"),
        (t2, "Disruption detected", f"{scenario} injected at {st.session_state.target_machine}"),
        (t3, f"{row['status']} · {row['risk_score']:.1f}", f"Current assessment for {selected_machine}"),
    ]
timeline_html = (
    '<div class="timeline">'
    + "".join(
        f'<div class="timeline-item"><b>{html.escape(t)}</b> · <b>{html.escape(label)}</b>'
        f'<br><span class="small-note">{html.escape(desc)}</span></div>'
        for t, label, desc in timeline
    )
    + "</div>"
)
st.markdown(timeline_html, unsafe_allow_html=True)

# --------------------------- 04 TREND & EXPORT ---------------------------
st.markdown('<div class="section-kicker">04 / Risk monitoring and export</div>', unsafe_allow_html=True)
history = build_demo_history(scored, scenario=scenario)
trend_machine = st.selectbox(
    "Machine trend",
    scored["machine_id"].tolist(),
    index=scored["machine_id"].tolist().index(selected_machine),
)
trend_data = history[history["machine_id"] == trend_machine]
trend_chart = px.line(
    trend_data,
    x="timestamp",
    y="risk_score",
    markers=True,
    title=f"{trend_machine} · simulated risk trend ({scenario})",
)
trend_chart.update_layout(
    height=300,
    yaxis_range=[0, 100],
    yaxis_title="Risk score (0–100)",
    plot_bgcolor="white",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=10, t=40, b=10),
)
st.plotly_chart(trend_chart, width="stretch")
st.caption("Historical points are simulated for demonstration; timestamps are floored to the hour for stability.")
st.download_button(
    "Download current factory risk report (CSV)",
    data=scored.to_csv(index=False).encode("utf-8"),
    file_name="drishti_factory_risk_report.csv",
    mime="text/csv",
    width="stretch",
)

# --------------------------- 05 RESCUE SIMULATOR ---------------------------
st.markdown('<div class="section-kicker">05 / Rescue command center (ROI-aware)</div>', unsafe_allow_html=True)
st.subheader(f"What-if Production Rescue Simulator · {selected_machine}")
st.write("Compare interventions by **net benefit** (loss avoided minus intervention cost) and **lowest risk**.")

use_assumed_cap = st.toggle(
    "Include illustrative risk-reduction cap",
    value=True,
    help=(
        "When ON, Risk After is capped by assumed operational recovery reductions. "
        "Turn OFF to see pure ML + six-factor recalculation from modified inputs only."
    ),
)

rescue = simulate_rescue(row, model, use_assumed_cap=use_assumed_cap)
actions_only = rescue.iloc[1:]
# Include "No action (baseline)" so healthy machines never get recommended a money-losing plan
best_roi = rescue.sort_values(["Net benefit (₹)", "Risk score"], ascending=[False, True]).iloc[0]
lowest_risk = actions_only.sort_values("Risk score", ascending=True).iloc[0]
baseline_risk = float(rescue.iloc[0]["Risk score"])

current_context = (
    scenario,
    selected_machine,
    st.session_state.target_machine,
    selection_metric,
    int(loss_per_unit),
    bool(use_assumed_cap),
)
if st.button("🚨 Log Rescue Analysis", type="primary", width="stretch"):
    st.session_state.last_rescue_context = current_context
    event_record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "scenario": scenario,
        "selected_machine": selected_machine,
        "target_machine": st.session_state.target_machine,
        "risk_score": round(float(row["risk_score"]), 2),
        "risk_status": row["status"],
        "estimated_financial_impact_inr": int(row["estimated_financial_impact"]),
        "recommended_by_roi": str(best_roi["Strategy"]),
        "lowest_risk_strategy": str(lowest_risk["Strategy"]),
        "net_benefit_inr": int(best_roi["Net benefit (₹)"]),
        "mode": "capped_assumption" if use_assumed_cap else "pure_model",
    }
    append_csv_record(RUNTIME_DATA_DIR / "incident_history.csv", event_record)
    st.toast(f"Logged incident analysis for {selected_machine} to runtime_data/incident_history.csv.")

if st.session_state.last_rescue_context == current_context:
    st.success(
        f"Logged analysis for {selected_machine} · Best net benefit: {best_roi['Strategy']} "
        f"(₹{int(best_roi['Net benefit (₹)']):,.0f}) · Lowest risk: {lowest_risk['Strategy']}"
    )

b1, b2, b3, b4 = st.columns(4)
b1.metric("Best net-benefit plan", best_roi["Strategy"])
b2.metric(
    "Risk after (best ROI)",
    f"{best_roi['Risk score']:.1f}/100",
    f"{best_roi['Risk score'] - baseline_risk:.1f} pts",
)
b3.metric("Net benefit", f"₹{int(best_roi['Net benefit (₹)']):,.0f}", f"ROI {best_roi['ROI (%)']:.1f}%")
b4.metric("Lowest-risk plan", lowest_risk["Strategy"], f"{lowest_risk['Risk score']:.1f}/100")

if best_roi["Strategy"] == "No action (baseline)":
    banner_body = (
        f'All active interventions have negative or zero net benefit on this machine right now. '
        f'Lowest absolute risk action: {html.escape(str(lowest_risk["Strategy"]))} '
        f'({lowest_risk["Risk score"]:.1f}/100).'
    )
else:
    banner_body = (
        f'Avoids ₹{int(best_roi["Estimated savings vs no action (₹)"]):,.0f} '
        f'for an illustrative cost of ₹{int(best_roi["Intervention cost (₹)"]):,.0f}. '
        f'Lowest absolute risk option: {html.escape(str(lowest_risk["Strategy"]))} '
        f'({lowest_risk["Risk score"]:.1f}/100).'
    )
st.markdown(
    f'<div class="best-plan"><b>★ RECOMMENDED BY NET BENEFIT · {html.escape(str(best_roi["Strategy"]))}</b>'
    f'<br><span class="small-note">{banner_body}</span></div>',
    unsafe_allow_html=True,
)

rescue_display = rescue[
    [
        "Strategy",
        "Risk score",
        "Model-only risk",
        "Estimated loss (₹)",
        "Estimated savings vs no action (₹)",
        "Intervention cost (₹)",
        "Net benefit (₹)",
        "ROI (%)",
    ]
].copy()
rescue_display.columns = [
    "Strategy",
    "Risk After",
    "Pure Model Risk",
    "Est. Loss",
    "Loss Avoided",
    "Intv. Cost",
    "Net Benefit",
    "ROI %",
]
rescue_display["Risk After"] = rescue_display["Risk After"].map(lambda x: f"{x:.1f}")
rescue_display["Pure Model Risk"] = rescue_display["Pure Model Risk"].map(lambda x: f"{x:.1f}")
for col in ["Est. Loss", "Loss Avoided", "Intv. Cost", "Net Benefit"]:
    rescue_display[col] = rescue_display[col].map(lambda x: f"₹{x:,.0f}")
rescue_display["ROI %"] = rescue_display["ROI %"].map(lambda x: f"{x:.1f}%")
st.dataframe(rescue_display, width="stretch", hide_index=True)

chart_c1, chart_c2 = st.columns(2)
with chart_c1:
    rescue_chart = px.bar(
        rescue,
        x="Strategy",
        y="Risk score",
        color="Risk score",
        color_continuous_scale=["#16a34a", "#eab308", "#ef4444"],
        range_color=(0, 100),
        text=rescue["Risk score"].round(1),
        title="Risk after intervention (0–100)",
    )
    rescue_chart.update_layout(
        height=310,
        coloraxis_showscale=False,
        yaxis_range=[0, 100],
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=35, b=10),
    )
    st.plotly_chart(rescue_chart, width="stretch")

with chart_c2:
    roi_chart = px.bar(
        actions_only,
        x="Strategy",
        y="Net benefit (₹)",
        color="Net benefit (₹)",
        color_continuous_scale=["#ef4444", "#eab308", "#16a34a"],
        text=actions_only["Net benefit (₹)"].map(lambda x: f"₹{x:,.0f}"),
        title="Estimated net benefit (loss avoided − cost)",
    )
    roi_chart.update_layout(
        height=310,
        coloraxis_showscale=False,
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=35, b=10),
    )
    st.plotly_chart(roi_chart, width="stretch")

st.caption(
    "Pure Model Risk shows the exact risk engine output after changing machine inputs. "
    "Intervention costs and risk-reduction caps are illustrative business assumptions, not measured plant outcomes."
)

# --------------------------- HUMAN FEEDBACK ---------------------------
st.markdown("**Human-in-the-loop feedback**")
st.write("Was this alert accurate for the selected machine? Feedback is logged for review; it does not auto-retrain.")
f1, f2, fb = st.columns([1, 1, 3])
with f1:
    if st.button("👍 Yes, correct", width="stretch"):
        append_csv_record(
            RUNTIME_DATA_DIR / "human_feedback.csv",
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "machine": selected_machine,
                "target_machine": st.session_state.target_machine,
                "scenario": scenario,
                "feedback": "Yes",
            },
        )
        st.session_state.feedback_count += 1
        st.toast("Feedback saved to runtime_data/human_feedback.csv.")
with f2:
    if st.button("👎 No, incorrect", width="stretch"):
        append_csv_record(
            RUNTIME_DATA_DIR / "human_feedback.csv",
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "machine": selected_machine,
                "target_machine": st.session_state.target_machine,
                "scenario": scenario,
                "feedback": "No",
            },
        )
        st.session_state.feedback_count += 1
        st.toast("Feedback saved to runtime_data/human_feedback.csv.")
with fb:
    st.caption(f"Feedback entries recorded this session: {st.session_state.feedback_count}")

# --------------------------- EXPANDERS ---------------------------
with st.expander("Sensor readings and machine-level details"):
    detail_cols = FEATURES + ["vibration"]
    st.dataframe(row[detail_cols].round(2).to_frame("Value"), width="stretch")
    st.dataframe(
        scored[
            [
                "machine_id",
                "risk_score",
                "status",
                "machine_risk",
                "production_output",
                "defect_rate",
                "material_stock_pct",
                "worker_availability_pct",
            ]
        ].round(2),
        width="stretch",
        hide_index=True,
    )

with st.expander("Persisted audit trail (incident history & feedback)"):
    inc_df = read_csv_history(RUNTIME_DATA_DIR / "incident_history.csv", limit=20)
    fb_df = read_csv_history(RUNTIME_DATA_DIR / "human_feedback.csv", limit=20)
    st.markdown("**Recent incident analyses**")
    st.dataframe(inc_df, width="stretch", hide_index=True) if not inc_df.empty else st.caption("No incident analyses logged yet.")
    st.markdown("**Recent human feedback**")
    st.dataframe(fb_df, width="stretch", hide_index=True) if not fb_df.empty else st.caption("No human feedback recorded yet.")

with st.expander("Technical Details · ML evaluation, physics features & limitations"):
    st.write(
        f"**Selected algorithm:** {model_metrics['selected_model_name']} "
        f"(chosen dynamically on validation **{model_metrics['selection_metric']}** = "
        f"{model_metrics['best_validation_score']:.3f})."
    )
    st.write(
        f"**Evaluation split:** {model_metrics['train_split_size']:,} train / "
        f"{model_metrics['val_split_size']:,} validation / {model_metrics['test_size']:,} untouched test rows. "
        f"Selected model retrained on {model_metrics['train_size']:,} train+val rows."
    )
    st.write(f"**Data source:** {model_metrics['data_source']}")
    st.write(
        f"**ML features ({len(FEATURES)}):** {', '.join(FEATURES)} "
        "(synthetic vibration is excluded from ML training and shown only as a shop-floor demo indicator)."
    )

    st.write(
        f"**Probability calibration:** "
        f"{'ADOPTED sigmoid calibration' if model_metrics.get('calibration_adopted') else 'RETAINED uncalibrated probabilities'} "
        f"(val Brier: raw `{model_metrics.get('val_brier_uncalibrated', 0):.5f}` vs "
        f"calibrated `{model_metrics.get('val_brier_calibrated', 0):.5f}`; "
        f"test Brier: `{model_metrics.get('test_brier_score', 0):.5f}`)."
    )

    active_thr = float(model_metrics["active_threshold"])
    st.markdown(f"**Final test metrics · untouched test set (active threshold = {active_thr:.2f})**")
    mc = st.columns(6)
    mc[0].metric("Accuracy", f"{model_metrics.get('active_accuracy', model_metrics['accuracy']):.3f}")
    mc[1].metric("Precision", f"{model_metrics.get('active_precision', model_metrics['precision']):.3f}")
    mc[2].metric("Recall", f"{model_metrics.get('active_recall', model_metrics['recall']):.3f}")
    mc[3].metric("F1", f"{model_metrics.get('active_f1', model_metrics['f1']):.3f}")
    mc[4].metric("F2", f"{model_metrics.get('active_f2', model_metrics['f2']):.3f}")
    mc[5].metric("PR-AUC", f"{model_metrics['pr_auc']:.3f}")

    st.caption(
        f"Default 0.50 threshold comparison: Precision {model_metrics['precision']:.3f}, "
        f"Recall {model_metrics['recall']:.3f}, F1 {model_metrics['f1']:.3f}, F2 {model_metrics['f2']:.3f}."
    )

    st.markdown(f"**Confusion matrix** · rows = actual, columns = predicted (active threshold = {active_thr:.2f})")
    st.dataframe(
        pd.DataFrame(
            model_metrics.get("active_confusion_matrix", model_metrics["confusion_matrix"]),
            index=["Actual normal", "Actual failure"],
            columns=["Predicted normal", "Predicted failure"],
        ),
        width="stretch",
    )

    importance = pd.DataFrame(
        {"Feature": FEATURES, "Importance": model_metrics["feature_importance"]}
    ).sort_values("Importance", ascending=False)
    imp_scoring = model_metrics.get("feature_importance_scoring", "average_precision")
    imp_chart = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title=f"Permutation feature importance (validation split, scoring={imp_scoring})",
    )
    imp_chart.update_layout(height=340)
    st.plotly_chart(imp_chart, width="stretch")

    st.markdown("**Model comparison · validation set (with deterministic physics rule baseline)**")
    comp_rows = [dict(r, Type="ML candidate") for r in model_metrics["model_comparison"]]
    rb_val = model_metrics.get("rule_baseline_val")
    if rb_val:
        comp_rows.append({"Model": "Physics Rule Baseline (HDF/PWF/OSF/TWF)", **rb_val, "Type": "Rule baseline"})
    comp_df = pd.DataFrame(comp_rows)
    if "PR-AUC" in comp_df.columns:
        comp_df["PR-AUC"] = comp_df["PR-AUC"].map(lambda v: "—" if pd.isna(v) else f"{float(v):.3f}")
    for metric_col in ["Precision", "Recall", "F1", "F2"]:
        if metric_col in comp_df.columns:
            comp_df[metric_col] = comp_df[metric_col].map(lambda v: f"{float(v):.3f}")
    st.dataframe(
        comp_df,
        width="stretch",
        hide_index=True,
        height=(len(comp_df) + 1) * 35 + 6,
    )

    cv_rows = model_metrics.get("cv_summary")
    if cv_rows:
        st.markdown("**5-fold Stratified CV summary (train+val only; test set untouched)**")
        st.dataframe(
            pd.DataFrame(cv_rows),
            width="stretch",
            hide_index=True,
            height=(len(cv_rows) + 1) * 35 + 6,
        )

    rb_test = model_metrics.get("rule_baseline_test")
    if rb_test:
        st.caption(
            f"Physics rule baseline on untouched test set: "
            f"Precision {rb_test['Precision']:.3f}, Recall {rb_test['Recall']:.3f}, "
            f"F1 {rb_test['F1']:.3f}, F2 {rb_test['F2']:.3f} (no continuous probability for PR-AUC)."
        )

    thr_metric = model_metrics.get("threshold_metric", "F1")
    def_v = model_metrics.get("default_val_score", model_metrics["default_val_f1"])
    best_v = model_metrics.get("best_val_score", model_metrics["best_val_f1"])
    adopted_text = (
        f"ADOPTED tuned threshold {model_metrics['best_threshold']:.2f} "
        f"(validation {thr_metric} improved {def_v:.3f} → {best_v:.3f})."
        if model_metrics["tuned_threshold_adopted"]
        else (
            f"RETAINED default threshold 0.50 "
            f"(tuned {model_metrics['best_threshold']:.2f} gave val {thr_metric} {best_v:.3f} "
            f"vs default {def_v:.3f})."
        )
    )
    st.write(
        f"**Threshold tuning (validation-only):** {adopted_text} "
        f"Test metrics at candidate threshold {model_metrics['best_threshold']:.2f}: "
        f"Precision {model_metrics['tuned_precision']:.3f}, "
        f"Recall {model_metrics['tuned_recall']:.3f}, "
        f"F1 {model_metrics['tuned_f1']:.3f}, F2 {model_metrics['tuned_f2']:.3f}."
    )

    fm_summary = model_metrics.get("failure_mode_summary")
    if fm_summary:
        st.markdown("**AI4I 2020 failure-mode breakdown (dataset counts)**")
        st.dataframe(
            pd.DataFrame(
                [{"Failure mode": k, "Count": v} for k, v in fm_summary.items()]
            ),
            width="stretch",
            hide_index=True,
        )

    st.markdown("**Known limitations**")
    st.write("- Validated on AI4I 2020 milling benchmark; generalisation to a live factory is not yet established.")
    st.write("- Synthetic vibration is excluded from ML training and displayed only as an illustrative shop-floor indicator.")
    st.write("- Financial exposure, delay, intervention costs, and risk-reduction caps are illustrative assumptions.")
    st.write("- No live IoT ingestion, authentication, role-based access, or production database is connected.")

st.divider()
st.caption(
    "DRISHTI AI · Industrial disruption early-warning decision-support prototype · "
    "Requires independent validation on time-separated factory data before deployment."
)
