"""NBA Team Fit Finder — Oklahoma City Thunder.

UI only: all scoring logic lives in src/ and is unit-tested separately.
Run with:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (COMPONENT_LABELS, COMPONENTS, DEFAULT_WEIGHTS, METRICS,
                        MIN_REFERENCE_MINUTES, QUALITY_COLUMN, QUALITY_HELP, QUALITY_LABEL,
                        SCENARIOS, USAGE_BAND)
from src.data_validation import load_candidates
from src.fit_model import normalize_weights
from src.recommendations import explain_player, rank_changes, run_pipeline, \
    strengths_and_weaknesses

ROOT = Path(__file__).parent
SAMPLE_PATH = ROOT / "data" / "sample" / "sample_candidates.csv"
REAL_PATH = ROOT / "data" / "processed" / "candidates.csv"
ROSTER_PATH = ROOT / "data" / "processed" / "okc_roster.csv"
OKC_BLUE, OKC_ORANGE, OKC_NAVY = "#007AC1", "#EF3B24", "#002D62"
COMP_COLORS = {"shooting": "#007AC1", "playmaking": "#7FB8DE", "defense": "#002D62",
               "rebounding": "#EF3B24", "role_fit": "#FDBB30"}
ACQ_ICON = {"plausible": "🟢 plausible", "uncertain": "🟡 uncertain", "unlikely": "🔴 unlikely"}

st.set_page_config(page_title="OKC Team Fit Finder", page_icon="🏀", layout="wide")
st.markdown(f"""
<style>
  .block-container {{padding-top: 2rem;}}
  h1, h2, h3 {{letter-spacing: -0.01em;}}
  .pill {{display:inline-block;padding:2px 10px;border-radius:999px;font-size:0.8rem;
          margin-right:6px;background:rgba(0,122,193,0.12);color:{OKC_BLUE};}}
  .pill.warn {{background:rgba(239,59,36,0.12);color:{OKC_ORANGE};}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def _load_file(path: str, _mtime: float):
    return load_candidates(path)


@st.cache_data(show_spinner=False)
def _load_reference(season: str, _mtime: float) -> pd.DataFrame | None:
    """League-wide pool for percentiles (players above the minutes threshold)."""
    path = ROOT / "data" / "processed" / f"league_players_{season}.csv"
    if not path.exists():
        return None
    league = pd.read_csv(path)
    return league[league["minutes"] >= MIN_REFERENCE_MINUTES]


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def _apply_scenario():
    preset = SCENARIOS[st.session_state["scenario"]]
    for c in COMPONENTS:
        st.session_state[f"w_{c}"] = int(preset[c])


for c in COMPONENTS:
    st.session_state.setdefault(f"w_{c}", int(DEFAULT_WEIGHTS[c]))

with st.sidebar:
    st.header("Data")
    choices = (["Real candidates"] if REAL_PATH.exists() else []) + \
        ["Synthetic sample", "Upload a CSV"]
    choice = st.radio("Dataset", choices, label_visibility="collapsed")
    if choice == "Upload a CSV":
        upload = st.file_uploader("Candidate CSV (same columns as the sample)", type="csv")
        if upload is None:
            st.info("Upload a file to continue.")
            st.stop()
        df, report = load_candidates(upload)
        data_label = upload.name
    elif choice == "Real candidates":
        df, report = _load_file(str(REAL_PATH), _mtime(REAL_PATH))
        data_label = "data/processed/candidates.csv"
    else:
        df, report = _load_file(str(SAMPLE_PATH), _mtime(SAMPLE_PATH))
        data_label = "Bundled sample (synthetic)"
    if not REAL_PATH.exists():
        st.caption("No real candidates yet. See README → *Getting real data*.")
    st.caption(f"Source: {data_label}")

    st.header("Team priorities")
    st.selectbox("Start from a scenario", list(SCENARIOS), key="scenario",
                 on_change=_apply_scenario,
                 help="User-defined presets, not objective conclusions. "
                      "Picking one resets the sliders.")
    weights = {c: st.slider(COMPONENT_LABELS[c], 0, 100, key=f"w_{c}") for c in COMPONENTS}
    use_groups = st.toggle(
        "Compare within position group", value=True,
        help="On: a wing's rebounding is ranked against wings. Off: against everyone, "
             "which rewards bigs for absolute rebounding.")

if not report.ok:
    st.error("This file can't be scored:\n\n- " + "\n- ".join(report.errors))
    st.stop()

if sum(weights.values()) == 0:
    st.warning("All priorities are zero — raise at least one slider.")
    st.stop()

norm_w = normalize_weights(weights)
is_synthetic = (df["data_status"].astype(str).str.upper() == "SYNTHETIC_SAMPLE").any()
seasons_in_data = sorted(df["season"].astype(str).unique())
reference = None
if not is_synthetic and len(seasons_in_data) == 1:
    ref_path = ROOT / "data" / "processed" / f"league_players_{seasons_in_data[0]}.csv"
    reference = _load_reference(seasons_in_data[0], _mtime(ref_path))
results = run_pipeline(df, weights, use_groups=use_groups, reference=reference)
baseline = run_pipeline(df, DEFAULT_WEIGHTS, use_groups=use_groups, reference=reference)
results["rank_change"] = rank_changes(results, baseline)
pool_note = (f"Percentiles vs. {len(reference)} NBA players with ≥{MIN_REFERENCE_MINUTES:.0f} min"
             if reference is not None else
             f"Percentiles vs. the {len(results)} candidates only (no league pool loaded)")
snapshot = ", ".join(sorted(results["retrieved_date"].astype(str).unique()))
seasons = ", ".join(sorted(results["season"].astype(str).unique()))

with st.sidebar:
    st.caption("Normalized weights: " +
               " · ".join(f"{COMPONENT_LABELS[c]} {norm_w[c]:.0%}" for c in COMPONENTS))


# ------------------------------------------------------------------ header
st.title("🏀 OKC Team Fit Finder")
st.markdown(
    f"<span class='pill'>Stats season {seasons}</span>"
    f"<span class='pill'>Snapshot {snapshot}</span>"
    f"<span class='pill'>{len(results)} candidates</span>"
    f"<span class='pill'>{pool_note}</span>"
    + ("<span class='pill warn'>SYNTHETIC SAMPLE DATA</span>" if is_synthetic else ""),
    unsafe_allow_html=True)
unverified = int((~results["status_verified"].astype(bool)).sum())
if not is_synthetic and unverified:
    st.info(f"{unverified} of {len(results)} candidates have contract/availability info that "
            "is unverified (missing a source URL or checked more than 30 days ago). They are "
            "marked *unverified* in the Data flags column.")
if is_synthetic:
    st.warning("**These are fictional placeholder players** used to build and test the "
               "scoring logic. Nothing here is a real recommendation, statistic, salary "
               "or availability claim. Real data ingestion is the next milestone.")


# ------------------------------------------------------------------ helpers
def contribution_chart(frame: pd.DataFrame, height: int | None = None) -> go.Figure:
    """Stacked bars: how many fit-score points each component contributes."""
    frame = frame.sort_values("fit_score")
    fig = go.Figure()
    for c in COMPONENTS:
        fig.add_bar(y=frame["player_name"], x=frame[f"contrib_{c}"], orientation="h",
                    name=COMPONENT_LABELS[c], marker_color=COMP_COLORS[c],
                    customdata=frame[c],
                    hovertemplate="%{y}<br>" + COMPONENT_LABELS[c]
                    + ": %{customdata:.0f}th pct → +%{x:.1f} pts<extra></extra>")
    fig.update_layout(barmode="stack", height=height or 34 * len(frame) + 90,
                      margin=dict(l=0, r=10, t=10, b=0), xaxis_title="Fit score points",
                      legend=dict(orientation="h", y=-0.15), xaxis_range=[0, 100])
    return fig


def fmt_salary(row) -> str:
    if pd.isna(row.get("salary_musd")):
        return "—"
    yrs = row.get("contract_years_remaining")
    opt = row.get("option_type")
    s = f"${row['salary_musd']:.1f}M"
    if pd.notna(yrs):
        s += f" · {int(yrs)} yr"
    if isinstance(opt, str) and opt not in {"none", ""}:
        s += f" ({opt} opt.)"
    return s


def data_flags(row) -> str:
    flags = []
    if row["low_sample"]:
        flags.append("small sample")
    if row["fit_coverage"] < 0.999:
        flags.append(f"{row['fit_coverage']:.0%} data")
    if isinstance(row.get("health_note"), str) and row["health_note"].strip():
        flags.append("injury")
    if not row["status_verified"]:
        flags.append("unverified")
    return ", ".join(flags) or "—"


tab_dash, tab_rank, tab_cmp, tab_detail, tab_whatif, tab_data = st.tabs(
    ["Dashboard", "Rankings", "Compare", "Player detail", "What-if", "Data & assumptions"])

# ------------------------------------------------------------------ dashboard
with tab_dash:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Leading fits under current priorities")
        st.caption("Each bar is the fit score split into the points each need contributes. "
                   "Hover for the underlying component percentile.")
        st.plotly_chart(contribution_chart(results.head(8)), width="stretch")
    with right:
        st.subheader("Priorities")
        wfig = go.Figure(go.Bar(
            x=[norm_w[c] * 100 for c in COMPONENTS], y=[COMPONENT_LABELS[c] for c in COMPONENTS],
            orientation="h", marker_color=[COMP_COLORS[c] for c in COMPONENTS],
            text=[f"{norm_w[c]:.0%}" for c in COMPONENTS], textposition="outside"))
        wfig.update_layout(height=230, margin=dict(l=0, r=30, t=0, b=0),
                           xaxis=dict(visible=False, range=[0, max(norm_w.values()) * 125]),
                           yaxis=dict(autorange="reversed"))
        st.plotly_chart(wfig, width="stretch")
        st.subheader("OKC roster context")
        if ROSTER_PATH.exists():
            roster = pd.read_csv(ROSTER_PATH)
            if reference is not None:
                roster = roster.merge(reference[["player_id", "minutes", "usg_pct"]],
                                      on="player_id", how="left")
            st.caption(f"{roster['roster_season'].iloc[0]} roster, retrieved "
                       f"{roster['retrieved_date'].iloc[0]} from {roster['source'].iloc[0]}. "
                       "Usage/minutes are from the stats season where available.")
            show = [c for c in ["player_name", "position", "age", "minutes", "usg_pct"]
                    if c in roster.columns]
            st.dataframe(roster[show].sort_values(show[-1], ascending=False),
                         hide_index=True, width="stretch", height=260,
                         column_config={"usg_pct": st.column_config.NumberColumn(
                             "USG%", format="%.1f"),
                             "minutes": st.column_config.NumberColumn(format="%.0f")})
        else:
            st.info("Roster not loaded. Run `python -m src.data_ingestion` to pull OKC's "
                    "current roster.")
        st.caption(f"Role-fit assumption: complementary players should sit in a "
                   f"{USAGE_BAND[0]:.0f}–{USAGE_BAND[1]:.0f}% usage band beside OKC's "
                   "primary creators.")
        top = results.iloc[0]
        st.metric("Top fit", top["player_name"], f"{top['fit_score']:.1f} / 100", delta_color="off")
        counts = results["acq_category"].value_counts()
        st.caption("Feasibility mix: " + " · ".join(
            f"{ACQ_ICON[k]} {counts.get(k, 0)}" for k in ["plausible", "uncertain", "unlikely"]))

# ------------------------------------------------------------------ rankings
with tab_rank:
    st.subheader("Candidate rankings")
    st.caption("Fit, player quality, contract and feasibility are separate columns on purpose — "
               "there is no blended 'overall' score yet. Click a header to sort.")
    sw = results.apply(strengths_and_weaknesses, axis=1)
    table = pd.DataFrame({
        "Rank": results["fit_rank"],
        "Δ vs default": results["rank_change"],
        "Player": results["player_name"],
        "Archetype": results["archetype"],
        "Pos": results["position"],
        "Team": results["team"],
        "Age": results["age"],
        "Fit": results["fit_score"],
        **{COMPONENT_LABELS[c]: results[c] for c in COMPONENTS},
        QUALITY_LABEL: results[QUALITY_COLUMN],
        "Contract": results.apply(fmt_salary, axis=1),
        "Feasibility": results["acq_category"].map(ACQ_ICON),
        "Asset cost": results["asset_cost_category"],
        "Strengths": [", ".join(s) or "—" for s, _ in sw],
        "Weaknesses": [", ".join(w) or "—" for _, w in sw],
        "Data flags": results.apply(data_flags, axis=1),
    })
    pct_cfg = {COMPONENT_LABELS[c]: st.column_config.ProgressColumn(
        COMPONENT_LABELS[c], min_value=0, max_value=100, format="%.0f") for c in COMPONENTS}
    st.dataframe(table, hide_index=True, width="stretch", height=36 * len(table) + 40,
                 column_config={
                     "Fit": st.column_config.NumberColumn(format="%.1f"),
                     "Δ vs default": st.column_config.NumberColumn(
                         format="%+d", help="Rank change vs the balanced default weights"),
                     QUALITY_LABEL: st.column_config.NumberColumn(format="%.1f", help=QUALITY_HELP),
                     **pct_cfg})

# ------------------------------------------------------------------ compare
with tab_cmp:
    st.subheader("Compare candidates")
    picks = st.multiselect("Players", results["player_name"].tolist(),
                           default=results["player_name"].head(3).tolist(), max_selections=5)
    if len(picks) < 2:
        st.info("Pick at least two players.")
    else:
        sub = results[results["player_name"].isin(picks)]
        c1, c2 = st.columns(2, gap="large")
        with c1:
            radar = go.Figure()
            labels = [COMPONENT_LABELS[c] for c in COMPONENTS]
            for _, r in sub.iterrows():
                radar.add_scatterpolar(r=[r[c] for c in COMPONENTS] + [r[COMPONENTS[0]]],
                                       theta=labels + [labels[0]], name=r["player_name"],
                                       fill="toself", opacity=0.55)
            radar.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), height=420,
                                margin=dict(l=40, r=40, t=30, b=30),
                                legend=dict(orientation="h", y=-0.1))
            st.markdown("**Component profiles** (percentiles, independent of weights)")
            st.plotly_chart(radar, width="stretch")
        with c2:
            st.markdown("**What the current weights make of them**")
            st.plotly_chart(contribution_chart(sub, height=110 * len(sub) + 60), width="stretch")
        st.markdown("**Side by side**")
        side = {}
        for _, r in sub.iterrows():
            side[r["player_name"]] = {
                "Fit score": f"{r['fit_score']:.1f}",
                **{COMPONENT_LABELS[c]: f"{r[c]:.0f}" for c in COMPONENTS},
                "3P% (raw → adjusted)": f"{r['fg3_pct']:.3f} → {r['fg3_pct_adj']:.3f}",
                "3PA / 100": f"{r['fg3a_per100']:.1f}",
                "AST% / TOV%": f"{r['ast_pct']:.1f} / {r['tov_pct']:.1f}",
                "Matchup FG% vs exp.": (f"{r['d_fg_diff']:+.1f}" if pd.notna(r["d_fg_diff"])
                                        else "—"),
                "USG%": f"{r['usg_pct']:.1f}",
                "Minutes": f"{r['minutes']:.0f}",
                QUALITY_LABEL: (f"{r[QUALITY_COLUMN]:.1f}" if pd.notna(r[QUALITY_COLUMN])
                                else "—"),
                "Contract": fmt_salary(r),
                "Feasibility": ACQ_ICON[r["acq_category"]],
                "Asset cost": r["asset_cost_category"],
                "Data flags": data_flags(r),
            }
        st.dataframe(pd.DataFrame(side), width="stretch")

# ------------------------------------------------------------------ detail
with tab_detail:
    name = st.selectbox("Player", results["player_name"].tolist())
    row = results[results["player_name"] == name].iloc[0]
    ex = explain_player(row, weights)

    st.subheader(f"{row['player_name']} — {row['archetype']}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fit score", f"{row['fit_score']:.1f}", f"rank {row['fit_rank']}", delta_color="off")
    m2.metric(QUALITY_LABEL, f"{row[QUALITY_COLUMN]:.1f}" if pd.notna(row[QUALITY_COLUMN])
              else "—", help=QUALITY_HELP)
    m3.metric("Contract", fmt_salary(row))
    m4.metric("Feasibility", row["acq_category"].title())
    st.write(ex["summary"])

    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Why he might fit OKC**")
        st.markdown(f"- Needs addressed: {', '.join(ex['needs_addressed']) or 'none at ≥60th pct.'}")
        st.markdown(f"- Strengths: {', '.join(ex['strengths']) or '—'}")
        st.markdown(f"- Weaknesses: {', '.join(ex['weaknesses']) or '—'}")
        st.markdown("**Score breakdown**")
        for label, pts in ex["contributions"]:
            st.markdown(f"- {label}: **+{pts:.1f}** pts")
    with b:
        st.markdown("**What would need to be true**")
        for cond in ex["conditions"]:
            st.markdown(f"- {cond}")
        st.markdown("**Acquisition considerations**")
        for reason in row["acq_reasons"]:
            st.markdown(f"- {reason}")
        st.caption(f"Route: {row['acquisition_route']} · Evidence: {row['availability_evidence']}")
        if isinstance(row.get("stats_team"), str) and row["stats_team"] != row["team"]:
            st.caption(f"Stats are from his 2025-26 team ({row['stats_team']}); "
                       f"now with {row['team']}.")
        links = [(lbl, row.get(col)) for lbl, col in
                 [("Contract source", "contract_source_url"),
                  ("Availability source", "availability_source_url")]]
        links = [f"[{lbl}]({url})" for lbl, url in links
                 if isinstance(url, str) and url.startswith("http")]
        if links:
            st.markdown(" · ".join(links) + f" · last verified {row.get('last_verified', '—')}")
        if isinstance(row.get("notes"), str) and row["notes"].strip():
            st.caption(f"Notes: {row['notes']}")

    st.markdown("**Statistical evidence**")
    mt = ex["metrics"]
    bar = go.Figure(go.Bar(
        x=mt["Score (0-100)"], y=mt["Metric"], orientation="h",
        marker_color=[OKC_BLUE if e == "skill" else "#9BB7CC" for e in mt["Evidence type"]],
        hovertext=mt["Caveat"]))
    bar.add_vline(x=50, line_dash="dot", line_color="gray")
    bar.update_layout(height=380, margin=dict(l=0, r=10, t=10, b=0),
                      xaxis=dict(range=[0, 100], title="Score vs comparison group"),
                      yaxis=dict(autorange="reversed"))
    st.caption("Dark bars = more direct skill measures; light bars = proxies. Dotted line = median.")
    st.plotly_chart(bar, width="stretch")
    st.dataframe(mt, hide_index=True, width="stretch", column_config={
        "Raw": st.column_config.NumberColumn(format="%.3f"),
        "Adjusted": st.column_config.NumberColumn(format="%.3f"),
        "Score (0-100)": st.column_config.NumberColumn(format="%.0f")})

# ------------------------------------------------------------------ what-if
with tab_whatif:
    st.subheader("How priorities move the board")
    st.caption("Compare your current sliders against any preset. Scenarios are user-defined "
               "assumptions about what OKC wants, not objective conclusions.")
    base_name = st.selectbox("Baseline scenario", list(SCENARIOS), index=0, key="whatif_base")
    base = run_pipeline(df, SCENARIOS[base_name], use_groups=use_groups,
                        reference=reference).set_index("player_id")
    cur = results.set_index("player_id")
    slope = go.Figure()
    for pid, r in cur.iterrows():
        b_rank, c_rank = base.loc[pid, "fit_rank"], r["fit_rank"]
        moved = b_rank - c_rank
        color = OKC_BLUE if moved > 0 else OKC_ORANGE if moved < 0 else "#B0B0B0"
        slope.add_scatter(x=[0, 1], y=[b_rank, c_rank], mode="lines+markers+text",
                          line=dict(color=color, width=3 if moved else 1.5),
                          text=[r["player_name"], f"{r['player_name']} ({moved:+d})"],
                          textposition=["middle left", "middle right"], showlegend=False,
                          hoverinfo="skip")
    slope.update_layout(height=40 * len(cur) + 80, margin=dict(l=150, r=180, t=30, b=10),
                        xaxis=dict(tickvals=[0, 1], ticktext=[base_name, "Current sliders"],
                                   range=[-0.05, 1.05], side="top"),
                        yaxis=dict(autorange="reversed", visible=False))
    st.plotly_chart(slope, width="stretch")

# ------------------------------------------------------------------ data
with tab_data:
    st.subheader("Where the data comes from")
    prov = results.groupby(["data_status", "source", "season", "retrieved_date"],
                           dropna=False).size().reset_index(name="rows")
    st.dataframe(prov, hide_index=True, width="stretch")
    if report.warnings:
        st.markdown("**Validation warnings**")
        for w in report.warnings:
            st.markdown(f"- {w}")

    st.subheader("Metrics and what they really measure")
    st.dataframe(pd.DataFrame([{
        "Component": COMPONENT_LABELS[m.component], "Metric": m.label,
        "Weight in component": m.weight, "Evidence": m.evidence,
        "Higher is better": m.higher_is_better,
        "Sample-size shrinkage": f"by {m.shrink_by}, k={m.shrink_k:g}" if m.shrink_by else "—",
        "Caveat": m.note} for m in METRICS]), hide_index=True, width="stretch")

    st.subheader("Known limitations")
    st.markdown("""
- **Percentile pool**: with real data, percentiles compare against every NBA player above
  the minutes threshold in the same position group. With the synthetic sample they only
  compare against the other candidates.
- **The fit score is not wins added.** It measures how well a statistical profile matches the
  needs you weighted. Player quality (PIE) is shown separately and deliberately left out.
- **Stats are last season's** (the season shown in the header), so they miss summer
  development, role changes and injuries.
- **Shrinkage is a simple prior**, not a fitted model. The `k` values are reasonable guesses
  about how fast each stat stabilizes.
- **Missing inputs are skipped and weights re-normalized**, which can flatter a player whose
  missing stat would have been a weakness. The *Data flags* column shows when this happens.
- **Acquisition categories are rule-based on manual inputs.** No salary-matching, apron,
  exception or trade-eligibility rules are applied yet, so every deal is marked for review.
- **Defense is the weakest component**: matchup FG% is noisy and assignment-dependent, and
  steals/blocks miss positioning, screen navigation and team defense.
- **Position groups come from NBA.com's coarse listings** (plus height for forwards). Override
  them per player with `role_group_override` in the manual file.
""")
