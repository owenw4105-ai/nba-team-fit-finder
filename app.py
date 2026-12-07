"""Fit Finder (2026-27): for any team, budget -> needs -> realistic targets and upside bets.

Market map step 3 (d3): a team picker over the league files built by
``python -m src.league_targets``. Without them the app falls back to the OKC-only files.

The whole app. Read-only view of the files built by the steps in the README. The original
v1 fit-score page was removed from the app at Owen's request (2026-12-06); its model code
stays in src/ for reference.
"""
import streamlit as st

from src import trade_finder as tf
from src import ui

st.set_page_config(page_title="Fit Finder", page_icon="🏀", layout="wide")
OKC = "oklahoma-city-thunder"

if tf.league_ready():
    choices = tf.team_choices()
    labels = dict(zip(choices["team_slug"], choices["label"]))
    team = st.selectbox("Team", list(labels), index=list(labels).index(OKC),
                        format_func=labels.get)
    b = tf.load_team(team)
else:
    team = OKC
    missing = tf.missing_files()
    if missing:
        st.title("Fit Finder")
        st.warning("Some outputs haven't been built yet: " + ", ".join(missing)
                   + ". Run the steps in the README (availability, roles, needs, targets, "
                   "upside).")
        st.stop()
    st.caption("Only OKC is built. Run `python -m src.league_targets` for all 30 teams.")
    b = tf.load()
bud = tf.budget(b)
meta = tf.team_meta(team)
team_ids = tf.team_ids()
need_labels = {ui.short(n) for n in b.needs["need"]}

# ---------------------------------------------------------------- header
st.html(ui.css(team) + '<div class="ff">' + ui.team_band(
    team, tf.team_name(team), meta["record"], meta["posture"], team_ids.get(team),
    [(ui.money(max(0, bud["room_second_apron"])), "room under 2nd apron"),
     (ui.money(bud["tax_bill"]), "tax bill"), (bud["roster"].split(" ")[0], "roster")])
    + "</div>")
st.caption(f"Data as of {b.as_of}. Salaries from Spotrac, stats from NBA.com, injuries from "
           "ESPN. Rules, not a black box: every number has its reason next to it.")
with st.expander("Cap details, trade exceptions, who they'd trade, picks"):
    c = st.columns(3)
    c[0].metric("Over 1st apron", tf.money(bud["over_first_apron"]),
                help="Above the first apron: incoming salary can be at most 100% of outgoing.")
    c[1].metric("Tax per extra $1M", tf.money(bud["tax_per_extra_million"]))
    c[2].metric("Roster", bud["roster"])
    if len(b.exceptions):
        st.dataframe(b.exceptions[["label", "amount", "expires", "notes"]],
                     hide_index=True, width="stretch")
    for label, names in tf.keep_tiers_text(b.outgoing).items():
        st.markdown(f"**{label}:** {names}")
    st.caption("Packages use available players first; a deal that needs a prefer-to-keep "
               "player is marked and ranks lower. Untouchables are never used. Tiers are "
               "automatic (top-3 minutes, near-max deals, recent high picks) except OKC's, "
               "which come from data/manual/okc_keep_tiers.csv.")
    picks = tf.tradable_picks(b.picks)
    if picks:
        st.markdown(f"**Tradable picks (next 7 drafts):** {picks['firsts']} firsts "
                    f"(+{picks['conditional firsts']} conditional), {picks['seconds']} seconds "
                    f"(+{picks['conditional seconds']} conditional)")
    else:
        st.caption("Draft picks: not known for this team yet (only OKC's are loaded).")

# ---------------------------------------------------------------- needs
st.html('<div class="ff"><h2>What they need</h2>' + ui.needs_block(b.needs) + "</div>")
with st.expander("All needs, with the reasoning"):
    n1, n2 = st.columns(2)
    for col, horizon, title in ((n1, "now", "Now (through the Feb 11 deadline)"),
                                (n2, "full_health", "Full health (playoffs)")):
        with col:
            st.markdown(f"**{title}**")
            v = tf.needs_view(b.needs, horizon)
            if len(v):
                st.dataframe(v, hide_index=True, width="stretch")
            else:
                st.success("No gaps.")

# ---------------------------------------------------------------- targets
st.html('<div class="ff"><h2>Targets</h2></div>')
tab_now, tab_up, tab_detail = st.tabs(["Help now", "Upside bets", "Player detail"])

with tab_now:
    from src.targets import COST_MIX, QUALITY_MIX, WEIGHTS
    t = b.targets.copy()
    if tf.can_rescore(t):
        with st.expander("Adjust the ranking (weights)"):
            st.caption("Defaults are hand-set starting points. Each group is rescaled to "
                       "add up to 100%, so only the balance between sliders matters.")
            w1, w2, w3 = st.columns(3)
            weights = {"need": w1.slider("Need fit", 0, 100, int(WEIGHTS["need"] * 100), 5),
                       "quality": w2.slider("Quality", 0, 100,
                                            int(WEIGHTS["quality"] * 100), 5),
                       "cost": w3.slider("Cost & availability", 0, 100,
                                         int(WEIGHTS["cost"] * 100), 5)}
            q1, c1, c2, c3 = st.columns(4)
            skill = q1.slider("Quality: role skill vs PIE (% role skill)", 0, 100,
                              int(QUALITY_MIX["skill"] * 100), 5)
            cost = {"price": c1.slider("Cost: price tier", 0, 100,
                                       round(COST_MIX["price"] * 100), 5),
                    "tax": c2.slider("Cost: luxury tax", 0, 100,
                                     round(COST_MIX["tax"] * 100), 5),
                    "move": c3.slider("Cost: likely to move", 0, 100,
                                      round(COST_MIX["move"] * 100), 5)}
        t = tf.rescore(t, weights, {"skill": skill, "pie": 100 - skill}, cost)
        shares = {k: v / (sum(weights.values()) or 1) for k, v in weights.items()}
        rank_note = (f"Ranked {shares['need']:.0%} need fit (now + lasting), "
                     f"{shares['quality']:.0%} quality ({skill}% role skill, "
                     f"{100 - skill}% PIE), {shares['cost']:.0%} cost & availability.")
    else:
        rank_note = ("Ranked 60% need fit, 30% quality, 10% cost (rebuild targets to "
                     "adjust the weights).")
    f1, f2, f3 = st.columns(3)
    tiers = sorted(t["price_tier"].dropna().unique())
    pick_tiers = f1.multiselect("Price", tiers, default=tiers, format_func=lambda s: s[2:],
                                key=f"price_{team}")
    routes = sorted(t["route"].dropna().unique())
    pick_routes = f2.multiselect("How", routes, default=routes, key=f"how_{team}")
    max_sal = f3.slider("Max salary ($M)", 0.0, float(round(t["cap_hit"].max() / 1e6 + 0.5)),
                        float(round(t["cap_hit"].max() / 1e6 + 0.5)), 0.5,
                        key=f"maxsal_{team}")
    t = t[t["price_tier"].isin(pick_tiers) & t["route"].isin(pick_routes)
          & (t["cap_hit"] <= max_sal * 1e6)]
    st.caption(f"{len(t)} realistic players. {rank_note}")
    st.html('<div class="ff">' + ui.cards(t, team_ids, need_labels, 8) + "</div>")
    with st.expander(f"All {len(t)} players"):
        st.dataframe(tf.targets_view(t), hide_index=True, width="stretch", height=520)

with tab_up:
    st.caption("Young players not getting minutes on bad teams: on a seller (.400 or worse), "
               "out of the rotation. Ranked 30% youth, 30% draft pedigree, 20% cheap years, "
               "20% talent signs. This season's rookies and recent top-10 picks are left out.")
    st.dataframe(tf.upside_view(b.upside), hide_index=True, width="stretch",
                 height=520)

with tab_detail:
    names = list(dict.fromkeys(list(b.targets["player_name"]) + list(b.upside["player_name"])))
    name = st.selectbox("Player", names, key=f"player_{team}")
    d = tf.player_detail(b, name)
    if d:
        row = b.targets[b.targets["player_name"] == name]
        if len(row):
            st.html('<div class="ff" style="max-width:640px">'
                    + ui.target_card(row.iloc[0], int(row.index[0]) + 1, team_ids, need_labels)
                    + "</div>")
        st.markdown(f"### {d['name']}")
        st.markdown(f"**Team:** {d['team']}  \n**Contract:** {d['contract']}  \n"
                    f"**Tradable now:** {d['tradable']}")
        st.markdown(f"**Price:** {d['price']}")
        st.markdown(f"**How {tf.team_name(team)} gets him:** {d['route']}  \n**Luxury tax:** {d['tax']}"
                    + (f"  \n**Roster:** {d['roster']}" if d["roster"] else "")
                    + (f"  \n**Packages:** {d['packages']}" if d.get("packages") else ""))
        st.markdown(f"**Minutes:** {d['minutes']}"
                    + (f" ({d['minutes_last']})" if d["minutes_last"] else ""))
        st.markdown(f"**Offense:** {d['offense']}  \n**Defense (activity):** {d['defense']}")
