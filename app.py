"""Fit Finder (2026-27): for any team, budget -> needs -> realistic targets and upside bets.

Market map step 3 (d3): a team picker over the league files built by
``python -m src.league_targets``. Without them the app falls back to the OKC-only files.

The whole app. Read-only view of the files built by the steps in the README. The original
v1 fit-score page was removed from the app at Owen's request (2026-12-06); its model code
stays in src/ for reference.
"""
import inspect
import re

import pandas as pd
import streamlit as st

from src import trade_finder as tf
from src import ui

st.set_page_config(page_title="Fit Finder", page_icon="🏀", layout="wide")
OKC = "oklahoma-city-thunder"

standings = tf.standings()
if tf.league_ready():
    choices = tf.team_choices()
    if len(standings):      # logo picker; the team lives in the URL (?team=slug)
        team = tf.pick_team(st.query_params.get("team"), choices["team_slug"])
    else:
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
b_posture = meta.get("posture", "")
all_swings = tf.league_swings()                       # h7g: sellers' core players
swings = tf.swings_for(team, all_swings)
roster = tf.roster_view(team)
roster_pool = roster.assign(nba_player_id=roster["player_id"]) if len(roster) else roster
# h7z2: a seller's own players in other teams' default top 10 (display only)
# h7z2: a seller's own players on other teams' default lists (display only): Stars from the
# Big swings lists, Help now from the top 10 targets, Upside from the upside lists
if b_posture == "seller":
    star_calls = tf.who_could_call_stars(all_swings, team)
    calls = tf.who_could_call(tf.league_targets(), team)
    upside_calls = tf.who_could_call_upside(tf.league_upside(), team)
else:
    star_calls = pd.DataFrame(columns=tf.CALL_COLS + ["star_price"])
    calls = pd.DataFrame(columns=tf.CALL_COLS)
    upside_calls = pd.DataFrame(columns=tf.UPSIDE_CALL_COLS)
calls_pool = tf.calls_pool([star_calls, calls, upside_calls], roster_pool)
team_ids = tf.team_ids()
need_labels = tf.need_tags(b.needs)


# h7z: display formats for the secondary tables (sorting and download stay: still dataframes)
_NC, _TC = st.column_config.NumberColumn, st.column_config.TextColumn


def _millions(x):
    return pd.to_numeric(x, errors="coerce") / 1e6


def _money_back(series):
    """'$2.4M' (tf.money) -> 2.4, so a text salary column sorts as a number; '—' -> empty."""
    return pd.to_numeric(series.astype(str).str.extract(r"^\$(\d+(?:\.\d+)?)M$")[0],
                         errors="coerce")


SALARY_COL = _NC("Salary", format="$%.1fM", help="This season's cap hit")
CALL_COLS = {
    "Player": _TC("Player", pinned=True), "Salary": SALARY_COL,
    "Top-10 for": _NC("Top-10 for", format="%d teams",
                      help="Other teams with him in their top 10 (default rankings)"),
    "On lists of": _NC("On lists of", format="%d teams",
                       help="Other teams with him on their Big swings list"),
    "Teams (their rank)": _TC("Teams (their rank)", width="large",
                              help="Each team, and where its own list ranks him")}
TARGET_COLS = {
    "#": _NC("#", width="small", pinned=True), "Player": _TC("Player", pinned=True),
    "Salary": SALARY_COL,
    "Moved last deadline": _TC("Moved last deadline", help="Share of similar players moved at "
                               "the 2025-26 deadline"),
    "How": _TC("How", width="large", help="How the team gets him: the package and route"),
    "Tax": _TC("Luxury tax", help="Change in the team's luxury-tax bill"),
    "Fills": _TC("Fills", width="medium", help="Thin spots he covers, minutes a night"),
    "Score": _NC("Score", format="%.2f", help="Ranking score (0-1): need fit, quality, cost "
                 "and availability, with the weights above"),
}
UPSIDE_COLS = {**{k: TARGET_COLS[k] for k in ("#", "Player", "Salary", "Tax")},
               "Cheap yrs": _NC("Cheap years", format="%d", help="Seasons left on a cheap deal"),
               "Why": _TC("Why", width="large"),
               "Score": _NC("Score", format="%.2f", help="Upside score (0-1)")}
DEMAND_COLS = {"Player": _TC("Player", pinned=True), "Salary": SALARY_COL,
               "Top-10 target for": _TC("Top-10 target for",
                                        help="How many teams have him in their top 10")}


def targets_table(view, raw):
    """The all-players table with a numeric salary (it sorted as text before)."""
    if not len(view):
        return view
    return view.assign(Salary=_millions(raw["cap_hit"]).to_numpy())


def upside_table(view, raw):
    if not len(view):
        return view
    return view.assign(Salary=_millions(raw["cap_hit"]).to_numpy())


def demand_table(view):
    if not len(view):
        return view
    return view.assign(Salary=_money_back(view["Salary"]))

# ---------------------------------------------------------------- header (both pages)
qp = st.query_params
page = tf.pick_page(qp.get("page"))
url_state = tf.url_filters(qp)          # filters/weights ride along between pages
st.html(ui.css(team) + ui.TEAM_CSS + '<div class="ff">' + ui.team_band(
    team, tf.team_name(team), meta["record"], meta["posture"], team_ids.get(team),
    [(ui.money(max(0, bud["room_second_apron"])), "room under 2nd apron"),
     (ui.money(bud["tax_bill"]), "tax bill"), (bud["roster"].split(" ")[0], "roster")],
    tf.team_strip(standings, team)) + "</div>")
nav_slot = st.empty()     # filled at the end, once the filters on this run are known

st.caption(f"Data as of {b.as_of}. Salaries from Spotrac, stats from NBA.com, injuries from "
           "ESPN. Rules, not a black box: every number has its reason next to it.")

if page == "targets":
    # ---------------------------------------------------------------- needs
    tstats = tf.team_stats_row(team)
    st.html('<div class="ff"><h2>Where the rotation is thin</h2><div class="section">'
            + ui.needs_block(b.needs, team_stats=tstats) + "</div></div>")
    st.caption("Thin spots in the rotation, not predictions of trades: tested against the "
               "2025-26 deadline, these did no better than chance at anticipating who bought "
               "whom (see How it works).")
    cov = tf.coverage_table(team)
    if len(cov):
        with st.expander("All seven role families: coverage, league rank and who covers them"):
            for tab, horizon in zip(st.tabs(["Right now", "When everyone is healthy"]),
                                    ("now", "full_health")):
                with tab:
                    st.html('<div class="ff">'
                            + ui.families_table(tf.coverage_view(cov, horizon, tstats))
                            + "</div>")
            st.caption("Covered = minutes a night from players who do the job (role score "
                       "65+ counts fully, 45 or less not at all; each player counted once "
                       "per family, at his best role in it). Inside a family, each kind is "
                       "shown on its own, so the parts can add up to more than the total.")
    else:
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
    is_seller = b_posture == "seller"
    tab_now, tab_big, tab_up = st.tabs(
        ["Help now", "Who could call" if is_seller else "Big swings", "Upside bets"])

    with tab_now:
        from src.targets import COST_MIX, QUALITY_MIX, WEIGHTS
        t = b.targets.copy()
        weights_list = None
        if tf.can_rescore(t):
            w_default = [int(WEIGHTS["need"] * 100), int(WEIGHTS["quality"] * 100),
                         int(WEIGHTS["cost"] * 100), int(QUALITY_MIX["skill"] * 100),
                         round(COST_MIX["price"] * 100), round(COST_MIX["tax"] * 100),
                         round(COST_MIX["move"] * 100)]
            w0 = tf.decode_weights(qp.get("w"), w_default)
            with st.expander("Adjust the ranking (weights)"):
                st.caption("Defaults are hand-set starting points. Each group is rescaled to "
                           "add up to 100%, so only the balance between sliders matters.")
                bar_slot = st.empty()
                main = st.container(key="ff-wmain")
                w1, w2, w3 = main.columns(3)
                weights = {"need": w1.slider("Need fit", 0, 100, w0[0], 5, key=f"w_need_{team}"),
                           "quality": w2.slider("Quality", 0, 100, w0[1], 5,
                                                key=f"w_quality_{team}"),
                           "cost": w3.slider("Cost & availability", 0, 100, w0[2], 5,
                                             key=f"w_cost_{team}")}
                move_known = not t["move_score"].isna().all()
                gq, gc = st.columns([1, 3], gap="medium")
                qbox = gq.container(key="ff-wq")
                qbox.html('<div class="ff"><p class="wgroup">Quality breakdown</p></div>')
                skill = qbox.slider("Role skill vs PIE (% role skill)", 0, 100, w0[3], 5,
                                    key=f"w_skill_{team}")
                cbox = gc.container(key="ff-wc")
                cbox.html('<div class="ff"><p class="wgroup">Cost &amp; availability '
                          'breakdown</p></div>')
                c1, c2, c3 = cbox.columns(3)
                cost = {"price": c1.slider("Price tier", 0, 100, w0[4], 5,
                                           key=f"w_price_{team}"),
                        "tax": c2.slider("Luxury tax", 0, 100, w0[5], 5,
                                         key=f"w_tax_{team}"),
                        "move": c3.slider("Likely to move", 0, 100, w0[6], 5,
                                          key=f"w_move_{team}")}
                used = ui.ranking_shares(weights, skill, cost, move_known)
                qbox.html('<div class="ff">' + ui.quality_readout(used["quality"]) + "</div>")
                cbox.html('<div class="ff">' + ui.cost_readout(used["cost"], move_known)
                          + "</div>")
                bar_slot.html('<div class="ff">' + ui.weight_bar(used["main"]) + "</div>")
            t = tf.rescore(t, weights, {"skill": skill, "pie": 100 - skill}, cost)
            weights_list = [weights["need"], weights["quality"], weights["cost"], skill,
                            cost["price"], cost["tax"], cost["move"]]
            shares = ui.ranking_shares(weights, skill, cost)["main"]
            rank_note = (f"Ranked {shares['need']:.0%} need fit (now + lasting), "
                         f"{shares['quality']:.0%} quality ({skill}% role skill, "
                         f"{100 - skill}% PIE), {shares['cost']:.0%} cost & availability.")
        else:
            w_default = None
            rank_note = ("Ranked 60% need fit, 30% quality, 10% cost (rebuild targets to "
                         "adjust the weights).")
        filters = st.container(key="ff-filters")
        f1, f2, f3 = filters.columns([5, 4, 3], gap="medium")
        tiers = sorted(t["price_tier"].dropna().unique())
        routes = sorted(t["route"].dropna().unique())
        sal_top = float(round(t["cap_hit"].max() / 1e6 + 0.5))
        pick_tiers = f1.pills("Price", tiers, selection_mode="multi",
                              default=tf.decode_price(qp.get("price"), tiers),
                              format_func=lambda s: s[2:], key=f"price_{team}") or []
        pick_routes = f2.pills("How", routes, selection_mode="multi",
                               default=tf.decode_how(qp.get("how"), routes),
                               key=f"how_{team}") or []
        max_sal = f3.slider("Max salary ($M)", 0.0, sal_top,
                            tf.decode_maxsal(qp.get("maxsal"), sal_top, sal_top), 0.5,
                            key=f"maxsal_{team}")
        all_targets = tf.league_targets()
        demand = tf.demand_counts(all_targets)
        ts_on = filters.toggle("Team-specific: favor players fewer teams are chasing",
                          value=qp.get("ts") == "1", key=f"ts_{team}",
                          help="Moves players who are top-10 targets for many teams down a "
                               "little, so the list is more this team's own. Only the order "
                               "changes; nobody is added or removed.") if len(demand) else False
        t = t[t["price_tier"].isin(pick_tiers) & t["route"].isin(pick_routes)
              & (t["cap_hit"] <= max_sal * 1e6)]
        t = tf.order_targets(t, demand, tf.own_top_ids(b.targets), ts_on)
        url_state = tf.encode_state(pick_tiers, tiers, pick_routes, routes, max_sal, sal_top,
                                    weights_list, w_default)
        if ts_on:
            url_state["ts"] = "1"
        n2w = int(t["route"].eq("two-way slot").sum())
        st.caption(f"{len(t)} realistic players"
                   + (f" ({n2w} would come in on a two-way slot; they're in the full table, "
                      "not the cards)" if n2w else "")
                   + f". {rank_note} Click a card for the full view.")
        st.html('<div class="ff">' + ui.cards(
            t, team_ids, need_labels, 8,
            href=lambda r: tf.player_link(team, r.get("nba_player_id"), "targets", url_state))
            + "</div>")
        with st.expander(f"All {len(t)} players"):
            st.dataframe(targets_table(tf.targets_view(t), t), hide_index=True, width="stretch",
                         height=520, column_config=TARGET_COLS)
        if len(demand):
            with st.expander("Most in demand across the league"):
                st.dataframe(demand_table(tf.most_in_demand(all_targets)), hide_index=True,
                             width="stretch", column_config=DEMAND_COLS)
                st.caption("Players in the most teams' top 10 (default ranking). Many teams "
                           "need the same thing, often a cheap rim protector, and only one "
                           "team can get each player.")

    with tab_big:
        if is_seller:
            tname = tf.team_name(team)
            st.caption(f"{tname} is selling, so this tab shows its players that other teams' "
                       "lists include, not players to buy. These are the model's fits, not "
                       "reported trade interest. Every list is that team's default list (the "
                       "filters and weights on this page don't change it). Click a name for "
                       "his full view.")

            def own_href(r):
                pid = r.get("nba_player_id")
                return (tf.player_link(team, pid, "calls", url_state)
                        if tf.find_player(calls_pool, pid) is not None else "")

            def section(title, note):
                st.html(ui.CALL_CSS + f'<div class="ff"><div class="callsec"><h3>{title}</h3>'
                        "</div></div>")
                st.caption(note)

            section("Stars", "Core players aged 26 and older on other teams' Big swings "
                    "lists (contenders and middle teams where he covers a thin spot and a "
                    "package passes the cap checks). #n is his place in that team's Big "
                    "swings list; click a team to see him there.")
            if len(star_calls):
                st.html(ui.CALL_CSS + '<div class="ff">' + ui.call_cards(
                    star_calls, team_ids, href=own_href,
                    team_href=lambda buyer, r: tf.player_link(
                        buyer, r.get("nba_player_id"), "swings", {}),
                    team_label=tf.team_name, n=len(star_calls), list_name="Big swings list",
                    price=tf.STAR_PRICE_TEXT, price_note=tf.STAR_PRICE_NOTE,
                    count=lambda r: (f"On {int(r['n_teams'])} other team"
                                     f"{'s' if int(r['n_teams']) != 1 else ''}' Big swings "
                                     f"list{'s' if int(r['n_teams']) != 1 else ''}"))
                    + "</div>")
                with st.expander("Stars as a table"):
                    st.dataframe(tf.calls_table(star_calls, "Big swings lists"),
                                 hide_index=True, width="stretch", column_config=CALL_COLS)
            else:
                st.caption(f"No {tname} player is on another team's Big swings list.")

            section("Help now", "Players in other teams' top 10 targets. #n is where that "
                    "team ranks him; click a team to see him on its list.")
            if len(calls):
                st.html(ui.CALL_CSS + '<div class="ff">' + ui.call_cards(
                    calls, team_ids, href=own_href,
                    team_href=lambda buyer, r: tf.player_link(
                        buyer, r.get("nba_player_id"), "targets", {}),
                    team_label=tf.team_name, n=len(calls)) + "</div>")
                with st.expander("Help now as a table"):
                    st.dataframe(tf.calls_table(calls), hide_index=True, width="stretch",
                                 column_config=CALL_COLS)
            else:
                st.caption(f"No other team has a {tname} player in its top 10 targets.")

            section("Upside", "Young players on other teams' upside lists. Nearly every team "
                    "lists prospects like these, so the count shows broad eligibility, not "
                    "strong demand.")
            if len(upside_calls):
                st.html(ui.CALL_CSS + '<div class="ff">'
                        + ui.upside_call_cards(upside_calls, team_ids, own_href) + "</div>")
            else:
                st.caption(f"No {tname} player is on another team's upside list.")
        elif len(swings):
            st.caption("Sellers' core players aged 26 and older who cover one of this team's "
                       "thin spots, with a package that passes the cap checks built into this tool "
                       "(up to 4 players; rotation players "
                       "and keepers can go in a deal this size). 'Could be moved' and 'Hard "
                       "to pry loose' are the model's assumptions from the seller's posture "
                       "and the player's age (hover the label), not reported availability. "
                       "Price is a real asset: firsts or young players. Click a card for the "
                       "full view.")
            st.html('<div class="ff">' + ui.cards(
                swings, team_ids, need_labels, 8,
                href=lambda r: tf.player_link(team, r.get("nba_player_id"), "swings",
                                              url_state)) + "</div>")
            with st.expander(f"All {len(swings)} players"):
                st.dataframe(targets_table(tf.targets_view(swings), swings), hide_index=True,
                             width="stretch", column_config=TARGET_COLS)
        else:
            st.info("No seller's core player both fits a thin spot here and can be matched "
                    "under this team's apron line.")

    with tab_up:
        st.caption("Young players not getting minutes on bad teams: on a seller (.400 or worse), "
                   "out of the rotation. Ranked 30% youth, 30% draft pedigree, 20% cheap years, "
                   "20% talent signs. This season's rookies and recent top-10 picks are left out. "
                   "Click a card for the full view.")
        if len(b.upside):
            st.html(ui.css(team) + '<div class="ff">' + ui.upside_cards(
                b.upside, team_ids, 6,
                href=lambda r: tf.player_link(team, r.get("nba_player_id"), "upside", url_state))
                + "</div>")
            with st.expander(f"All {len(b.upside)} players"):
                st.dataframe(upside_table(tf.upside_view(b.upside), b.upside), hide_index=True,
                             width="stretch", height=520, column_config=UPSIDE_COLS)
        else:
            st.info("No young players out of the rotation on sellers right now.")

else:
    # for a targets pop-up opened from a link while the Team page shows
    t = tf.targets_from_url(b.targets, qp, tf.demand_counts(tf.league_targets()))

# Keep the URL in step with the page, so a reload (or a shared link) comes back the same.
nav_slot.html(ui.css(team) + ui.TEAM_CSS + '<div class="ff">' + ui.page_nav(
    team, page, url_state,
    switch=ui.team_picker(standings, team) if len(standings) and tf.league_ready() else "")
    + "</div>")
_keep = {k: qp[k] for k in ("player", "list") if k in qp}
qp.from_dict({"team": team, **({"page": page} if page != "targets" else {}), **url_state,
              **_keep})


# ---------------------------------------------------------------- player pop-up (h3)
POOLS = {"targets": ("Targets", t), "upside": ("Upside bets", b.upside),
         "swings": ("Big swings", swings),
         "roster": ("Roster", roster_pool),
         "calls": ("Who could call", calls_pool)}


def _set_player(kind, pid):
    st.session_state["popup_for"] = (team, kind, str(pid))
    st.query_params["player"] = str(pid)
    st.query_params["list"] = kind


def _move(kind, names_ids, delta):
    cur = st.session_state["popup_for"][2]
    _set_player(kind, tf.step(names_ids, cur, delta))


def _close():
    st.session_state["popup_for"] = None
    for k in ("player", "list"):
        if k in st.query_params:
            del st.query_params[k]


def dialog_bar(kind, ids, pos, n, name, where):
    """h7z: Prev, the player and his place in the list, Next and Close, pinned to the top of
    the pop-up while it scrolls (Streamlit's own close button stays where it is)."""
    bar = st.container(key="ff-dlgbar")
    c = bar.columns([1.3, 5, 1.3, 1.1], vertical_alignment="center")
    c[0].button("← Prev", on_click=_move, args=(kind, ids, -1), width="stretch")
    c[1].html(f'<div class="barname"><b>{ui.esc(name)}</b>'
              f'<span>{pos + 1} of {n} · {ui.esc(where)}</span></div>')
    c[2].button("Next →", on_click=_move, args=(kind, ids, 1), width="stretch")
    c[3].button("Close", width="stretch", key="ff_dlg_close", on_click=_close)


def roster_body(kind, pool, ids, pos, row):
    """A player on the team's own roster: no deal, so percentiles and season stats."""
    dialog_bar(kind, ids, pos, len(pool), row["player_name"],
               f"{tf.team_name(team)} roster" if kind == "roster" else POOLS[kind][0].lower())
    st.html(ui.css(team) + ui.TEAM_CSS + ui.DIALOG_CSS + '<div class="ff">'
            + ui.roster_profile(row, team, tf.team_name(team), team_ids,
                                tf.short_through(row.get("through"))) + "</div>")
    p_pct, p_stats = st.tabs(["Percentiles", "Season stats"])
    with p_pct:
        show_percentiles(row.get("nba_player_id"))
    with p_stats:
        show_season_stats(row.get("nba_player_id"))


def show_percentiles(ppid):
    """Role scores (0-100), then every skill number as a percentile; position by default."""
    rs = tf.role_scores()
    r = tf.role_score_row(rs, ppid)
    if r is not None:
        from src.role_scores import role_rows
        st.html(ui.css(team) + ui.TEAM_CSS + ui.DIALOG_CSS + '<div class="ff">'
                + '<p class="secthead">Role scores</p>' + ui.pct_legend()
                + ui.role_bars(role_rows(r), tf.evidence_note(r)) + "</div>")
        st.caption("Role scores, 0-100: how much of the job he does times how well, against "
                   "the players who usually do it (bigs for rim protection, guards and "
                   "wings for point-of-attack, everyone for creation and shooting). "
                   "80+ strong, 65-79 clear, 45-64 supporting. Three seasons, this one "
                   "counting most; small samples are pulled toward the position average.")
    st.html(ui.css(team) + ui.DIALOG_CSS + '<div class="ff"><p class="secthead">Skill '
            'percentiles</p>' + ("" if r is not None else ui.pct_legend()) + "</div>")
    groups = tf.position_groups(rs)
    mine = groups.get(int(float(ppid))) if groups is not None and pd.notna(ppid) else None
    within = True
    if isinstance(mine, str):
        pick = st.segmented_control("Compare with", [f"{mine.title()}s", "All players"],
                                    default=f"{mine.title()}s", key=f"cmp_{ppid}")
        within = pick != "All players"
    rows = tf.percentile_rows(ppid, tf.skills(), tf.minutes_now(), groups=groups,
                              within=within)
    st.html(ui.css(team) + ui.TEAM_CSS + '<div class="ff">' + ui.percentile_bars(rows)
            + "</div>")
    if rows:
        who = f"{mine}s" if within and isinstance(mine, str) else "league players"
        st.caption(f"Percentile among {who} with {tf.MIN_MINUTES}+ minutes this season; "
                   "100 is best (for turnovers, points allowed and opponents' rim FG%, "
                   "lower is better, so the scale is flipped). Shooting and efficiency "
                   "numbers need enough attempts to be ranked: greyed rows don't have them. "
                   "Hover a bar for the exact value.")


SEASON_COLS = {
    "GP": st.column_config.NumberColumn("GP", format="%d", help="Games played"),
    **{c: st.column_config.NumberColumn(c, format="%.1f", help=h) for c, h in (
        ("MPG", "Minutes per game (actual)"), ("PTS", "Points per game"),
        ("REB", "Rebounds per game"), ("AST", "Assists per game"), ("STL", "Steals per game"),
        ("BLK", "Blocks per game"), ("TOV", "Turnovers per game"),
        ("3PA", "Three-point attempts per game"))},
    **{c: st.column_config.NumberColumn(c, format="%.1f%%", help=h) for c, h in (
        ("FG%", "Field-goal percentage"), ("3P%", "Three-point percentage"),
        ("FT%", "Free-throw percentage"), ("TS%", "True shooting percentage"))},
    "+/-": st.column_config.NumberColumn("+/-", format="%+.1f",
                                         help="Plus-minus per game"),
}


def show_season_stats(ppid):
    stats = tf.season_stats()
    lines = tf.season_lines(stats, ppid)
    if not len(stats):
        st.info("No season stats yet: run `python -m src.season_stats`.")
    elif len(lines):
        st.dataframe(lines, hide_index=True, width="stretch", column_config=SEASON_COLS)
        st.caption("Per game, from NBA.com. Shooting percentages are from the totals.")
    else:
        st.info("No NBA games this season or last.")


def row_detail(row, roles) -> dict:
    """Overview fields from the pop-up's own row, for players who aren't in the team's
    trade-target file (the Big swings list). Display only: the same wording as
    tf.player_detail, from values the row already carries."""
    def txt(x):
        return x if isinstance(x, str) and x.strip() and x != "nan" else ""
    r = roles[roles["player_id"] == row.get("nba_player_id")]
    r = r.iloc[0] if len(r) else pd.Series(dtype=object)
    n_pk = row.get("n_packages")
    tier = txt(row.get("price_tier"))[2:]
    why = "; ".join(x for x in (txt(row.get("star_tier")), txt(row.get("star_reason"))) if x)
    big = txt(row.get("star_price"))
    return {
        "team": f"{tf.team_name(row['team_slug'])} ({row.get('team_record', '')})",
        "contract": f"{tf.money(row['cap_hit'])} this season",
        "tradable": (f"from {row['available_from']}" if txt(row.get("available_from"))
                     else "yes"),
        "price": tier + (f": {row['tier_reasons']}" if txt(row.get("tier_reasons")) else ""),
        "big_price": big + (f" ({why})" if why else "") if big else "",
        "route": tf.how_text(row.get("route"), row.get("send_out"),
                             txt(row.get("uses_keep")), txt(row.get("now_option"))),
        "packages": (f"{int(n_pk)} package(s) passing the tool's implemented cap checks before the deadline"
                     + (f"; others: {row['other_packages']}"
                        if txt(row.get("other_packages")) else ""))
        if pd.notna(n_pk) and n_pk else "",
        "tax": tf.tax_text(row.get("tax_change")),
        "roster": txt(row.get("roster_note")),
        "minutes": (f"{row['mpg_now']:.1f} mpg this season" if pd.notna(row.get("mpg_now"))
                    else "no minutes this season"),
        "minutes_last": (f"{row['mpg_last']:.1f} mpg last season"
                         if pd.notna(row.get("mpg_last")) else ""),
        "offense": f"{r.get('off_primary', '—')}"
                   + (f" / {r['off_secondary']}" if txt(r.get("off_secondary")) else "")
                   + (f" ({r['off_evidence']})" if txt(r.get("off_evidence")) else ""),
        "defense": f"{r.get('def_primary', '—')}"
                   + (f" ({r['def_evidence']})" if txt(r.get("def_evidence")) else ""),
    }


def player_body(kind: str):
    label, pool = POOLS[kind]
    ids = [str(int(x)) for x in pd.to_numeric(pool["nba_player_id"], errors="coerce").dropna()]
    if st.session_state.get("popup_for") is None:     # Close was clicked: rerun the page shut
        st.rerun()
    pid = st.session_state["popup_for"][2]
    pos = tf.find_player(pool, pid)
    if pos is None:
        st.warning("This player isn't in the list any more (check the filters).")
        return
    row = pool.iloc[pos]
    if kind in ("roster", "calls"):          # this team's own player: no deal to show
        return roster_body(kind, pool, ids, pos, row)
    dialog_bar(kind, ids, pos, len(pool), row["player_name"], label.lower())
    st.html(ui.css(team) + ui.TEAM_CSS + ui.DIALOG_CSS + '<div class="ff">'
            + ui.profile_header(row, kind, team_ids, need_labels,
                                tf.team_name(row["team_slug"])) + "</div>")
    name, ppid = row["player_name"], row.get("nba_player_id")
    p_over, p_pct, p_stats, p_trade = st.tabs(
        ["Overview", "Percentiles", "Season stats", "If this trade happens"])
    with p_over:
        d = tf.player_detail(b, name) or (row_detail(row, b.roles) if kind == "swings"
                                           else {})
        if d:
            st.html(ui.css(team) + ui.DIALOG_CSS + '<div class="ff">'
                    + ui.overview_panels(d, tf.team_name(team)) + "</div>")
        else:
            st.caption("No details for this player.")
    with p_pct:
        show_percentiles(ppid)
    with p_stats:
        show_season_stats(ppid)
    with p_trade:
        prev = tf.trade_preview(b, row, roster)
        if prev["missing_out"]:
            st.warning("Not on the current roster, so not removed: "
                       + ", ".join(prev["missing_out"]))
        how = ui.how_line(row)
        if how:
            st.markdown(f"**The deal:** {how}")
        if prev["fills"]:
            st.markdown("**Thin spots it covers:** " + ", ".join(ui.short(f) for f in prev["fills"]))
        if ui.loses_row(row):
            st.markdown(f"**What leaves with the package:** {ui._text(row.get('loses'))}")
        buyer_col, seller_col = st.columns(2)
        for col, who, mins, cov_txt in (
                (buyer_col, tf.team_name(team), row.get("minutes_change"),
                 row.get("coverage_change")),
                (seller_col, tf.team_name(row["team_slug"]), row.get("seller_minutes"),
                 row.get("seller_change"))):
            part = f'<p class="tsub">{ui.esc(who)}</p>'
            if ui._text(mins):
                part += ('<p class="tnote">Estimated rotation minutes a night (model), '
                         'now → after</p>' + ui.minutes_table(mins))
            if ui._text(cov_txt):
                part += ('<p class="tnote">Role coverage, minutes a night (model), '
                         'now → after</p>' + ui.coverage_table(cov_txt))
            col.html(ui.css(team) + ui.DIALOG_CSS + '<div class="ff">' + part + "</div>")
        st.caption("Estimated minutes, not a coaching prediction. Both teams start from the "
                   "same 240-minute rotation the thin spots above use. Players leaving drop "
                   "out; a new player starts at his minutes on his old team; the rest of the "
                   "rotation, new players included, gives up or picks up minutes, same "
                   "position first, nobody raised above 34 or more than 8 over his own. "
                   "'Expanded role' marks a new player projected 5+ minutes above his old "
                   "role. Coverage = minutes x role credit; tiers use today's league "
                   "cutoffs.")
        warn = ui.thin_warning(row)
        if warn:
            st.warning(warn)
        st.html(ui.css(team) + ui.TEAM_CSS + '<div class="ff">'
                + ui.trade_preview(prev, tf.team_name(team), tf.team_name(row["team_slug"]))
                + "</div>")
        st.caption("Money uses this season's salaries: incoming minus outgoing. The roster "
                   "tables show this season's minutes per game, as they are now (Season "
                   "MPG, actual), not the model's estimated rotation minutes above.")


_kind = qp.get("list", "targets")
_pid = qp.get("player")
if _pid and _kind in POOLS:
    if st.session_state.get("popup_for") != (team, _kind, str(_pid)):
        st.session_state["popup_for"] = (team, _kind, str(_pid))
        _opts = {"width": "large"}
        if "on_dismiss" in inspect.signature(st.dialog).parameters:
            _opts["on_dismiss"] = _close      # closing the pop-up clears ?player from the URL
        st.dialog(f"{tf.team_name(team)}: {POOLS[_kind][0].lower()}", **_opts)(player_body)(
            _kind)

# ---------------------------------------------------------------- team page
if page == "team":
    st.html(ui.css(team) + ui.TEAM_CSS + ui.PANEL_CSS + '<div class="ff">'
            + ui.standings_strip(tf.standings_window(standings, team), team) + "</div>")
    if len(roster):
        values = tf.pick_values()
        if len(values):
            ps = tf.pick_summary(values, team)
            picks_note = (f"{ps['firsts']} firsts, {ps['seconds']} seconds likely; "
                          f"{ps['tradable_firsts']} firsts tradable now")
            picks_html = ui.pick_grid(tf.pick_cells(values, team), team, team_ids, 2027, 2033)
        else:
            picks_note, picks_html = "", "<p>Pick values aren't built yet.</p>"
        st.html(ui.css(team) + ui.TEAM_CSS + ui.PANEL_CSS + '<div class="ff">' + ui.roster_panel(
            tf.roster_groups(roster),
            href=lambda r: tf.player_link(team, r.get("player_id"), "roster",
                                         {"page": "team", **url_state}),
            through=lambda r: tf.short_through(r.get("through")),
            picks_html=picks_html, picks_note=picks_note) + "</div>")
    else:
        st.info("No contracts found for this team.")
    sell = tf.could_sell_view(team, all_swings)
    if len(sell):
        st.html('<div class="ff"><h2>Could sell</h2></div>')
        st.dataframe(sell, hide_index=True, width="stretch")
        st.caption("Core players (big contract or top-3 minutes) aged 26 and older on a "
                   "seller. 'Could be moved' (30 and older) and 'Hard to pry loose' (26-29) are "
                   "model assumptions, not reported availability. "
                   "'Teams it fits': contenders and middle teams where he covers a thin spot "
                   "and a package passes the cap checks built into this tool. Descriptive, not a prediction: at the 2025-26 "
                   "deadline sellers moved 3 of 8 core players aged 30+ and none younger.")
    with st.expander("Full roster table"):
        if len(roster):
            rt = tf.roster_table(roster)
            if "Salary" in rt:
                rt = rt.assign(Salary=_millions(roster["cap_hit"]).to_numpy())
                rt.insert(rt.columns.get_loc("Salary") + 1, "Contract",
                          ["Two-way" if tw else "Standard" for tw in roster["two_way"]])
            st.dataframe(rt, hide_index=True, width="stretch", column_config={
                "Player": _TC("Player", pinned=True),
                **{c: _NC(c, format="%.1f", help=h) for c, h in (
                    ("MPG", "Minutes per game this season (actual)"),
                    ("PTS", "Points per game"), ("REB", "Rebounds per game"),
                    ("AST", "Assists per game"))},
                "Salary": _NC("Salary", format="$%.1fM",
                              help="This season's cap hit (empty for two-way contracts)"),
                "Contract": _TC("Contract", help="Two-way contracts don't count against "
                                "the cap or the 15-man roster"),
                "Signed through": _TC("Signed through", width="medium"),
                "Injury": _TC("Injury", width="medium")})
            st.caption("Per game, this season (NBA.com). Salary and contract from Spotrac, "
                       "injuries from ESPN. Trade status: who packages may use. Automatic tiers "
                       "(top minutes, near-max deals, recent high picks) except OKC's, which come "
                       "from data/manual/okc_keep_tiers.csv.")
    with st.expander("Full standings"):
        if len(standings):
            st.html(ui.css(team) + ui.TEAM_CSS + '<div class="ff">'
                    + ui.standings_tables(standings, team) + "</div>")
            st.caption("Posture: contender, middle or seller from games behind the play-in "
                       "line, point differential and payroll (tax payers aren't sellers), "
                       "plus a few set by hand (data/manual/team_posture.csv).")
        else:
            st.info("No standings file yet: run `python -m src.current_season`.")

    with st.expander("Cap details and trade exceptions"):
        c = st.columns(3)
        c[0].metric("Over 1st apron", tf.money(bud["over_first_apron"]),
                    help="Above the first apron: incoming salary can be at most 100% of outgoing.")
        c[1].metric("Tax per extra $1M", tf.money(bud["tax_per_extra_million"]))
        c[2].metric("Roster", bud["roster"])
        if len(b.exceptions):
            ex = b.exceptions[["label", "amount", "expires", "notes"]].rename(columns={
                "label": "Exception", "amount": "Amount", "expires": "Expires",
                "notes": "Notes"})
            st.dataframe(ex.assign(Amount=_millions(ex["Amount"])), hide_index=True,
                         width="stretch", column_config={
                             "Exception": _TC("Exception", width="large"),
                             "Amount": _NC("Amount", format="$%.2fM",
                                           help="Salary the exception can absorb"),
                             "Expires": _TC("Expires"), "Notes": _TC("Notes", width="large")})
        else:
            st.caption("No trade exceptions.")


# ---------------------------------------------------------------- how it works
if page == "about":
    from src.about import about_text
    _about = about_text(b.as_of)
    _heads = re.findall(r"^### (.+)$", _about, flags=re.M)
    with st.container(key="ff-about"):
        st.html('<nav class="aboutnav" aria-label="Sections">' + "".join(
            f'<a href="#{ui.anchor_id(h)}">{ui.esc(h)}</a>' for h in _heads) + "</nav>")
        st.markdown(_about)
