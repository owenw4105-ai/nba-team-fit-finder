"""Look and feel for the Fit Finder app: team colors, player headshots, short labels, and the
HTML for the team header, need tags and target cards. Pure functions returning HTML strings,
so the same pieces render in Streamlit (``st.html``) and in a static mockup.

Images come from NBA.com's public image links (Owen OK'd 2026-12-06); the viewer's browser
loads them. If an image doesn't load, the card shows the player's initials on his team
color instead.

Team colors are a hand-entered table (approximate official primaries/secondaries); edit
``TEAM_COLORS`` to change one.
"""
from __future__ import annotations

import html
import re

import pandas as pd

HEADSHOT = "https://cdn.nba.com/headshots/nba/latest/260x190/{pid}.png"
LOGO = "https://cdn.nba.com/logos/nba/{tid}/global/L/logo.svg"

# slug -> (abbreviation, primary, secondary)
TEAM_COLORS = {
    "atlanta-hawks": ("ATL", "#C8102E", "#FDB927"),
    "boston-celtics": ("BOS", "#007A33", "#BA9653"),
    "brooklyn-nets": ("BKN", "#000000", "#777D84"),
    "charlotte-hornets": ("CHA", "#1D1160", "#00788C"),
    "chicago-bulls": ("CHI", "#CE1141", "#000000"),
    "cleveland-cavaliers": ("CLE", "#860038", "#FDBB30"),
    "dallas-mavericks": ("DAL", "#00538C", "#B8C4CA"),
    "denver-nuggets": ("DEN", "#0E2240", "#FEC524"),
    "detroit-pistons": ("DET", "#C8102E", "#1D42BA"),
    "golden-state-warriors": ("GSW", "#1D428A", "#FFC72C"),
    "houston-rockets": ("HOU", "#CE1141", "#000000"),
    "indiana-pacers": ("IND", "#002D62", "#FDBB30"),
    "la-clippers": ("LAC", "#C8102E", "#1D428A"),
    "los-angeles-lakers": ("LAL", "#552583", "#FDB927"),
    "memphis-grizzlies": ("MEM", "#5D76A9", "#12173F"),
    "miami-heat": ("MIA", "#98002E", "#F9A01B"),
    "milwaukee-bucks": ("MIL", "#00471B", "#EEE1C6"),
    "minnesota-timberwolves": ("MIN", "#0C2340", "#78BE20"),
    "new-orleans-pelicans": ("NOP", "#0C2340", "#C8102E"),
    "new-york-knicks": ("NYK", "#006BB6", "#F58426"),
    "oklahoma-city-thunder": ("OKC", "#007AC1", "#EF3B24"),
    "orlando-magic": ("ORL", "#0077C0", "#C4CED4"),
    "philadelphia-76ers": ("PHI", "#006BB6", "#ED174C"),
    "phoenix-suns": ("PHX", "#1D1160", "#E56020"),
    "portland-trail-blazers": ("POR", "#E03A3E", "#000000"),
    "sacramento-kings": ("SAC", "#5A2D81", "#63727A"),
    "san-antonio-spurs": ("SAS", "#000000", "#C4CED4"),
    "toronto-raptors": ("TOR", "#CE1141", "#000000"),
    "utah-jazz": ("UTA", "#3E2680", "#000000"),
    "washington-wizards": ("WAS", "#002B5C", "#E31837"),
}

SHORT = {
    "Primary creator": "Lead creator",
    "Offensive hub (high usage)": "High-usage hub",
    "Secondary creator": "Secondary creator",
    "Post hub": "Post scorer",
    "Movement shooter": "Movement shooter",
    "Spot-up spacer": "Spot-up shooter",
    "Stretch big": "Stretch big",
    "Roll / lob big": "Roll-and-lob big",
    "Slasher / cutter": "Slasher",
    "Connector": "Connector",
    "Point-of-attack defender (guards top options)": "Guards top scorers",
    "Rim protector (blocks + 2PT contests)": "Rim protector",
    "Active hands (deflections + steals, easier assignments)": "Active hands",
    "Perimeter contester (3PT contests)": "Contests threes",
    "Mobile big (contests out to the arc)": "Switchable big",
    "Back-line helper / rebounder": "Help-side big",
    # first part of a label, as used in the skill text ("Point-of-attack defender 84%")
    "Point-of-attack defender": "Guards top scorers", "Rim protector": "Rim protector",
    "Active hands": "Active hands", "Perimeter contester": "Contests threes",
    "Mobile big": "Switchable big", "Offensive hub": "High-usage hub",
    # checklist needs
    "engine": "Lead creator", "creators": "Creators", "shooters": "Shooters", "bigs": "Bigs",
    "rim_protector": "Rim protector", "perimeter_defenders": "Perimeter defense",
}
NO_ROLE = {"Not enough data", "No standout activity", "Role player (no clear role)", ""}
PRICE = {"1": "Minimum", "2": "1–2 seconds", "3": "Several seconds", "4": "Protected 1st",
         "5": "Real asset"}
# step g2: what the buyer adds on top of salary matching (src.comparables)
SWEETENER = {"none": "No pick", "cash": "Cash", "1 second": "+ a 2nd",
             "2+ seconds": "+ two 2nds", "first": "+ a 1st"}
PLAUSIBILITY_CLASS = {"Conventional": "conv", "Aggressive": "aggr", "Stretch": "stretch"}

_LABELS = sorted((k for k in SHORT if k[0].isupper()), key=len, reverse=True)


def esc(x) -> str:
    return html.escape("" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x))


def short(label) -> str:
    return SHORT.get(str(label), str(label)) if isinstance(label, str) else ""


def split_roles(role) -> list[str]:
    """'Spot-up spacer / Movement shooter' -> ['Spot-up shooter', 'Movement shooter'].
    (Role names contain ' / ' themselves, so split on the known names, not on slashes.)"""
    if not isinstance(role, str) or role in NO_ROLE:
        return []
    out, rest = [], role
    while rest:
        for lab in _LABELS:
            if rest.startswith(lab):
                out.append(SHORT[lab])
                rest = rest[len(lab):].lstrip(" /")
                break
        else:
            out.append(rest)
            break
    return [r for r in out if r not in NO_ROLE]


def colors(slug: str) -> tuple[str, str, str]:
    return TEAM_COLORS.get(slug, ("", "#3A4250", "#9AA3AF"))


def tint(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _lum(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio between two hex colors (1 to 21)."""
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def readable(hex_color: str, against: str = "#FFFFFF", ratio: float = 4.5) -> str:
    """The team color, darkened just enough for small text on (or white text over) it to
    reach the contrast ratio. Unchanged for every team color that already passes."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    out = "#" + h.upper()
    while contrast(out, against) < ratio and any(rgb):
        rgb = [max(0, int(v * 0.96)) for v in rgb]
        out = "#" + "".join(f"{v:02X}" for v in rgb)
    return out


def initials(name: str) -> str:
    parts = [p for p in re.split(r"\s+", str(name)) if p and p[0].isalpha()]
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper() if parts else "?"


def short_name(name: str) -> str:
    """'Kenrich Williams' -> 'K. Williams' (for package lines)."""
    parts = str(name).split()
    return f"{parts[0][0]}. {' '.join(parts[1:])}" if len(parts) > 1 else str(name)


def money(x) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"${abs(x) / 1e6:.1f}M" if abs(x) >= 1e5 else f"${abs(x):,.0f}"


# --- CSS ------------------------------------------------------------------------------------

FONTS = ("@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700"
         "&family=Source+Sans+3:wght@400;600&display=swap');")


def css(team_slug: str, fonts: str = FONTS) -> str:
    _, prim, sec = colors(team_slug)
    prim = readable(prim)
    return f"""<style>{fonts}
.ff {{ --team:{prim}; --team2:{sec}; --ink:#1B1F27; --muted:#5B6472; --line:#E3E6EB;
  --paper:#FFFFFF; --wash:#F3F5F8; --panel:rgba(128,128,128,.07);
  --rule:rgba(128,128,128,.28); font-family:'Source Sans 3',system-ui,sans-serif;
  color:inherit; font-size:16px; line-height:1.45; }}
.ff .card {{ color:var(--ink); }}
.ff h1,.ff h2,.ff .num,.ff .name {{ font-family:'Barlow Condensed','Arial Narrow',sans-serif; }}
.ff .band {{ display:grid; grid-template-columns:auto 1fr auto; gap:20px; align-items:center;
  background:var(--team); color:#fff; padding:18px 24px; border-radius:6px;
  border-bottom:6px solid var(--team2); }}
.ff .band .logo {{ width:76px; height:76px; background:#fff center/62px no-repeat;
  border-radius:50%; }}
.ff .band h1 {{ font-size:44px; line-height:1; margin:0; font-weight:700; color:#fff; }}
.ff .band .sub {{ margin-top:6px; opacity:.95; font-size:16px; }}
.ff .badge {{ display:inline-block; padding:1px 9px; border-radius:999px; font-weight:600;
  font-size:14px; background:rgba(255,255,255,.2); margin-left:8px; }}
.ff .band .sub .more {{ margin-left:14px; font-size:15px; white-space:nowrap; }}
.ff .band .sub .more b {{ font-weight:600; }}
.ff .stats {{ display:flex; gap:28px; text-align:right; }}
.ff .stats .num {{ font-size:36px; font-weight:600; line-height:1; }}
.ff .stats .lab {{ font-size:14px; opacity:.9; }}
.ff h2 {{ font-size:28px; font-weight:600; line-height:1.1; margin:4px 0 12px;
  padding-bottom:6px; border-bottom:1px solid var(--rule); color:inherit; }}
.ff .section {{ background:var(--panel); border-radius:6px; padding:14px 18px 12px; }}
.ff .needs {{ display:grid; grid-template-columns:1fr 1fr; gap:32px; }}
.ff .needs h3 {{ font-size:15px; font-weight:600; margin:0 0 4px; opacity:.75; }}
.ff .need {{ display:grid; grid-template-columns:160px 1fr 200px; gap:12px;
  align-items:center; padding:5px 0 4px; border-bottom:1px solid var(--rule); }}
.ff .need:last-child {{ border-bottom:0; }}
.ff .need .bar {{ height:8px; background:rgba(128,128,128,.2); border-radius:4px;
  overflow:hidden; }}
.ff .need .bar span {{ display:block; height:100%; background:var(--team); }}
.ff .need .when {{ font-size:14px; opacity:.8; text-align:right; }}
.ff .need .who {{ grid-column:1 / -1; font-size:14px; opacity:.8; margin-top:-4px;
  line-height:1.35; }}
.ff .need.moderate .bar span {{ opacity:.45; }}
.ff .needs .need {{ grid-template-columns:minmax(150px,1.3fr) 1fr minmax(150px,1fr); }}
.ff .tierb {{ font-size:13px; font-weight:600; padding:0 7px; border-radius:9px;
  margin-left:6px; white-space:nowrap; display:inline-block; background:rgba(180,35,24,.12); color:#B42318; }}
.ff .tierb.moderate {{ background:rgba(128,128,128,.18); color:inherit; opacity:.85; }}
.ff .need .teamstat {{ font-style:normal; }}
.ff .row.loses {{ color:var(--muted); }}
.ff .row.loses b {{ color:var(--ink); }}
.ff .lowconf {{ font-size:13px; margin-left:6px; opacity:.7; font-style:italic;
  white-space:nowrap; }}
.ff .keyline {{ font-size:14px; opacity:.75; margin-top:8px; }}
.ff .cards {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr));
  gap:16px; }}
.ff .card {{ display:flex; flex-direction:column; height:100%; background:var(--paper);
  border:1px solid var(--line); border-top:4px solid var(--seller); border-radius:6px;
  overflow:hidden; }}
.ff .card .top {{ display:grid; grid-template-columns:120px minmax(0,1fr); }}
.ff .card .shot {{ position:relative; background:var(--seller-tint); min-height:108px; }}
.ff .card .shot .ini {{ position:absolute; inset:0; display:flex; align-items:center;
  justify-content:center; font-family:'Barlow Condensed',sans-serif; font-size:36px;
  font-weight:700; color:var(--seller); opacity:.6; }}
.ff .card .shot .head {{ position:absolute; inset:0; background-size:cover;
  background-position:center bottom; background-repeat:no-repeat; }}
.ff .card .id {{ padding:10px 12px 8px 14px; align-self:center; }}
.ff .card .tlogo {{ flex:0 0 18px; width:18px; height:18px; margin-right:-4px;
  background-size:contain; background-repeat:no-repeat; background-position:center; }}
.ff .card .rk {{ color:var(--seller); margin-right:7px; }}
.ff .card .body {{ flex:1; padding:10px 14px 12px; border-top:1px solid var(--line); }}
.ff .card .name {{ font-size:24px; font-weight:700; line-height:1.05; }}
.ff .card .meta {{ font-size:14px; color:var(--muted); display:flex; flex-wrap:wrap;
  gap:2px 10px; align-items:center; margin-top:4px; }}
.ff .tags {{ margin:0 0 6px; display:flex; flex-wrap:wrap; gap:5px; }}
.ff .tag {{ font-size:13px; font-weight:600; padding:1px 8px; border-radius:4px;
  background:#fff; border:1px solid #C9CED6; color:#3A414D; }}
.ff .tag.fit {{ background:var(--team); border-color:var(--team); color:#fff; }}
.ff .row {{ font-size:14px; margin-top:5px; line-height:1.4; }}
.ff .row b {{ font-weight:600; }}
.ff .card .foot {{ display:flex; align-items:baseline; gap:8px; padding:8px 14px;
  border-top:1px solid var(--line); background:#F8F9FB; }}
.ff .price {{ font-family:'Barlow Condensed',sans-serif; font-weight:600; font-size:19px;
  color:var(--ink); white-space:nowrap; }}
.ff .plaus {{ font-size:14px; font-weight:600; }}
.ff .plaus.conv {{ color:#1D6B3A; }} .ff .plaus.aggr {{ color:#8A5A00; }}
.ff .plaus.stretch {{ color:#B42318; }}
.ff .card .open {{ margin-left:auto; display:none; font-size:14px; font-weight:600; color:var(--ink);
  text-decoration:underline; text-underline-offset:3px; white-space:nowrap; }}
.ff a.cardlink .card .open {{ display:inline; }}
.ff .why {{ color:var(--muted); }}
.ff .q {{ display:flex; align-items:center; gap:8px; margin:2px 0 2px; font-size:14px; }}
.ff .q .bar {{ flex:0 0 80px; height:6px; background:#E6E9EE; border-radius:3px; }}
.ff .q .bar span {{ display:block; height:100%; border-radius:3px; background:var(--ink); }}
.ff .q > span {{ font-weight:600; }}
.ff a.cardlink {{ display:block; height:100%; color:inherit; text-decoration:none;
  border-radius:6px; }}
.ff a.cardlink .card {{ transition:box-shadow .12s; }}
.ff a.cardlink:hover .card, .ff a.cardlink:focus-visible .card {{
  box-shadow:0 0 0 2px var(--seller); }}
.ff a.cardlink:focus-visible {{ outline:none; }}
.ff a.cardlink:hover .open {{ color:var(--seller); }}
.ff .demand {{ font-size:14px; color:var(--muted); margin-top:5px; }}
.ff .warn {{ color:#B42318; font-size:14px; margin-top:5px; line-height:1.35;
  overflow-wrap:anywhere; }}
.ff .keep {{ color:#8A5A00; }}
.ff .deal {{ color:var(--muted); }}
.ff .deal b.conv {{ color:#1D6B3A; }} .ff .deal b.aggr {{ color:#8A5A00; }}
.ff .deal b.stretch {{ color:#B42318; }}
.ff .wbar {{ display:flex; height:12px; border-radius:6px; overflow:hidden;
  background:rgba(128,128,128,.15); margin:2px 0 6px; }}
.ff .wbar span {{ display:block; height:100%; }}
.ff .wbar .s0 {{ background:var(--team); }}
.ff .wbar .s1 {{ background:var(--team); opacity:.55; }}
.ff .wbar .s2 {{ background:var(--team); opacity:.25; }}
.ff .wleg {{ display:flex; flex-wrap:wrap; gap:4px 18px; font-size:14px; }}
.ff .wleg i {{ display:inline-block; width:10px; height:10px; border-radius:2px;
  background:var(--team); margin-right:6px; vertical-align:0; }}
.ff .wleg .s1 i {{ opacity:.55; }} .ff .wleg .s2 i {{ opacity:.25; }}
.ff .wleg b {{ font-weight:600; }}
.ff .wread {{ font-size:13px; opacity:.75; }}
.ff .wgroup {{ font-family:'Barlow Condensed',sans-serif; font-size:18px; font-weight:600;
  margin:0; }}
.ff table.fam {{ width:100%; border-collapse:collapse; font-size:14px; line-height:1.4;
  table-layout:fixed; }}
.ff table.fam th {{ text-align:left; font-weight:600; font-size:13px; opacity:.75;
  padding:6px 10px; border-bottom:1px solid var(--rule); vertical-align:bottom; }}
.ff table.fam td {{ padding:8px 10px; border-bottom:1px solid var(--rule);
  vertical-align:top; overflow-wrap:anywhere; }}
.ff table.fam tbody tr:nth-child(even) td {{ background:rgba(128,128,128,.045); }}
.ff table.fam .num {{ text-align:right; white-space:nowrap; font-family:inherit;
  font-variant-numeric:tabular-nums; }}
.ff table.fam td.fname {{ font-weight:600; }}
.ff .st {{ display:inline-block; font-size:13px; font-weight:600; padding:0 8px;
  border-radius:9px; white-space:nowrap; }}
.ff .st.need {{ background:rgba(180,35,24,.12); color:#B42318; }}
.ff .st.moderate {{ background:rgba(200,130,0,.14); color:#8A5A00; }}
.ff .st.ok {{ background:rgba(128,128,128,.14); color:inherit; opacity:.85; }}
.ff .st.nodata {{ background:transparent; border:1px dashed rgba(128,128,128,.6);
  color:inherit; opacity:.8; }}
.ff .lowc {{ display:block; font-size:12.5px; font-style:italic; opacity:.7; margin-top:3px; }}
@media (max-width:900px) {{
  .ff table.fam, .ff table.fam tbody, .ff table.fam tr {{ display:block; width:auto; }}
  .ff table.fam thead {{ display:none; }}
  .ff table.fam tr {{ padding:8px 0; border-bottom:1px solid var(--rule); }}
  .ff table.fam td, .ff table.fam td.num {{ display:flow-root; border:0;
    padding:2px 0 2px 9.5em; background:none !important; text-align:left;
    white-space:normal; }}
  .ff table.fam td::before {{ content:attr(data-l); float:left; width:9em;
    margin-left:-9.5em; opacity:.65; font-size:13px; font-weight:400; font-style:normal; }}
  .ff table.fam td:empty {{ display:none; }}
  .ff table.fam td.fname {{ padding-left:0; font-size:16px; }}
  .ff table.fam td.fname::before {{ content:none; }} }}
@media (max-width:1100px) {{ .ff .needs {{ grid-template-columns:1fr; gap:12px; }} }}
@media (max-width:760px) {{ .ff .band {{ grid-template-columns:1fr; gap:12px;
  padding:16px; min-width:0; }}
  .ff .band > div {{ min-width:0; }}
  .ff .band h1 {{ font-size:32px; }}
  .ff .band .sub .more {{ white-space:normal; display:inline-block; margin-left:0;
    margin-right:12px; }}
  .ff .band .badge {{ margin-right:12px; }}
  .ff .stats {{ text-align:left; flex-wrap:wrap; gap:12px 22px; }}
  .ff .stats .num {{ font-size:28px; }}
  .ff .needs .need {{ grid-template-columns:1fr 1fr; }}
  .ff .need .when {{ grid-column:1 / -1; text-align:left; margin-top:-4px; }}
  .ff .cards {{ grid-template-columns:1fr; }} }}
@media (prefers-reduced-motion:reduce) {{ .ff * {{ transition:none !important; }} }}
</style>"""


# --- pieces ---------------------------------------------------------------------------------

def team_band(slug: str, name: str, record: str, posture: str, team_id, stats: list,
              extra: list | None = None) -> str:
    """stats: [(value text, label), ...] shown on the right. extra: [(value, label), ...]
    added after the record in small type (conference rank, last 10, streak...)."""
    label = {"buyer": "Contender", "seller": "Seller", "middle": "Middle"}.get(posture, posture)
    logo = (f'<div class="logo" style="background-image:url({LOGO.format(tid=int(team_id))})">'
            '</div>' if team_id else "<div></div>")
    st = "".join(f'<div><div class="num">{esc(v)}</div><div class="lab">{esc(lab)}</div></div>'
                 for v, lab in stats)
    band = (f'<div class="band">{logo}<div><h1>{esc(name)}</h1>'
            f'<div class="sub">{esc(record)}<span class="badge">{esc(label)}</span>'
            + "".join(f'<span class="more"><b>{esc(v)}</b> {esc(lab)}</span>'
                      for v, lab in (extra or []))
            + '</div></div>'
            f'<div class="stats">{st}</div></div>')
    return band


def _lowconf_note(r) -> str:
    """Hover text for the lower-confidence tag: the file's reason, else the older one."""
    note = _text(r.get("confidence_note"))
    return note or ("Need flags in this family change most when the adequate level moves "
                    "20%: treat as a weaker signal")


def coverage_needs_block(needs: pd.DataFrame, team_stats: dict | None = None) -> str:
    """h7b needs: per horizon, the role families where the team is short (need) or
    weaker than most (moderate), with coverage against the adequacy level and league
    rank."""
    def col(h: pd.DataFrame, title: str) -> str:
        if not len(h):
            return f'<div><h3>{title}</h3><div class="need">No needs</div></div>'
        rows = []
        for _, r in h.iterrows():
            cov, ok = float(r["coverage"]), float(r["adequate_mpg"])
            width = max(4, min(100, 100 * cov / ok)) if ok > 0 else 100
            tier = r["tier"]
            badge = ("Need" if tier == "need" else "Weaker")
            when = "until back" if str(r.get("short_term_only")).lower() == "true" else ""
            rows.append(
                f'<div class="need {"moderate" if tier != "need" else ""}">'
                f'<div><b>{esc(r["need"])}</b> <span class="tierb {esc(tier)}">'
                f'{badge}</span>'
                + (f'<span class="lowconf" title="{esc(_lowconf_note(r))}">lower confidence'
                   '</span>' if _text(r.get("confidence")) == "lower" else "")
                + '</div>'
                f'<div class="bar" title="{cov:.0f} of {ok:.0f} adequate minutes a night">'
                f'<span style="width:{width:.0f}%"></span></div>'
                f'<div class="when">{_ordinal_n(r["league_rank"])} of {int(r["teams"])}, '
                f'{cov:.0f} / {ok:.0f} mpg{", " + when if when else ""}</div>'
                f'<div class="who">{esc(_text(r.get("from_players"))) or _NOBODY}'
                + (f' · {esc(r["specialist_note"])}' if _text(r.get("specialist_note"))
                   else "") + _team_stat_line(team_stats, r.get("family")) + "</div>"
                + "</div>")
        return f'<div><h3>{title}</h3>{"".join(rows)}</div>'

    def pick(h):
        g = needs[needs["horizon"] == h].copy()
        g["_o"] = (g["tier"] != "need").astype(int)
        return g.sort_values(["_o", "league_rank"], ascending=[True, False])
    return (f'<div class="needs">{col(pick("now"), "Right now, through the Feb 11 deadline")}'
            f'{col(pick("full_health"), "When everyone is healthy")}</div>'
            '<div class="keyline">Coverage = minutes a night from players who do the job '
            '(role score 65+ counts fully, 45 or less not at all) against an adequate '
            'level. Need = bottom quarter of the league and below adequate.</div>')


_NOBODY = "No rotation player does this job (nobody scores above 45)"


def _ordinal_n(n) -> str:
    n = int(n)
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _team_stat_line(team_stats: dict | None, family) -> str:
    """'Team: Opponents' FG% at the rim 68.1% (27th)' (h7d), or '' without team stats."""
    if not team_stats or not isinstance(family, str):
        return ""
    from src.team_stats import evidence_text
    text = evidence_text(team_stats, family)
    return (f' · <span class="teamstat" title="What the team actually does: shown beside the '
            f'need, never used to set it">Team: {esc(text)}</span>' if text else "")


def needs_block(needs: pd.DataFrame, top: int = 6, team_stats: dict | None = None) -> str:
    if "tier" in needs.columns:
        return coverage_needs_block(needs, team_stats)

    def col(h: pd.DataFrame, title: str) -> str:
        if not len(h):
            return f'<div><h3>{title}</h3><div class="need">No gaps</div></div>'
        biggest = h["minutes"].max() if h["minutes"].notna().any() else 1
        rows = []
        for _, r in h.head(top).iterrows():
            mins = r["minutes"]
            width = 100 if pd.isna(mins) else max(8, 100 * mins / biggest)
            when = "until back" if r.get("short_term_only") else "rest of season"
            amount = "short in top 9" if pd.isna(mins) else f"{mins:.0f} min a night"
            who = (f'{esc(r["from_players"])} out' if r["kind"] == "vacated minutes"
                   else esc(r["reason"]))
            rows.append(f'<div class="need"><div><b>{esc(short(r["need"]))}</b></div>'
                        f'<div class="bar"><span style="width:{width:.0f}%"></span></div>'
                        f'<div class="when">{amount}, {when}</div>'
                        f'<div class="who">{who}</div></div>')
        more = (f'<div class="who">+{len(h) - top} smaller needs in the full table</div>'
                if len(h) > top else "")
        return f'<div><h3>{title}</h3>{"".join(rows)}{more}</div>'
    def dedupe(h: pd.DataFrame) -> pd.DataFrame:
        vac = {short(n) for n in h.loc[h["kind"] == "vacated minutes", "need"]}
        return h[~((h["kind"] == "checklist") & h["need"].map(short).isin(vac))]
    now = dedupe(needs[needs["horizon"] == "now"])
    full = dedupe(needs[needs["horizon"] == "full_health"])
    return (f'<div class="needs">{col(now, "Right now, through the Feb 11 deadline")}'
            f'{col(full, "When everyone is healthy")}</div>')


def _text(x) -> str:
    return x if isinstance(x, str) and x.strip() and x != "nan" else ""


def how_line(r) -> str:
    """'Send K. Williams + N. Topic + 2032 OKC 2nd, from Dec 15'"""
    picks = _text(r.get("send_picks"))
    if r.get("route") == "picks only (trade exception)":
        return ("Absorb into a trade exception" + (f", send {picks}" if picks else "")
                + _waive_part(r))
    if r.get("route") == "two-way slot":
        return "Two-way slot"
    send = _text(r.get("send_out"))
    m = re.search(r"\(from (\w+ \d+)\)$", send)
    names = re.sub(r"\s*\(from .*\)$", "", send).split(" + ") if send else []
    s = "Send " + " + ".join([short_name(n) for n in names if n] + ([picks] if picks else []))
    if m:
        s += f", from {m.group(1)}"
    back = _text(r.get("returns"))           # h7j: an expanded star package
    if back:
        s += "; get back " + " + ".join(short_name(n) for n in back.split(" + "))
    return s + _waive_part(r)


def _waive_part(r) -> str:
    """h7e2: '; waive B. Thornton' when the roster is full."""
    waive = _text(r.get("waive"))
    return ("; waive " + " + ".join(short_name(n) for n in waive.split(" + "))) if waive else ""


def price_label(r) -> str:
    """The sweetener when the package step ran (step g2), else the old price tier."""
    kind = _text(r.get("sweetener"))
    return SWEETENER.get(kind, "") if kind else PRICE.get(str(r.get("price_tier", ""))[:1], "")


def corner(r) -> str:
    """Top-right of a card: the price, and the plausibility label under it."""
    label = _text(r.get("plausibility"))
    cls = PLAUSIBILITY_CLASS.get(label, "conv")
    return (f'<div class="corner"><span class="price">{esc(price_label(r))}</span>'
            + (f'<span class="plaus {cls}">{esc(label)}</span>' if label else "") + "</div>")


def short_note(r) -> str:
    """A pick problem worth a warning on the card ('' for the routine ones)."""
    note = _text(r.get("picks_note"))
    if not note or note.startswith("a first, likely"):
        return ""
    return note[:1].upper() + note[1:]


def deal_row(r) -> str:
    """'Conventional · 6 of 23 deals last deadline had this shape, e.g. ...'"""
    label = _text(r.get("plausibility"))
    if not label:
        return ""
    prec = _text(r.get("precedents"))
    m = re.match(r"(\d+) of last deadline's (\d+) deals had a similar shape \(e\.g\., ([^;)]+)",
                 prec)
    if m:
        prec = f"{m.group(1)} of {m.group(2)} deals last deadline looked like this, e.g. {m.group(3)}"
    elif prec:
        prec = prec[:1].upper() + prec[1:]
    note = _text(r.get("picks_note"))
    note = "" if note.startswith("a first, likely") else note
    cls = PLAUSIBILITY_CLASS.get(label, "conv")
    return (f'<div class="row deal"><b class="{cls}">{esc(label)}</b>'
            + (f" · {esc(prec)}" if prec else "")
            + (f'<div class="warn">{esc(note[:1].upper() + note[1:])}</div>' if note else "")
            + "</div>")


def fills_row(r) -> str:
    raw = r.get("fills")
    if not isinstance(raw, str) or not raw.strip():
        return ""
    items = list(dict.fromkeys(short(x.replace(" (until return)", "")) for x in raw.split("; ")
                               if x and not x.startswith(("perimeter minutes", "big minutes"))))
    text = ", ".join(items) or "open minutes from injuries"
    return f'<div class="row"><b>Covers:</b> {esc(text)}</div>'


def _shot(r) -> str:
    """Headshot; initials only when there's no photo to show (h4: no initials behind it)."""
    pid = r.get("nba_player_id")
    if pid is not None and not pd.isna(pid):
        return (f'<div class="shot"><div class="head" style="background-image:'
                f'url({HEADSHOT.format(pid=int(pid))})"></div></div>')
    return f'<div class="shot"><span class="ini">{esc(initials(r["player_name"]))}</span></div>'


def _injury(r) -> str:
    txt = _text(r.get("injury"))
    if not txt:
        return ""
    m = re.search(r"~(\d{4}-\d{2}-\d{2})", txt)
    if m:
        d = pd.Timestamp(m.group(1))
        txt = txt.replace(m.group(0), f"about {d:%b} {d.day}")
    return txt[:1].upper() + txt[1:]


def _meta(r, team_ids: dict) -> str:
    slug = r["team_slug"]
    tid = team_ids.get(slug)
    tlogo = (f'<div class="tlogo" style="background-image:url({LOGO.format(tid=int(tid))})">'
             '</div>' if tid else "")
    meta = "".join(f"<span>{x}</span>" for x in [
        f"{esc(colors(slug)[0])} {esc(r['team_record'])}",
        f"age {r['age']:.0f}" if pd.notna(r.get("age")) else "",
        f"{money(r['cap_hit'])}"] if x)
    return f'<div class="meta">{tlogo}{meta}</div>'


def _bar(value, text: str, title: str = "") -> str:
    width = 0 if value is None or pd.isna(value) else value * 100
    tip = f' title="{esc(title)}"' if title else ""
    return (f'<div class="q"{tip}><div class="bar"><span style="width:{width:.0f}%"></span>'
            f'</div><span>{esc(text)}</span></div>')


def card_foot(r) -> str:
    """Bottom line of a card: the price and the deal type, and a 'Full view' cue (the whole
    card is the link, so this is a label, not a second link)."""
    label = _text(r.get("plausibility"))
    cls = PLAUSIBILITY_CLASS.get(label, "conv")
    price = price_label(r)
    return ('<div class="foot">'
            + (f'<span class="price">{esc(price)}</span>' if price else "")
            + (f'<span class="plaus {cls}">{esc(label)}</span>' if label else "")
            + '<span class="open" aria-hidden="true">Full view</span></div>')


def card_details(r) -> str:
    """The deal lines a card carries under its tags and bar: how the team gets him (with the
    keeper and waiver notes), what leaves, the Big swings line, league demand and every
    warning. Shared by the grid cards and the pop-up's profile header (h7z)."""
    keep = _text(r.get("uses_keep"))
    warn = [w for w in (_injury(r), short_note(r), thin_warning(r), roster_warning(r),
                        other_roster_warning(r), _text(r.get("unverified"))) if w]
    return (f"""<div class="row"><b>How:</b> {esc(how_line(r))}{
        f' <span class="keep">(costs {esc(short_name(keep))}, a keeper)</span>' if keep else ""}{
        f' <span class="keep">({esc(_text(r.get("waive_note")))})</span>'
        if _text(r.get("waive_note")) else ""}{other_roster_line(r)}</div>
{loses_row(r)}{star_row(r)}{demand_line(r)}
"""
            + "".join(f'<div class="warn">{esc(w)}</div>' for w in warn))


def _card(r, rank: int, team_ids: dict, tags: str, bar: str) -> str:
    prim = readable(colors(r["team_slug"])[1])
    return f"""<div class="card" style="--seller:{prim};--seller-tint:{tint(prim, .14)}">
<div class="top">{_shot(r)}
<div class="id"><div class="name"><span class="rk">{rank}</span>{esc(r["player_name"])}</div>
{_meta(r, team_ids)}</div></div>
<div class="body">
<div class="tags">{tags}</div>{bar}
{card_details(r)}
</div>{card_foot(r)}</div>"""


def star_row(r) -> str:
    """h7g, Big swings cards: how available the seller makes him, and the price."""
    tier = _text(r.get("star_tier"))
    if not tier:
        return ""
    from src.big_swings import STAR_TIP
    price = _text(r.get("star_price"))
    expanded = _text(r.get("expanded_note"))
    return (f'<div class="row loses"><b title="{esc(STAR_TIP)}">{esc(tier)}</b>'
            + (f" · price: {esc(price)}" if price else "") + "</div>"
            + (f'<div class="row loses"><i>{esc(expanded)}</i></div>' if expanded else ""))


def minutes_lines(txt) -> list[str]:
    """h7i: 'Isaiah Stewart 0 -> 19 (new)' -> 'Isaiah Stewart 0 → 19 (new)', one per line."""
    t = _text(txt)
    return [x.replace(" -> ", " → ") for x in t.split("; ")] if t else []


def loses_row(r) -> str:
    """h7e: 'Loses: Steven Adams (finishing, size; offensive rebounding 100)'."""
    loses = _text(r.get("loses"))
    return f'<div class="row loses"><b>Loses:</b> {esc(loses)}</div>' if loses else ""


def thin_warning(r) -> str:
    """h7e: the chosen package opens or deepens a thin spot. Packages that don't are
    preferred, so this one is shown only when every option without a keeper does too."""
    thin = _text(r.get("leaves_thin"))
    return (f"This package leaves {thin.replace('; ', ' and ')} a tier thinner"
            if thin else "")


def other_roster_warning(r) -> str:
    """h7h: the other team would have to cut a rotation player to take the extra bodies."""
    note = _text(r.get("other_note"))
    if "rotation player" not in note:
        return ""
    return f"{team_short(r.get('team_slug'))}: {note}"


def other_roster_line(r) -> str:
    """h7h: '(Utah would waive X to make room)' after the How line."""
    note = _text(r.get("other_note"))
    if not note or "rotation player" in note:
        return ""
    text = note.replace("they'd ", "would ", 1)
    return f' <span class="keep">({esc(team_short(r.get("team_slug")))} {esc(text)})</span>'


def team_short(slug) -> str:
    """'UTA' from 'utah-jazz' (the slug itself if the team isn't known)."""
    return (TEAM_COLORS.get(slug, ("",))[0] or str(slug)) if isinstance(slug, str) else "They"


def roster_warning(r) -> str:
    """h7e2: the roster is full and only a rotation player could make room."""
    note = _text(r.get("roster_note"))
    return ("Roster is full and there's no end-of-bench player to waive"
            if "no end-of-bench player" in note else "")


def coverage_change_lines(r) -> list[str]:
    """h7e, the trade tab: 'Rim protection 0 -> 19 mpg (need -> ok)', one per family that
    moves 3+ minutes a night."""
    txt = _text(r.get("coverage_change"))
    return [x.replace(" -> ", " → ") for x in txt.split("; ")] if txt else []


def demand_line(r, at_least: int = 3) -> str:
    """'Also a top-10 target for 17 other teams' when enough teams are chasing him."""
    n = r.get("demand_other")
    if n is None or pd.isna(n) or int(n) < at_least:
        return ""
    return (f'<div class="demand" title="How many other teams have him in their top 10 '
            f'(default ranking)">Also a top-10 target for {int(n)} other teams</div>')


def target_card(r, rank: int, team_ids: dict, need_labels: set[str]) -> str:
    """Name, team, roles (need-filling ones highlighted), how to get him, quality. The deal's
    precedents and the skill details live on the player page (and the bar's tooltip)."""
    roles = split_roles(r.get("role")) + ([short(r["def_primary"])]
                                          if r.get("def_primary") not in NO_ROLE
                                          and isinstance(r.get("def_primary"), str) else [])
    tags = "".join(f'<span class="tag{" fit" if t in need_labels else ""}">{esc(t)}</span>'
                   for t in dict.fromkeys(roles))
    q = r.get("quality_pct")
    skill = _text(r.get("skill_text"))
    skill = re.sub(r"\b(" + "|".join(map(re.escape, sorted(SHORT, key=len, reverse=True)))
                   + r")\b", lambda m: SHORT[m.group(1)], skill) if skill else ""
    text = "Quality unknown (no NBA sample yet)" if pd.isna(q) else f"Quality {q:.0%}"
    return _card(r, rank, team_ids, tags, _bar(q, text, skill))


def upside_reasons(why: str) -> list[str]:
    """The reasons worth a line on the card: minutes and last season's PIE (draft pick, age
    and contract are tags; the team's record is in the header)."""
    if not isinstance(why, str):
        return []
    return [w for w in why.split("; ")
            if w and not w.startswith(("age ", "#", "team is", "undrafted"))
            and "cheap year" not in w]


def upside_card(r, rank: int, team_ids: dict) -> str:
    """A young player out of the rotation on a seller: pick, cheap years, why he's a bet."""
    tags = []
    if pd.notna(r.get("draft_number")):
        tags.append(f"#{int(r['draft_number'])} pick"
                    + (f" ({int(r['draft_year'])})" if pd.notna(r.get("draft_year")) else ""))
    yrs = r.get("future_years_with_salary")
    if pd.notna(yrs):
        tags.append(f"{int(yrs)} cheap yr{'s' if int(yrs) != 1 else ''} left")
    tag_html = "".join(f'<span class="tag">{esc(t)}</span>' for t in tags)
    reasons = upside_reasons(r.get("why"))
    why = (f'<div class="row why">{esc(reasons[0][:1].upper() + reasons[0][1:])}'
           + (f"; {esc(reasons[1])}" if len(reasons) > 1 else "") + "</div>") if reasons else ""
    score = r.get("upside_score")
    return _card(r, rank, team_ids, tag_html,
                 why + _bar(score, f"Upside {score:.0%}" if pd.notna(score) else "Upside ?"))


def linked(html: str, href: str, name: str) -> str:
    """Wrap a card in a link (opens the player pop-up). No href -> the card unchanged."""
    if not href:
        return html
    return (f'<a class="cardlink" href="{esc(href)}" target="_self" '
            f'aria-label="Open {esc(name)}">{html}</a>')


def cards(targets: pd.DataFrame, team_ids: dict, need_labels: set[str], n: int = 8,
          href=None) -> str:
    """href: row -> link for the card (None: cards aren't clickable)."""
    return '<div class="cards">' + "".join(
        linked(target_card(r, i + 1, team_ids, need_labels), href(r) if href else "",
               r["player_name"])
        for i, (_, r) in enumerate(targets.head(n).iterrows())) + "</div>"


def upside_cards(upside: pd.DataFrame, team_ids: dict, n: int = 6, href=None) -> str:
    return '<div class="cards">' + "".join(
        linked(upside_card(r, i + 1, team_ids), href(r) if href else "", r["player_name"])
        for i, (_, r) in enumerate(upside.head(n).iterrows())) + "</div>"


def _rank_word(k: int) -> str:
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def call_card(r, team_ids: dict, href: str, team_href, team_label=team_short,
              list_name: str = "target list", price: str | None = None,
              price_note: str = "estimated price", count_line: str | None = None) -> str:
    """h7z2: a seller's player that other teams' lists rank in their top 10. The name and
    'Full view' open his pop-up (as this team's player); each team chip opens him on that
    team's own target list. Not a whole-card link, since the chips are links."""
    prim = readable(colors(r["team_slug"])[1])
    name = esc(r["player_name"])
    name_html = (f'<a href="{esc(href)}" target="_self">{name}</a>' if href else name)
    tags = "".join(f'<span class="tag">{esc(short(x))}</span>'
                   for x in split_roles(r.get("role")) if x not in NO_ROLE)
    n = int(r["n_teams"])
    chips = []
    for buyer, k in r["teams"]:
        tid = team_ids.get(buyer)
        logo = (f'<span class="clogo" style="background-image:url({_logo(tid)})"></span>'
                if tid else "")
        tip = f"{team_label(buyer)} ranks him {_rank_word(k)} on its {list_name}"
        label = f'{logo}<b>{esc(team_short(buyer))}</b> #{k}'
        link = team_href(buyer, r)
        chips.append(f'<a class="cchip" href="{esc(link)}" target="_self" title="{esc(tip)}">'
                     f'{label}</a>' if link else f'<span class="cchip" title="{esc(tip)}">'
                     f'{label}</span>')
    if price is None:
        price = PRICE.get(str(r.get("price_tier", ""))[:1], "")
    foot = ('<div class="foot">'
            + (f'<span class="price">{esc(price)}</span>'
               f'<span class="why">{esc(price_note)}</span>' if price else "")
            + (f'<a class="open" href="{esc(href)}" target="_self" '
               f'aria-label="Open {name}">Full view</a>' if href else "") + "</div>")
    return f"""<div class="card call" style="--seller:{prim};--seller-tint:{tint(prim, .14)}">
<div class="top">{_shot(r)}
<div class="id"><div class="name">{name_html}</div>
{_meta(r, team_ids)}</div></div>
<div class="body">
<div class="tags">{tags}</div>
<div class="row"><b>{esc(count_line or f"Top-10 target for {n} other team" + ("s" if n != 1 else ""))}</b></div>
<div class="cchips">{"".join(chips)}</div>
</div>{foot}</div>"""


def call_cards(calls: pd.DataFrame, team_ids: dict, href, team_href, n: int = 8,
               team_label=team_short, **kw) -> str:
    """kw: list_name, price, price_note and count (row -> the bold count line)."""
    count = kw.pop("count", None)
    return '<div class="cards">' + "".join(
        call_card(r, team_ids, href(r), team_href, team_label,
                  count_line=count(r) if count else None, **kw)
        for _, r in calls.head(n).iterrows()) + "</div>"


def upside_call_card(r, team_ids: dict, href: str) -> str:
    """h7z2, Upside: a seller's young player on other teams' upside lists. The lists are close
    to league-wide, so a plain count (not a demand signal) and his upside reason, no chips."""
    prim = readable(colors(r["team_slug"])[1])
    name = esc(r["player_name"])
    name_html = (f'<a href="{esc(href)}" target="_self">{name}</a>' if href else name)
    tags = []
    if pd.notna(r.get("draft_number")):
        tags.append(f"#{int(r['draft_number'])} pick"
                    + (f" ({int(r['draft_year'])})" if pd.notna(r.get("draft_year")) else ""))
    yrs = r.get("future_years_with_salary")
    if pd.notna(yrs):
        tags.append(f"{int(yrs)} cheap yr{'s' if int(yrs) != 1 else ''} left")
    reasons = upside_reasons(r.get("why"))
    why = (f'<div class="row why">{esc(reasons[0][:1].upper() + reasons[0][1:])}'
           + (f"; {esc(reasons[1])}" if len(reasons) > 1 else "") + "</div>") if reasons else ""
    n = int(r["n_teams"])
    foot = ('<div class="foot">' + (f'<a class="open" href="{esc(href)}" target="_self" '
                                    f'aria-label="Open {name}">Full view</a>' if href else "")
            + "</div>")
    return f"""<div class="card call" style="--seller:{prim};--seller-tint:{tint(prim, .14)}">
<div class="top">{_shot(r)}
<div class="id"><div class="name">{name_html}</div>
{_meta(r, team_ids)}</div></div>
<div class="body">
<div class="tags">{"".join(f'<span class="tag">{esc(t)}</span>' for t in tags)}</div>
{why}<div class="row upn">{"On 1 other team's upside list" if n == 1 else f"On {n} other teams' upside lists"}</div>
</div>{foot}</div>"""


def upside_call_cards(ups: pd.DataFrame, team_ids: dict, href) -> str:
    return '<div class="cards">' + "".join(
        upside_call_card(r, team_ids, href(r)) for _, r in ups.iterrows()) + "</div>"


CALL_CSS = """<style>
.ff .card.call .name a { color:inherit; text-decoration:none; }
.ff .card.call .name a:hover { text-decoration:underline; text-underline-offset:3px; }
.ff .card.call .foot { flex-wrap:wrap; row-gap:2px; }
.ff .card.call .foot .why { font-size:14px; }
.ff .card.call a.open { display:inline; }
.ff .cchips { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
.ff .cchip { display:inline-flex; align-items:center; gap:5px; font-size:14px;
  padding:2px 8px; border:1px solid #C9CED6; border-radius:999px; background:#fff;
  color:#3A414D; text-decoration:none; white-space:nowrap; }
.ff a.cchip:hover, .ff a.cchip:focus-visible { border-color:var(--ink); color:var(--ink); }
.ff .cchip b { font-weight:600; color:var(--ink); }
.ff .card.call .upn { color:var(--muted); }
.ff .callsec { margin:26px 0 4px; }
.ff .callsec:first-child { margin-top:6px; }
.ff .callsec h3 { font-size:22px; margin:0; }
.ff .clogo { width:16px; height:16px; background-size:contain; background-repeat:no-repeat;
  background-position:center; }
</style>"""


# --- team page (h1) -------------------------------------------------------------------------

POSTURE_LABEL = {"buyer": "Contender", "middle": "Middle", "seller": "Seller"}

# --- h7x: ranking-weight split and the role-family table ---------------------------------

WEIGHT_LABELS = (("need", "Need fit"), ("quality", "Quality"), ("cost", "Cost & availability"))


def ranking_shares(weights: dict, skill: float, cost: dict, move_known: bool = True) -> dict:
    """The shares the ranking actually uses, from the slider values: the same rescaling as
    src.targets.score_targets (each group sums to 100%; an all-zero group splits evenly;
    'likely to move' drops out when no player has move data). Display only."""
    from src.targets import _share
    c = dict(cost)
    if not move_known:
        c["move"] = 0.0
    return {"main": _share(dict(weights)),
            "quality": _share({"skill": skill, "pie": 100 - skill}),
            "cost": _share(c), "move_known": move_known}


def weight_bar(main: dict) -> str:
    """Stacked bar and legend of the three main weights (already normalized)."""
    segs = "".join(f'<span class="s{i}" style="width:{main[k] * 100:.2f}%"></span>'
                   for i, (k, _) in enumerate(WEIGHT_LABELS))
    leg = "".join(f'<span class="s{i}"><i></i>{lab} <b>{main[k]:.0%}</b></span>'
                  for i, (k, lab) in enumerate(WEIGHT_LABELS))
    return (f'<div class="wbar" role="img" aria-label="Ranking split: '
            + ", ".join(f"{lab} {main[k]:.0%}" for k, lab in WEIGHT_LABELS)
            + f'">{segs}</div><div class="wleg">{leg}</div>')


def quality_readout(q: dict) -> str:
    return f'<div class="wread">{q["skill"]:.0%} role skill, {q["pie"]:.0%} PIE</div>'


def cost_readout(c: dict, move_known: bool = True) -> str:
    parts = [f'price tier {c["price"]:.0%}', f'luxury tax {c["tax"]:.0%}',
             f'likely to move {c["move"]:.0%}' if move_known
             else "likely to move not used (no data)"]
    return f'<div class="wread">Used as: {", ".join(parts)}</div>'


FAM_STATUS_CLASS = {"Need": "need", "Weaker than most": "moderate", "Fine": "ok",
                    "Not enough data": "nodata"}
FAM_NUMERIC = ("Rank", "Covered")
FAM_WIDTHS = {"Family": "11%", "Status": "11%", "Situation": "11%", "Rank": "7%",
              "Covered": "9%", "Inside the family": "15%", "Who covers it": "19%",
              "Team stat (league rank)": "17%"}
LOWER_CONF = " (lower confidence)"


def families_table(view: pd.DataFrame) -> str:
    """The role-family table (src.trade_finder.coverage_view output) as HTML: the same
    columns and values, every cell escaped; the status becomes a label and the
    lower-confidence caveat its own line under it. Stacks into blocks on narrow screens."""
    if view is None or not len(view):
        return ""
    cols = list(view.columns)
    head = "".join(f'<th scope="col" style="width:{FAM_WIDTHS.get(c, "auto")}"'
                   + (' class="num"' if c in FAM_NUMERIC else "") + f">{esc(c)}</th>"
                   for c in cols)
    rows = []
    for _, r in view.iterrows():
        cells = []
        for c in cols:
            v = "" if pd.isna(r[c]) else str(r[c])
            if c == "Status":
                low = v.endswith(LOWER_CONF)
                base = v[:-len(LOWER_CONF)] if low else v
                inner = (f'<span class="st {FAM_STATUS_CLASS.get(base, "ok")}">{esc(base)}'
                         f'</span>' + ('<span class="lowc">lower confidence</span>'
                                       if low else ""))
                cells.append(f'<td data-l="{esc(c)}">{inner}</td>')
            elif c == "Family":
                cells.append(f'<td class="fname">{esc(v)}</td>')
            else:
                cls = ' class="num"' if c in FAM_NUMERIC else ""
                cells.append(f'<td data-l="{esc(c)}"{cls}>{esc(v)}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<table class="fam"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


TEAM_CSS = """<style>
.stMainBlockContainer, .block-container { padding-top:3rem !important; max-width:1560px !important;
  margin-left:auto !important; margin-right:auto !important;
  padding-left:32px !important; padding-right:32px !important; }
@media (max-width:640px) { .stMainBlockContainer, .block-container {
  padding-left:14px !important; padding-right:14px !important; } }
.st-key-ff-filters { background:rgba(128,128,128,.07); border-radius:6px;
  padding:10px 16px 6px; gap:4px; }
.st-key-ff-filters [data-testid="stWidgetLabel"] p { font-size:14px; font-weight:600; }
.st-key-ff-filters [data-testid="stHorizontalBlock"] { gap:20px; }
.st-key-ff-filters [data-testid="stHorizontalBlock"] { flex-wrap:wrap; row-gap:4px; }
.st-key-ff-filters [data-testid="stColumn"] { min-width:min(280px,100%); }
.st-key-ff-filters [data-testid="stButtonGroup"] > div { flex-wrap:wrap !important;
  overflow:visible !important; row-gap:6px; }
.st-key-ff-filters [data-testid="stButtonGroup"] button { min-height:30px; }
.st-key-ff-filters [data-testid="stButtonGroup"] button p { font-size:13.5px; }
.st-key-ff-filters [data-testid="stButtonGroup"] button[aria-pressed="true"] {
  background:#5B6B80; border-color:#5B6B80; }
.st-key-ff-filters [data-testid="stButtonGroup"] button[aria-pressed="true"] p { color:#fff; }
.st-key-ff-filters [data-testid="stButtonGroup"] button[aria-pressed="false"] p { opacity:.75; }
.st-key-ff-wq, .st-key-ff-wc { background:rgba(128,128,128,.07); border-radius:6px;
  padding:10px 14px 4px; gap:2px; }
.st-key-ff-wmain [data-testid="stWidgetLabel"] p { font-size:16px; font-weight:600; }
.st-key-ff-wq [data-testid="stWidgetLabel"] p,
.st-key-ff-wc [data-testid="stWidgetLabel"] p { font-size:14px; }
.stTabs [data-testid="stTab"] p { font-size:17px !important; font-weight:600; }
.st-key-ff-about { max-width:780px; }
.st-key-ff-about h3 { font-size:1.45rem; margin-top:1.8rem; padding-bottom:.3rem;
  border-bottom:1px solid rgba(128,128,128,.28); }
.st-key-ff-about p, .st-key-ff-about li { font-size:16.5px; line-height:1.6; }
.aboutnav { display:flex; flex-wrap:wrap; gap:6px 8px; margin:4px 0 8px; }
.aboutnav a { font-size:14px; padding:3px 10px; border:1px solid rgba(128,128,128,.4);
  border-radius:999px; color:inherit; text-decoration:none; }
.aboutnav a:hover, .aboutnav a:focus-visible { border-color:#5B6B80; }
.ff details.switch { margin-left:auto; }
.ff details.switch > summary { list-style:none; cursor:pointer; padding:8px 4px 8px 16px;
  font:600 20px/1 'Barlow Condensed',sans-serif; opacity:.6; border-bottom:3px solid transparent;
  margin-bottom:-1px; }
.ff details.switch > summary::-webkit-details-marker { display:none; }
.ff details.switch > summary::after { content:" ▾"; font-size:15px; }
.ff details.switch[open] > summary { opacity:1; border-bottom-color:var(--team); }
.ff details.switch[open] > summary::after { content:" ▴"; }
.ff details.switch > summary:hover, .ff details.switch > summary:focus-visible { opacity:1;
  outline:none; }
.ff details.switch .drop { position:absolute; left:0; right:0; top:100%; z-index:5;
  background:#fff; padding:14px 12px 8px; border:1px solid var(--line); border-top:0;
  border-radius:0 0 8px 8px; box-shadow:0 8px 20px rgba(0,0,0,.08); }
.ff nav.pages { position:relative; display:flex; align-items:flex-end; gap:4px; margin:14px 0 4px; border-bottom:1px solid var(--line); }
.ff nav.pages a { padding:8px 16px; color:inherit; text-decoration:none; opacity:.6;
  font:600 20px/1 'Barlow Condensed',sans-serif; border-bottom:3px solid transparent;
  margin-bottom:-1px; }
.ff nav.pages a:hover { opacity:1; }
.ff nav.pages a.on { opacity:1; border-bottom-color:var(--team); }
.ff .picker { display:grid; grid-template-columns:44px 1fr; gap:2px 10px; align-items:center;
  margin:0 0 12px; }
.ff .picker .conf { font-family:'Barlow Condensed',sans-serif; font-weight:600; font-size:16px;
  opacity:.6; }
.ff .picker .row { display:grid; grid-template-columns:repeat(15,minmax(0,1fr)); gap:2px;
  margin:0; }
.ff .picker a { display:flex; flex-direction:column; align-items:center; gap:2px;
  padding:5px 0 3px; border-radius:6px; border:2px solid transparent;
  color:inherit; text-decoration:none; opacity:.7; filter:grayscale(.45);
  transition:opacity .12s, filter .12s; }
.ff .picker i { width:44px; height:44px; max-width:90%; background:center/contain no-repeat; }
.ff .picker span { font:600 13px/1 'Barlow Condensed',sans-serif; letter-spacing:.02em; }
.ff .picker a:hover, .ff .picker a:focus-visible { opacity:1; filter:none;
  background:rgba(128,128,128,.1); outline:none; }
.ff .picker a.on { opacity:1; filter:none; border-color:var(--team);
  background:rgba(128,128,128,.08); }
@media (max-width:900px) { .ff .picker .row { grid-template-columns:repeat(8,minmax(0,1fr)); }
  .ff .picker i { width:32px; height:32px; } }
.ff table.tbl { border-collapse:collapse; width:100%; font-size:14px; }
.ff table.tbl th { text-align:left; font-weight:600; font-size:12.5px; opacity:.65;
  padding:4px 8px; border-bottom:1px solid rgba(128,128,128,.35); }
.ff table.tbl td { padding:4px 8px; border-bottom:1px solid rgba(128,128,128,.18);
  vertical-align:middle; }
.ff table.tbl td.n, .ff table.tbl th.n { text-align:right; font-variant-numeric:tabular-nums; }
.ff table.tbl tr.on td { background:rgba(128,128,128,.13); font-weight:600; }
.ff table.tbl a { color:inherit; text-decoration:none; display:flex; align-items:center;
  gap:8px; }
.ff table.tbl a:hover { text-decoration:underline; }
.ff .mini { width:20px; height:20px; background:center/contain no-repeat; flex:0 0 20px; }
.ff .post { font-size:12px; font-weight:600; padding:0 7px; border-radius:999px; }
.ff .post.buyer { background:#DCEFE3; color:#1D6B3A; }
.ff .post.middle { background:#ECEEF1; color:#4A5260; }
.ff .post.seller { background:#FBE3E1; color:#B42318; }
.ff .standings { display:grid; grid-template-columns:1fr 1fr; gap:24px; }
.ff .standings h3 { font-family:'Barlow Condensed',sans-serif; font-size:20px; margin:0 0 4px; }
.ff .picks td { padding:7px 8px; }
.ff .picks td.yr { font-family:'Barlow Condensed',sans-serif; font-size:19px; font-weight:600;
  width:60px; }
.ff .chip { display:inline-flex; align-items:center; gap:5px; margin:2px 4px 2px 0;
  padding:2px 9px 2px 5px; border-radius:4px; font-size:13px; border:1.5px solid var(--c);
  background:#fff; color:#1B1F27; }
.ff .chip .mini { width:16px; height:16px; flex-basis:16px; }
.ff .chip.own { background:var(--c); color:#fff; padding-left:9px; }
.ff .chip.cond { border-style:dashed; }
.ff .chip.owed { border-color:rgba(128,128,128,.45); background:transparent; color:inherit;
  opacity:.6; text-decoration:line-through; padding-left:9px; }
.ff .chip small { opacity:.75; font-size:11.5px; }
.ff .chip .lock { font-size:11px; font-weight:700; letter-spacing:.02em; }
.ff .pct { display:grid; grid-template-columns:1fr 1fr; gap:28px; }
.ff .pct h3 { font-family:'Barlow Condensed',sans-serif; font-size:20px; margin:0 0 6px; }
.ff .pr { display:grid; grid-template-columns:190px 1fr 62px; gap:10px; align-items:center;
  padding:3px 0; font-size:13.5px; }
.ff .pr .track { position:relative; height:6px; background:rgba(128,128,128,.22);
  border-radius:3px; margin:0 12px; }
.ff .pr .dot { position:absolute; top:50%; transform:translate(-50%,-50%); width:26px;
  height:26px; border-radius:50%; color:#fff; font:700 12px/26px 'Source Sans 3',sans-serif;
  text-align:center; border:2px solid #fff; box-shadow:0 0 0 1px rgba(0,0,0,.08); }
.ff .pr .fill { position:absolute; left:0; top:0; bottom:0; border-radius:3px; opacity:.45; }
.ff .pr .v { text-align:right; font-variant-numeric:tabular-nums; opacity:.8; }
.ff .pr.small { opacity:.55; }
.ff .pr .few { position:absolute; left:0; top:-7px; font-size:11.5px; }
.ff .viewer { display:flex; align-items:baseline; gap:14px; }
.ff .viewer .of { font-size:14px; opacity:.65; }
.ff .ba { display:grid; grid-template-columns:1fr 1fr; gap:24px; }
.ff .ba h3 { font-family:'Barlow Condensed',sans-serif; font-size:20px; margin:0 0 4px; }
.ff tr.leaving td { text-decoration:line-through; opacity:.5; }
.ff tr.new td { font-weight:700; background:rgba(128,128,128,.12); }
.ff .money { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:4px 0 16px; }
.ff .money div { border-left:3px solid var(--team); padding:2px 0 2px 10px; }
.ff .money .lab { font-size:12.5px; opacity:.7; }
.ff .money .num { font-family:'Barlow Condensed',sans-serif; font-size:22px; font-weight:600; }
.ff .money .chg { font-size:13px; opacity:.8; }
.ff .legend { font-size:12.5px; opacity:.75; margin-top:8px; }
@media (max-width:760px) { .ff .standings, .ff .pct, .ff .ba { grid-template-columns:1fr; }
  .ff .money { grid-template-columns:1fr 1fr; } }
</style>"""


def _logo(team_id) -> str:
    return LOGO.format(tid=int(team_id)) if team_id and not pd.isna(team_id) else ""


def team_picker(standings: pd.DataFrame, current: str) -> str:
    """Two rows of logos (East, West, in standings order). Each links to ?team=<slug>,
    so picking a team is one click and the URL can be shared."""
    if not len(standings):
        return ""
    out = ['<nav class="picker" aria-label="Pick a team">']
    for conf, g in standings.groupby("conference", sort=True):
        out.append(f'<div class="conf">{esc(conf)}</div><div class="row">')
        for _, r in g.sort_values("conference_rank").iterrows():
            name = f"{r['team_city']} {r['team_name']}"
            tip = f"{name}, {r['record']} ({POSTURE_LABEL.get(r['posture'], r['posture'])})"
            on = ' class="on" aria-current="page"' if r["team_slug"] == current else ""
            out.append(f'<a href="?team={esc(r["team_slug"])}" target="_self"{on} '
                       f'title="{esc(tip)}" aria-label="{esc(name)}">'
                       f'<i style="background-image:url({_logo(r["team_id"])})"></i><span>{esc(r["abbr"])}</span></a>')
        out.append("</div>")
    return "".join(out) + "</nav>"


def _cell(x) -> str:
    return "" if x is None or (not isinstance(x, str) and pd.isna(x)) else esc(x)


def standings_tables(standings: pd.DataFrame, current: str) -> str:
    """East and West side by side. Each team links to its page."""
    if not len(standings):
        return ""
    has = {c: standings[c].notna().any() for c in ("games_back", "l10", "streak", "diff")}
    head = ('<tr><th class="n">#</th><th>Team</th><th class="n">W-L</th>'
            + ('<th class="n">GB</th>' if has["games_back"] else "")
            + ('<th class="n">L10</th>' if has["l10"] else "")
            + ('<th class="n">Strk</th>' if has["streak"] else "")
            + ('<th class="n">Margin</th>' if has["diff"] else "")
            + "<th>Posture</th></tr>")
    blocks = []
    for conf, g in standings.groupby("conference", sort=True):
        rows = []
        for _, r in g.sort_values("conference_rank").iterrows():
            on = ' class="on"' if r["team_slug"] == current else ""
            gb = r["games_back"]
            gb = "–" if has["games_back"] and pd.to_numeric(gb, errors="coerce") == 0 else gb
            diff = pd.to_numeric(r["diff"], errors="coerce")
            rows.append(
                f'<tr{on}><td class="n">{int(r["conference_rank"])}</td>'
                f'<td><a href="?team={esc(r["team_slug"])}" target="_self">'
                f'<span class="mini" style="background-image:url({_logo(r["team_id"])})">'
                f'</span>{esc(r["team_city"])} {esc(r["team_name"])}</a></td>'
                f'<td class="n">{esc(r["record"])}</td>'
                + (f'<td class="n">{_cell(gb)}</td>' if has["games_back"] else "")
                + (f'<td class="n">{_cell(r["l10"])}</td>' if has["l10"] else "")
                + (f'<td class="n">{_cell(r["streak"])}</td>' if has["streak"] else "")
                + (f'<td class="n">{"" if pd.isna(diff) else f"{diff:+.1f}"}</td>'
                   if has["diff"] else "")
                + f'<td><span class="post {esc(r["posture"])}">'
                f'{esc(POSTURE_LABEL.get(r["posture"], r["posture"]))}</span></td></tr>')
        blocks.append(f'<div><h3>{esc(conf)}</h3><table class="tbl">{head}'
                      + "".join(rows) + "</table></div>")
    return '<div class="standings">' + "".join(blocks) + "</div>"


def _chip(p: dict, team_abbr: str, team_ids_by_abbr: dict) -> str:
    """One pick as a chip: own picks filled in the team colour, other teams' picks outlined
    in theirs, conditional picks dashed, picks owed away struck through."""
    if p["kind"] == "owed":
        return f'<span class="chip owed">{esc(p["label"])}</span>'
    src = team_abbr if p["kind"] == "own" else p["label"][:3]
    color = next((c[1] for c in TEAM_COLORS.values() if c[0] == src), "#5B6472")
    color = readable(color)
    logo = ("" if p["kind"] == "own" else
            f'<span class="mini" style="background-image:url('
            f'{_logo(team_ids_by_abbr.get(src))})"></span>')
    bits = []
    if pd.notna(p.get("slot")):
        bits.append(f"~#{round(float(p['slot']))}")
    if p["p"] < 0.95:
        bits.append(f"{p['p']:.0%} likely")
    extra = f' <small>{esc(", ".join(bits))}</small>' if bits else ""
    lock = (' <span class="lock" title="Stepien rule: whether it can be traded depends on how '
            'protections fall; not used in packages until checked by hand">VERIFY</span>'
            if p.get("verify") else
            ' <span class="lock" title="Stepien rule: can\'t be traded right now">LOCKED</span>'
            if p.get("locked") else "")
    tip = p.get("note", "") + (f" | value {p['value']:.1f} pts" if pd.notna(p.get("value"))
                               else "")
    cls = "chip " + ("own" if p["kind"] == "own" else "acq") + (" cond" if p["conditional"]
                                                               else "")
    return (f'<span class="{cls}" style="--c:{color}" title="{esc(tip)}">{logo}'
            f'{esc(p["label"])}{extra}{lock}</span>')


def pick_grid(cells: dict, team_slug: str, team_ids: dict, first_year: int,
              last_year: int) -> str:
    """Years down the side, 1st and 2nd round across. Hover a chip for the pick's terms."""
    abbr = TEAM_COLORS.get(team_slug, ("",))[0]
    by_abbr = {TEAM_COLORS[s][0]: tid for s, tid in team_ids.items() if s in TEAM_COLORS}
    rows = []
    for y in range(first_year, last_year + 1):
        tds = "".join("<td>" + ("".join(_chip(p, abbr, by_abbr) for p in cells.get((y, rnd), []))
                                or '<span class="chip owed">none</span>') + "</td>"
                      for rnd in (1, 2))
        rows.append(f'<tr><td class="yr">{y}</td>{tds}</tr>')
    legend = ('<div class="legend">Filled: their own pick. Outlined: a pick from another team. '
              'Dashed: protected or conditional. Struck through: owed to another team. '
              '~# is the expected draft slot from 5,000 simulated drafts. LOCKED: a first the '
              'Stepien rule stops them trading now. VERIFY: depends on how protections fall, '
              'so it isn\'t offered until checked by hand. Hover a pick for its full terms.</div>')
    return ('<table class="tbl picks"><tr><th></th><th>1st round</th><th>2nd round</th></tr>'
            + "".join(rows) + "</table>" + legend)


# --- player viewer (h2) ----------------------------------------------------------------------

def pct_color(p: float) -> str:
    """Savant-style: blue at 0, grey at 50, red at 100."""
    lo, mid, hi = (0x33, 0x61, 0xA6), (0xB4, 0xB4, 0xB4), (0xD2, 0x2D, 0x49)
    a, b, t = (lo, mid, p / 50) if p <= 50 else (mid, hi, (p - 50) / 50)
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


def _pct_bar(r: dict) -> str:
    """One percentile bar. No percentile (``pct`` None) = too few attempts: grey, no dot."""
    if r.get("pct") is None:
        n = r.get("small") or 0
        return (f'<div class="pr small" title="{esc(r["label"])}: {esc(r["value"])} on '
                f'{n} attempts, too few to rank"><div>{esc(r["label"])}</div>'
                f'<div class="track"><span class="few">{n} att.</span></div>'
                f'<div class="v">{esc(r["value"])}</div></div>')
    who = r.get("ref") or "players"
    tip = (f'{r["label"]}: {r["value"]}, better than {r["pct"]}% of {r["n"]} {who}'
           if r.get("n") else f'{r["label"]}: {r["pct"]} of 100 ({r["value"]}), vs {who}')
    return (f'<div class="pr" title="{esc(tip)}"><div>{esc(r["label"])}</div>'
            f'<div class="track"><span class="fill" style="width:{r["pct"]}%;'
            f'background:{pct_color(r["pct"])}"></span><span class="dot" style="left:'
            f'{r["pct"]}%;background:{pct_color(r["pct"])}">{r["pct"]}</span></div>'
            f'<div class="v">{esc(r["value"])}</div></div>')


def percentile_bars(rows: list[dict], groups=("Offense", "Defense")) -> str:
    """Two columns side by side (Offense and Defense by default): one bar per row, the dot
    shows the percentile or score (100 = best; lower-is-better metrics are flipped)."""
    if not rows:
        return '<p class="why">No skill data for this player yet.</p>'
    cols = []
    for group in groups:
        g = [r for r in rows if r["group"] == group]
        if g:
            cols.append(f"<div><h3>{esc(group)}</h3>{''.join(_pct_bar(r) for r in g)}</div>")
    return '<div class="pct">' + "".join(cols) + "</div>"


def role_bars(rows: list[dict], note: str = "") -> str:
    """The 0-100 role scores (src.role_scores), offense and defense side by side."""
    if not rows:
        return '<p class="why">No role scores for this player yet.</p>'
    head = f'<p class="why">Sample: {esc(note)}.</p>' if note else ""
    return head + percentile_bars(rows, ("Offense roles", "Defense roles"))


def _mpg(x) -> str:
    return "" if pd.isna(x) else f"{float(x):.1f}"


def _roster_rows(df: pd.DataFrame, flag: str) -> str:
    return "".join(
        f'<tr class="{flag if r.get(flag) else ""}"><td>{esc(r["player_name"])}</td>'
        f'<td>{esc(r["pos"]) if isinstance(r["pos"], str) else ""}</td>'
        f'<td class="n">{_mpg(r["mpg"])}</td><td class="n">{money(r["cap_hit"])}</td></tr>'
        for _, r in df.iterrows())


def _money_box(label: str, pair: tuple, better_lower: bool = True) -> str:
    a, b = pair
    if b is None or pd.isna(b):                 # h7m (B4): a salary in the deal is unknown
        return (f'<div><div class="lab">{esc(label)}</div><div class="num">unknown</div>'
                f'<div class="chg">from {money(a)} (a salary in the deal isn\'t listed)'
                '</div></div>')
    d = b - a
    sign = "+" if d > 0 else "−" if d < 0 else ""
    chg = "no change" if abs(d) < 1 else f"{sign}{money(abs(d))}"
    return (f'<div><div class="lab">{esc(label)}</div><div class="num">{money(b)}</div>'
            f'<div class="chg">from {money(a)} ({chg})</div></div>')


def trade_preview(p: dict, buyer: str, seller_name: str) -> str:
    """Money strip, then the roster before (leaving players struck through) and after
    (the new player in bold)."""
    head = "".join([
        _money_box("Apron salary", p["apron"]),
        _money_box("Luxury tax bill", p["tax_bill"]),
        _money_box("Room under 2nd apron", p["room_second_apron"]),
        f'<div><div class="lab">Standard roster</div><div class="num">{p["roster"][1]}/15</div>'
        f'<div class="chg">from {p["roster"][0]}/15</div></div>'])
    th = ('<tr><th>Player</th><th>Pos</th><th class="n" title="Minutes per game this season, '
          'as played (not the model\'s rotation estimate)">Season MPG</th>'
          '<th class="n">Salary</th></tr>')
    before = p["before"].rename(columns={"leaving": "leaving"})
    return (f'<div class="money">{head}</div><div class="ba">'
            f'<div><h3>{esc(buyer)} now</h3><table class="tbl">{th}'
            + _roster_rows(before, "leaving") + "</table></div>"
            f'<div><h3>After the trade</h3><table class="tbl">{th}'
            + _roster_rows(p["after"], "new") + "</table></div></div>")


# --- team panel (h3b) ------------------------------------------------------------------------

PANEL_CSS = """<style>
.ff .panel { display:grid; grid-template-columns:minmax(0,7fr) minmax(0,3fr); gap:28px;
  align-items:start; }
.ff .panel > div { background:rgba(128,128,128,.07); border-radius:6px; padding:14px 16px 16px; }
.ff .panel h3 { font-family:'Barlow Condensed',sans-serif; font-size:22px; font-weight:600;
  margin:18px 0 8px; display:flex; align-items:baseline; gap:8px; }
.ff .panel h3:first-child { margin-top:0; }
.ff .panel h3 small { font-family:'Source Sans 3',sans-serif; font-size:14px; font-weight:400;
  opacity:.7; }
.ff .tiles { display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr));
  gap:10px; }
.ff a.tile { display:grid; grid-template-columns:64px minmax(0,1fr); gap:12px; align-items:center;
  padding:10px 12px; height:100%; box-sizing:border-box; border:1px solid var(--line); border-radius:6px; background:var(--paper);
  color:var(--ink); text-decoration:none; transition:box-shadow .12s; }
.ff a.tile:hover, .ff a.tile:focus-visible { box-shadow:0 0 0 2px var(--team); outline:none; }
.ff .tile .face { position:relative; width:64px; height:64px; border-radius:50%;
  background:var(--wash); overflow:hidden; }
.ff .tile .face span { position:absolute; inset:0; display:flex; align-items:center;
  justify-content:center; font:700 18px 'Barlow Condensed',sans-serif; color:var(--muted); }
.ff .tile .face i { position:absolute; inset:0; background:center 4px/120% auto no-repeat; }
.ff .tile .nm { font:600 20px/1.05 'Barlow Condensed',sans-serif; }
.ff .tile .ln { font-size:14px; color:var(--muted); line-height:1.35; white-space:nowrap;
  overflow:hidden; text-overflow:ellipsis; }
.ff .tile .nm { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.ff .tile .ln b { color:var(--ink); font-weight:600; }
.ff .tile .tier { display:inline-block; width:8px; height:8px; border-radius:50%;
  margin-right:4px; vertical-align:1px; }
.ff .tier.untouchable { background:var(--team); }
.ff .tier.prefer_keep { background:#C98A00; }
.ff .tier.available { background:transparent; box-shadow:inset 0 0 0 1.5px #1D6B3A; }
.ff .tile .hurt { color:#B42318; font-size:14px; }
.ff .tile .roles { color:var(--ink); white-space:normal; }
.ff .tile .thin { margin-left:2px; opacity:.7; }
.ff .tiles.small a.tile { grid-template-columns:52px minmax(0,1fr); padding:8px 12px; }
.ff .tiles.small .face { width:52px; height:52px; }
.ff .twoway { font-size:15px; }
.ff .twoway a { color:inherit; }
.ff .keyline { font-size:14px; opacity:.75; margin-top:12px; }
.ff .strip { display:flex; gap:6px; margin:0 0 16px; flex-wrap:wrap; }
.ff .strip a { display:flex; align-items:center; gap:7px; padding:5px 10px; border-radius:6px;
  border:1px solid var(--line); color:inherit; text-decoration:none; font-size:14.5px; }
.ff .strip a.on { border-color:var(--team); box-shadow:inset 0 0 0 1px var(--team);
  font-weight:600; }
.ff .strip .rk { font:600 15px 'Barlow Condensed',sans-serif; opacity:.6; }
.ff .strip .gb { opacity:.65; font-size:13px; }
.ff .picks-col .picks td { padding:5px 4px; }
.ff .picks-col .chip { font-size:13px; padding:1px 7px 1px 4px; margin:2px 3px 2px 0; }
.ff .picks-col .chip.own, .ff .picks-col .chip.owed { padding-left:7px; }
.ff .picks-col .picks td.yr { width:44px; font-size:17px; }
@media (max-width:1100px) { .ff .panel { grid-template-columns:1fr; } }
</style>"""

TIER_TEXT = {"Untouchable": ("untouchable", "Untouchable"),
             "Prefer to keep": ("prefer_keep", "Prefer to keep"),
             "Can be traded": ("available", "Can be traded")}


def _num1(x) -> str:
    return "" if x is None or pd.isna(x) else f"{float(x):.1f}"


def roster_tile(r, href: str, through: str) -> str:
    """One player: headshot, name, position and minutes, box line, salary, trade status."""
    pid = r.get("player_id")
    face = (f'<i style="background-image:url({HEADSHOT.format(pid=int(pid))})"></i>'
            if pid is not None and not pd.isna(pid)
            else f'<span>{esc(initials(r["player_name"]))}</span>')
    box = " ".join(f"<b>{_num1(r.get(k))}</b> {lab}" for k, lab in
                   (("pts", "pts"), ("reb", "reb"), ("ast", "ast")) if _num1(r.get(k)))
    mpg = _num1(r.get("mpg"))
    roles, thin = _text(r.get("roles_line")), _text(r.get("roles_note"))
    roles_tip = "Strongest role scores (0-100)" + (f"; {thin}" if thin else "")
    top = " · ".join(x for x in (_text(r.get("pos")), f"{mpg} mpg" if mpg else "no games")
                     if x)
    sal = money(r["cap_hit"]) if pd.notna(r.get("cap_hit")) else "two-way"
    tier = TIER_TEXT.get(_text(r.get("keep")))
    tier_html = (f'<span class="tier {tier[0]}" title="{tier[1]}"></span>' if tier else "")
    hurt = _text(r.get("injury"))
    if hurt:
        hurt = re.sub(r"~(\d{4}-\d{2}-\d{2})",
                      lambda m: f"{pd.Timestamp(m.group(1)):%b} {pd.Timestamp(m.group(1)).day}",
                      hurt)
    return (f'<a class="tile" href="{esc(href)}" target="_self" '
            f'aria-label="Open {esc(r["player_name"])}">'
            f'<div class="face">{face}</div>'
            f'<div><div class="nm" title="{esc(r["player_name"])}">{esc(r["player_name"])}</div>'
            f'<div class="ln">{esc(top)}</div>'
            + (f'<div class="ln">{box}</div>' if box else "")
            + (f'<div class="ln roles" title="{esc(roles_tip)}">{esc(roles)}'
               + ('<span class="thin" title="small sample">*</span>' if thin else "")
               + "</div>" if roles else "")
            + f'<div class="ln">{tier_html}{esc(sal)}'
            + (f" · {esc(through)}" if through and through != "two-way" else "") + "</div>"
            + (f'<div class="hurt">{esc(hurt)}</div>' if hurt else "")
            + "</div></a>")


def roster_panel(groups: dict, href, through, picks_html: str, picks_note: str) -> str:
    """Depth-chart roster on the left, draft picks on the right."""
    def tiles(df, small=False):
        return (f'<div class="tiles{" small" if small else ""}">'
                + "".join(roster_tile(r, href(r), through(r)) for _, r in df.iterrows())
                + "</div>")
    parts = []
    rot = groups["rotation"]
    if len(rot):
        parts.append(f"<h3>Rotation <small>top {len(rot)} healthy, by minutes</small></h3>"
                     + tiles(rot))
    if len(groups["bench"]):
        parts.append(f"<h3>Bench <small>{len(groups['bench'])}</small></h3>"
                     + tiles(groups["bench"], small=True))
    if len(groups["out"]):
        parts.append(f"<h3>Out <small>{len(groups['out'])}</small></h3>"
                     + tiles(groups["out"], small=True))
    if len(groups["two_way"]):
        names = ", ".join(f'<a href="{esc(href(r))}" target="_self">{esc(r["player_name"])}</a>'
                          for _, r in groups["two_way"].iterrows())
        parts.append(f'<h3>Two-way</h3><div class="twoway">{names}</div>')
    parts.append('<div class="keyline"><span class="tier untouchable"></span>Untouchable '
                 '&nbsp; <span class="tier prefer_keep"></span>Prefer to keep &nbsp; '
                 '<span class="tier available"></span>Available in trades. '
                 'Click a player for his percentiles and season stats.</div>')
    return (f'<div class="panel"><div>{"".join(parts)}</div>'
            f'<div class="picks-col"><h3>Draft picks <small>{esc(picks_note)}</small></h3>'
            f"{picks_html}</div></div>")


def standings_strip(window: pd.DataFrame, current: str) -> str:
    """Five teams around this one in its conference; each links to its page."""
    if not len(window):
        return ""
    cells = []
    for _, r in window.iterrows():
        gb = pd.to_numeric(r.get("games_back"), errors="coerce")
        gb_txt = "" if pd.isna(gb) else ("–" if gb == 0 else f"{gb:g} GB")
        on = ' class="on"' if r["team_slug"] == current else ""
        cells.append(f'<a href="?team={esc(r["team_slug"])}" target="_self"{on}>'
                     f'<span class="rk">{int(r["conference_rank"])}</span>'
                     f'<span class="mini" style="background-image:url({_logo(r["team_id"])})">'
                     f'</span>{esc(r["abbr"])} {esc(r["record"])}'
                     + (f' <span class="gb">{gb_txt}</span>' if gb_txt else "") + "</a>")
    return f'<nav class="strip" aria-label="Standings nearby">{"".join(cells)}</nav>'


def page_nav(team: str, page: str, state: dict, switch: str = "") -> str:
    """'Targets | Team' under the banner, and 'Switch team' at the right end of the same row
    (a <details>: the logo grid drops down below the row; no script needed). Links keep the
    team and the filters."""
    from urllib.parse import urlencode
    items = []
    for key, label in (("targets", "Targets"), ("team", "Team"), ("about", "How it works")):
        q = {"team": team, **({"page": key} if key != "targets" else {}), **state}
        on = ' class="on" aria-current="page"' if key == page else ""
        items.append(f'<a href="?{esc(urlencode(q))}" target="_self"{on}>{label}</a>')
    sw = (f'<details class="switch"><summary>Switch team</summary>'
          f'<div class="drop">{switch}</div></details>' if switch else "")
    return f'<nav class="pages" aria-label="Pages">{"".join(items)}{sw}</nav>'


# --- h7z: player pop-up (profile header, Overview panels, legends, trade tables) -----------

DIALOG_CSS = """<style>
.ff .prof { display:grid; grid-template-columns:minmax(0,5fr) minmax(0,6fr); gap:22px;
  border:1px solid var(--line); border-top:4px solid var(--seller); border-radius:6px;
  background:var(--paper); color:var(--ink); padding:14px 16px; }
.ff .prof .pl { display:grid; grid-template-columns:132px minmax(0,1fr); gap:14px;
  align-items:start; }
.ff .prof .pshot { position:relative; height:104px; border-radius:4px; overflow:hidden;
  background:var(--seller-tint); }
.ff .prof .pshot .head { position:absolute; inset:0; background:center bottom/cover no-repeat; }
.ff .prof .pshot .ini { position:absolute; inset:0; display:flex; align-items:center;
  justify-content:center; font:700 34px 'Barlow Condensed',sans-serif; color:var(--seller);
  opacity:.6; }
.ff .prof .pname { font:700 30px/1.02 'Barlow Condensed',sans-serif; margin:0; }
.ff .prof .pmeta { font-size:14px; color:var(--muted); margin:4px 0 8px; display:flex;
  flex-wrap:wrap; gap:2px 10px; align-items:center; }
.ff .prof .pmeta .tlogo { width:18px; height:18px; background:center/contain no-repeat; }
.ff .prof .tags { margin:0 0 6px; }
.ff .prof dl.facts { padding-left:0; display:grid; grid-template-columns:repeat(auto-fit,minmax(118px,1fr));
  gap:8px 14px; margin:0 0 6px; padding:0 0 8px; border-bottom:1px solid var(--line); }
.ff .prof dl.facts div { min-width:0; }
.ff .prof dl.facts dt { font-size:12.5px; color:var(--muted); margin:0; }
.ff .prof dl.facts dd { margin:0; font:600 19px/1.15 'Barlow Condensed',sans-serif;
  overflow-wrap:anywhere; }
.ff .prof dl.facts dd.plaus { font-family:'Source Sans 3',sans-serif; font-size:15px; }
.ff .prof .pr2 .row:first-child { margin-top:0; }
.ff .ovw { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:4px; }
.ff .ovw section { background:rgba(128,128,128,.07); border-radius:6px; padding:12px 14px; }
.ff .ovw h4 { font:600 18px 'Barlow Condensed',sans-serif; margin:0 0 6px; }
.ff .ovw dl { margin:0; padding:0; display:grid; grid-template-columns:minmax(96px,30%) minmax(0,1fr);
  gap:5px 12px; font-size:14.5px; line-height:1.4; }
.ff .ovw dt { color:var(--muted); margin:0; padding:0; }
.ff .ovw dd { margin:0; overflow-wrap:anywhere; }
.ff .secthead { font:600 22px 'Barlow Condensed',sans-serif; margin:18px 0 8px;
  padding-bottom:5px; border-bottom:1px solid rgba(128,128,128,.28); }
.ff .secthead:first-child { margin-top:4px; }
.ff .plegend { display:flex; flex-wrap:wrap; align-items:center; gap:6px 16px; font-size:13px;
  color:var(--muted); margin:2px 0 10px; }
.ff .plegend .scale { display:inline-flex; align-items:center; gap:6px; }
.ff .plegend .ramp { display:inline-block; width:160px; height:8px; border-radius:4px; }
.ff .plegend .few { display:inline-block; width:22px; height:8px; border-radius:4px;
  background:rgba(128,128,128,.2); vertical-align:0; margin-right:5px; }
.ff table.chg { width:100%; border-collapse:collapse; font-size:14px; margin:2px 0 6px; }
.ff table.chg th { text-align:left; font-weight:600; font-size:12.5px; color:var(--muted);
  padding:4px 8px; border-bottom:1px solid rgba(128,128,128,.28); }
.ff table.chg td { padding:4px 8px; border-bottom:1px solid rgba(128,128,128,.15);
  vertical-align:top; }
.ff table.chg .n { text-align:right; white-space:nowrap; font-variant-numeric:tabular-nums; }
.ff table.chg td.d { font-weight:600; }
.ff table.chg td.d.up { color:#1D6B3A; } .ff table.chg td.d.down { color:#B42318; }
.ff .mtag { font-size:12.5px; font-weight:600; padding:0 7px; border-radius:9px;
  white-space:nowrap; border:1px solid rgba(128,128,128,.45); }
.ff .ttag { font-size:12.5px; font-weight:600; white-space:nowrap; }
.ff .ttag.up { color:#1D6B3A; } .ff .ttag.down { color:#B42318; }
.ff .tsub { font:600 17px 'Barlow Condensed',sans-serif; margin:10px 0 2px; }
.ff .tnote { font-size:13px; color:var(--muted); margin:0 0 4px; }
.ff .rawlines { font-size:14px; line-height:1.5; }
@media (max-width:760px) {
  .ff .prof, .ff .ovw { grid-template-columns:1fr; }
  .ff .prof .pl { grid-template-columns:96px minmax(0,1fr); }
  .ff .prof .pshot { height:78px; }
  .ff .prof .pname { font-size:26px; }
  .ff .ovw dl { grid-template-columns:1fr; gap:0 0; }
  .ff .ovw dd { margin-bottom:6px; }
  .ff .pct .pr { grid-template-columns:minmax(0,1.25fr) minmax(72px,1fr) 52px; gap:8px; } }
div:has(> [role="dialog"]):has(.st-key-ff-dlgbar) { overflow:clip; }
[role="dialog"]:has(.st-key-ff-dlgbar) > h2 { position:relative; z-index:21; }
[data-testid="stLayoutWrapper"]:has(> .st-key-ff-dlgbar) { position:sticky; top:0;
  z-index:20; background:#fff; box-shadow:0 -34px 0 0 #fff; }
.st-key-ff-dlgbar { background:#fff; border-bottom:1px solid #E3E6EB; padding:6px 0 8px; }
.st-key-ff-dlgbar [data-testid="stHorizontalBlock"] { flex-wrap:nowrap !important;
  align-items:center; gap:8px; }
.st-key-ff-dlgbar [data-testid="stColumn"] { min-width:0 !important; }
.st-key-ff-dlgbar .barname { text-align:center; line-height:1.2; overflow:hidden; }
.st-key-ff-dlgbar .barname b { display:block; font:700 19px 'Barlow Condensed',sans-serif;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.st-key-ff-dlgbar .barname span { font-size:13px; opacity:.7; white-space:nowrap; }
@media (max-width:640px) {
  [role="dialog"] [data-testid="stTabs"] [role="tablist"] { flex-wrap:wrap; row-gap:2px; }
  .st-key-ff-dlgbar [data-testid="stColumn"]:not(:nth-child(2)) { flex:0 0 auto !important;
    width:auto !important; }
  .st-key-ff-dlgbar [data-testid="stColumn"]:nth-child(2) { flex:1 1 0 !important; }
  .st-key-ff-dlgbar button { padding:4px 8px; min-height:36px; }
  .st-key-ff-dlgbar button p { font-size:13px; white-space:nowrap; }
  .st-key-ff-dlgbar .barname b { font-size:16px; } }
</style>"""


def _shot_big(pid, name) -> str:
    if pid is not None and not pd.isna(pid):
        return (f'<div class="pshot"><div class="head" style="background-image:'
                f'url({HEADSHOT.format(pid=int(pid))})"></div></div>')
    return f'<div class="pshot"><span class="ini">{esc(initials(name))}</span></div>'


def _facts(pairs) -> str:
    """<dl> of label/value pairs; empty values are left out; (label, value, class)."""
    items = "".join(
        f'<div><dt>{esc(p[0])}</dt><dd{" class=" + chr(34) + p[2] + chr(34) if len(p) > 2 and p[2] else ""}>'
        f'{esc(p[1])}</dd></div>' for p in pairs if _text(p[1]))
    return f'<dl class="facts">{items}</dl>' if items else ""


def _pmeta(r, team_ids: dict, extra=()) -> str:
    slug = r.get("team_slug")
    tid = team_ids.get(slug) if slug else None
    logo = (f'<span class="tlogo" style="background-image:url({LOGO.format(tid=int(tid))})">'
            '</span>' if tid else "")
    parts = [x for x in extra if _text(x)]
    return f'<div class="pmeta">{logo}' + "".join(f"<span>{esc(x)}</span>" for x in parts) + "</div>"


def profile_header(r, kind: str, team_ids: dict, need_labels: set[str],
                   team_label: str) -> str:
    """The pop-up's player header (h7z) for targets, Big swings and upside: identity, tags
    and the quality (or upside) bar on the left; key facts and every deal line the grid
    card carries on the right."""
    prim = readable(colors(r["team_slug"])[1])
    if kind == "upside":
        html = upside_card(r, 0, team_ids)           # reuse its tags and bar, not its frame
        tags = html.split('<div class="tags">', 1)[1].split("</div>", 1)[0]
        score = r.get("upside_score")
        reasons = upside_reasons(r.get("why"))
        bar = ((f'<div class="row why">{esc(reasons[0][:1].upper() + reasons[0][1:])}'
                + (f"; {esc(reasons[1])}" if len(reasons) > 1 else "") + "</div>")
               if reasons else "") + _bar(score, f"Upside {score:.0%}" if pd.notna(score)
                                         else "Upside ?")
    else:
        roles = split_roles(r.get("role")) + ([short(r["def_primary"])]
                                              if r.get("def_primary") not in NO_ROLE
                                              and isinstance(r.get("def_primary"), str) else [])
        tags = "".join(f'<span class="tag{" fit" if t in need_labels else ""}">{esc(t)}</span>'
                       for t in dict.fromkeys(roles))
        q = r.get("quality_pct")
        skill = _text(r.get("skill_text"))
        skill = re.sub(r"\b(" + "|".join(map(re.escape, sorted(SHORT, key=len, reverse=True)))
                       + r")\b", lambda m: SHORT[m.group(1)], skill) if skill else ""
        bar = _bar(q, "Quality unknown (no NBA sample yet)" if pd.isna(q) else f"Quality {q:.0%}",
                   skill)
    label = _text(r.get("plausibility"))
    sweet = SWEETENER.get(_text(r.get("sweetener")), "")
    facts = _facts([("Salary", money(r.get("cap_hit"))),
                    ("Estimated price", PRICE.get(str(r.get("price_tier", ""))[:1], "")),
                    ("Picks in this package", sweet),
                    ("Deal type", label, "plaus " + PLAUSIBILITY_CLASS.get(label, "conv")
                     if label else "")])
    age = f"age {r['age']:.0f}" if pd.notna(r.get("age")) else ""
    meta = _pmeta(r, team_ids, (f"{team_label} {_text(r.get('team_record'))}".strip(), age,
                                _text(r.get("position"))))
    return (f'<div class="prof" style="--seller:{prim};--seller-tint:{tint(prim, .14)}">'
            f'<div class="pl">{_shot_big(r.get("nba_player_id"), r["player_name"])}<div>'
            f'<p class="pname">{esc(r["player_name"])}</p>{meta}'
            f'<div class="tags">{tags}</div>{bar}</div></div>'
            f'<div class="pr2">{facts}{card_details(r)}</div></div>')


def roster_profile(r, team_slug: str, team_label: str, team_ids: dict, through: str) -> str:
    """The pop-up header for a player on the team's own roster: everything the roster tile
    shows, laid out like the target header."""
    prim = readable(colors(team_slug)[1])
    mpg = _num1(r.get("mpg"))
    box = " · ".join(f"{_num1(r.get(k))} {lab}" for k, lab in
                     (("pts", "pts"), ("reb", "reb"), ("ast", "ast")) if _num1(r.get(k)))
    roles, thin = _text(r.get("roles_line")), _text(r.get("roles_note"))
    hurt = _text(r.get("injury"))
    if hurt:
        hurt = re.sub(r"~(\d{4}-\d{2}-\d{2})",
                      lambda m: f"{pd.Timestamp(m.group(1)):%b} {pd.Timestamp(m.group(1)).day}",
                      hurt)
    facts = _facts([("Salary", money(r["cap_hit"]) if pd.notna(r.get("cap_hit")) else "two-way"),
                    ("Signed through", _text(r.get("through"))),
                    ("Trade status", _text(r.get("keep"))),
                    ("Season MPG", f"{mpg} mpg" if mpg else "no games")])
    lines = ((f'<div class="row"><b>This season:</b> {esc(box)}</div>' if box else "")
             + (f'<div class="row"><b>Strongest roles:</b> {esc(roles)}'
                + (f' <span class="why">({esc(thin)})</span>' if thin else "") + "</div>"
                if roles else "")
             + (f'<div class="warn">{esc(hurt)}</div>' if hurt else ""))
    meta = _pmeta({"team_slug": team_slug}, team_ids,
                  (team_label, _text(r.get("pos")), through))
    return (f'<div class="prof" style="--seller:{prim};--seller-tint:{tint(prim, .14)}">'
            f'<div class="pl">{_shot_big(r.get("player_id"), r["player_name"])}<div>'
            f'<p class="pname">{esc(r["player_name"])}</p>{meta}</div></div>'
            f'<div class="pr2">{facts}{lines}</div></div>')


OVERVIEW_GROUPS = (
    ("Player", (("team", "Team"), ("contract", "Contract"), ("tradable", "Tradable now"),
                ("minutes", "Season minutes"))),
    ("Acquisition cost", (("price", "Estimated price"), ("big_price", "Big swings price"),
                          ("deal", "This package"), ("status", "Availability"),
                          ("tax", "Luxury tax"))),
    ("Trade mechanics", (("route", "How {team} gets him"), ("packages", "Packages"),
                         ("roster", "Roster"))),
    ("Scouting", (("offense", "Offense"), ("defense", "Defense (activity)"))),
)


def overview_panels(d: dict, team_label: str) -> str:
    """The Overview tab (h7z): the player_detail fields in four labelled groups. Every field
    the old list showed appears once; empty optional fields are left out as before."""
    out = []
    for title, fields in OVERVIEW_GROUPS:
        rows = []
        for key, label in fields:
            v = _text(d.get(key))
            if key == "minutes" and v and _text(d.get("minutes_last")):
                v = f"{v} ({d['minutes_last']})"
            if v:
                rows.append(f"<dt>{esc(label.format(team=team_label))}</dt><dd>{esc(v)}</dd>")
        if rows:
            out.append(f'<section><h4>{esc(title)}</h4><dl>{"".join(rows)}</dl></section>')
    return f'<div class="ovw">{"".join(out)}</div>'


def pct_legend() -> str:
    """The colour scale the percentile and role-score bars use (pct_color), and the grey of
    a number with too few attempts to rank."""
    stops = ", ".join(f"{pct_color(p)} {p}%" for p in (0, 25, 50, 75, 100))
    return (f'<div class="plegend"><span class="scale">0<span class="ramp" style="background:'
            f'linear-gradient(90deg, {stops})"></span>100</span>'
            '<span>blue = low, grey = middle, red = high (100 is best)</span>'
            '<span><span class="few"></span>too few attempts to rank</span></div>')


# trade tab tables: parsed from the two fixed formats in src.package_fit (minutes_text,
# change_text). Anything that doesn't parse falls back to the original text (h7z).
_MIN_RE = re.compile(r"^(?P<name>.+?) (?P<b0>-?\d+) -> (?P<b1>-?\d+)(?: \((?P<tag>[^()]*)\))?$")
_COV_RE = re.compile(r"^(?P<fam>.+?) (?P<b0>-?\d+) -> (?P<b1>-?\d+) mpg \((?P<tier>[^()]*)\)$")
TIER_ORDER = {"need": 0, "moderate": 1, "ok": 2}
TIER_WORDS = {"need": "Need", "moderate": "Weaker", "ok": "Fine",
              "not enough data": "Not enough data"}


def split_entries(txt) -> list[str]:
    """'a; b (x; y); c' -> ['a', 'b (x; y)', 'c']: split on '; ' outside parentheses."""
    t = _text(txt)
    out, depth, cur = [], 0, ""
    i = 0
    while i < len(t):
        ch = t[i]
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and t.startswith("; ", i):
            out.append(cur)
            cur, i = "", i + 2
            continue
        cur += ch
        i += 1
    if cur:
        out.append(cur)
    return out


def parse_minutes(txt) -> list[dict] | None:
    """minutes_text entries as rows; None if any entry doesn't match the format."""
    rows = []
    for e in split_entries(txt):
        m = _MIN_RE.match(e)
        if not m:
            return None
        rows.append({"name": m["name"], "now": int(m["b0"]), "after": int(m["b1"]),
                     "tag": m["tag"] or ""})
    return rows


def parse_coverage(txt) -> list[dict] | None:
    rows = []
    for e in split_entries(txt):
        m = _COV_RE.match(e)
        if not m:
            return None
        tiers = [x.strip() for x in m["tier"].split(" -> ")]
        if len(tiers) not in (1, 2):
            return None
        rows.append({"family": m["fam"], "now": int(m["b0"]), "after": int(m["b1"]),
                     "tier_now": tiers[0], "tier_after": tiers[-1]})
    return rows


def _signed(d: int) -> str:
    return f"+{d}" if d > 0 else (f"−{abs(d)}" if d < 0 else "0")


def _mtag(tag: str) -> str:
    if not tag:
        return ""
    words = [w.strip() for w in tag.split("; ")]
    nice = {"new": "New", "leaves": "Leaves"}
    return " ".join(f'<span class="mtag">{esc(nice.get(w, w[:1].upper() + w[1:]))}</span>'
                    for w in words)


def _rawlines(txt) -> str:
    return ('<div class="rawlines">' + "<br>".join(esc(x.replace(" -> ", " → "))
                                                   for x in split_entries(txt)) + "</div>")


def minutes_table(txt) -> str:
    """Estimated rotation minutes, now and after, with a signed change (neutral: a player's
    minutes going down isn't a loss in itself) and the new / leaves / expanded-role tags."""
    if not _text(txt):
        return ""
    rows = parse_minutes(txt)
    if rows is None:
        return _rawlines(txt)
    body = "".join(
        f'<tr><td>{esc(r["name"])}</td><td class="n">{r["now"]}</td>'
        f'<td class="n">{r["after"]}</td><td class="n d">{_signed(r["after"] - r["now"])}</td>'
        f'<td>{_mtag(r["tag"])}</td></tr>' for r in rows)
    return ('<table class="chg"><thead><tr><th>Player</th><th class="n">Now</th>'
            '<th class="n">After</th><th class="n">Change</th><th></th></tr></thead>'
            f"<tbody>{body}</tbody></table>")


def coverage_table(txt) -> str:
    """Role coverage now and after (mpg), the change in green (more) or red (less), and the
    tier, marked when it moves up or down."""
    if not _text(txt):
        return ""
    rows = parse_coverage(txt)
    if rows is None:
        return _rawlines(txt)
    out = []
    for r in rows:
        d = r["after"] - r["now"]
        cls = "up" if d > 0 else "down" if d < 0 else ""
        a, b = r["tier_now"], r["tier_after"]
        if a == b:
            tier = f'<span class="ttag">{esc(TIER_WORDS.get(a, a))}</span>'
        else:
            move = TIER_ORDER.get(b, 1) - TIER_ORDER.get(a, 1)
            arrow = "up" if move > 0 else "down" if move < 0 else ""
            sym = "▲ " if move > 0 else "▼ " if move < 0 else ""
            tier = (f'<span class="ttag {arrow}">{sym}{esc(TIER_WORDS.get(a, a))} → '
                    f'{esc(TIER_WORDS.get(b, b))}</span>')
        out.append(f'<tr><td>{esc(r["family"])}</td><td class="n">{r["now"]}</td>'
                   f'<td class="n">{r["after"]}</td><td class="n d {cls}">{_signed(d)}</td>'
                   f"<td>{tier}</td></tr>")
    return ('<table class="chg"><thead><tr><th>Role family</th><th class="n">Now</th>'
            '<th class="n">After</th><th class="n">Change (mpg)</th><th>Tier</th></tr>'
            f'</thead><tbody>{"".join(out)}</tbody></table>')


def anchor_id(heading: str) -> str:
    """The id Streamlit gives a markdown heading (lower case, punctuation dropped, spaces
    to hyphens), for the How it works section links (h7z)."""
    t = re.sub(r"[^a-z0-9\s-]", "", heading.lower())
    return re.sub(r"[\s-]+", "-", t).strip("-")
