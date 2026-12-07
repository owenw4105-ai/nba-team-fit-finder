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
    return f"""<style>{fonts}
.ff {{ --team:{prim}; --team2:{sec}; --ink:#1B1F27; --muted:#5B6472; --line:#E3E6EB;
  --paper:#FFFFFF; --wash:#F3F5F8; font-family:'Source Sans 3',system-ui,sans-serif;
  color:var(--ink); font-size:15px; line-height:1.45; }}
.ff h1,.ff h2,.ff .num,.ff .name {{ font-family:'Barlow Condensed','Arial Narrow',sans-serif; }}
.ff .band {{ display:grid; grid-template-columns:auto 1fr auto; gap:20px; align-items:center;
  background:var(--team); color:#fff; padding:18px 24px; border-radius:6px;
  border-bottom:6px solid var(--team2); }}
.ff .band .logo {{ width:76px; height:76px; background:#fff center/62px no-repeat;
  border-radius:50%; }}
.ff .band h1 {{ font-size:44px; line-height:1; margin:0; font-weight:700; color:#fff; }}
.ff .band .sub {{ margin-top:6px; opacity:.92; font-size:16px; }}
.ff .badge {{ display:inline-block; padding:1px 9px; border-radius:999px; font-weight:600;
  font-size:13px; background:rgba(255,255,255,.18); margin-left:8px; }}
.ff .stats {{ display:flex; gap:26px; text-align:right; }}
.ff .stats .num {{ font-size:34px; font-weight:600; line-height:1; }}
.ff .stats .lab {{ font-size:13px; opacity:.85; }}
.ff h2 {{ font-size:26px; font-weight:600; margin:26px 0 10px; color:var(--ink); }}
.ff .needs {{ display:grid; grid-template-columns:1fr 1fr; gap:24px; }}
.ff .needs h3 {{ font-size:15px; font-weight:600; margin:0 0 8px; color:var(--muted); }}
.ff .need {{ display:grid; grid-template-columns:160px 1fr 200px; gap:12px;
  align-items:center; padding:5px 0; border-bottom:1px solid var(--line); }}
.ff .need .bar {{ height:8px; background:var(--wash); border-radius:4px; overflow:hidden; }}
.ff .need .bar span {{ display:block; height:100%; background:var(--team); }}
.ff .need .when {{ font-size:13px; color:var(--muted); text-align:right; }}
.ff .need .who {{ grid-column:1 / -1; font-size:13px; color:var(--muted); margin-top:-3px; }}
.ff .cards {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(420px,1fr));
  gap:14px; }}
.ff .card {{ display:grid; grid-template-columns:118px 1fr; background:var(--paper);
  border:1px solid var(--line); border-left:6px solid var(--seller); border-radius:4px;
  overflow:hidden; }}
.ff .card .shot {{ position:relative; background:var(--seller-tint); display:flex;
  align-items:flex-end; justify-content:center; min-height:150px; }}
.ff .card .shot .ini {{ position:absolute; inset:0; display:flex; align-items:center;
  justify-content:center; font-family:'Barlow Condensed',sans-serif; font-size:40px;
  font-weight:700; color:var(--seller); opacity:.55; }}
.ff .card .shot .head {{ position:absolute; inset:0; background-size:cover;
  background-position:center bottom; background-repeat:no-repeat; }}
.ff .card .shot .tlogo {{ position:absolute; top:6px; left:6px; width:28px; height:28px;
  background-size:contain; background-repeat:no-repeat; }}
.ff .card .rank {{ position:absolute; top:4px; right:8px; font-family:'Barlow Condensed',
  sans-serif; font-size:22px; font-weight:700; color:var(--seller); }}
.ff .card .body {{ padding:10px 14px 12px; }}
.ff .card .name {{ font-size:24px; font-weight:700; line-height:1.05; }}
.ff .card .meta {{ font-size:13px; color:var(--muted); display:flex; gap:12px; }}
.ff .tags {{ margin:6px 0 4px; display:flex; flex-wrap:wrap; gap:5px; }}
.ff .tag {{ font-size:12.5px; padding:1px 8px; border-radius:3px; background:var(--wash);
  border:1px solid var(--line); }}
.ff .tag.fit {{ background:var(--team); border-color:var(--team); color:#fff; }}
.ff .row {{ font-size:13.5px; margin-top:4px; }}
.ff .row b {{ font-weight:600; }}
.ff .price {{ float:right; font-family:'Barlow Condensed',sans-serif; font-weight:600;
  font-size:17px; color:var(--ink); }}
.ff .q {{ display:flex; align-items:center; gap:8px; margin-top:6px; font-size:13px; }}
.ff .q .bar {{ flex:0 0 70px; height:6px; background:var(--wash); border-radius:3px; }}
.ff .q .bar span {{ display:block; height:100%; border-radius:3px; background:var(--ink); }}
.ff .warn {{ color:#B42318; font-size:13px; margin-top:4px; }}
.ff .keep {{ color:#8A5A00; }}
/* Streamlit's own widgets pick up the team color instead of the default red */
span[data-baseweb="tag"] {{ background-color:{prim} !important; }}
div[data-baseweb="slider"] div[role="slider"] {{ background-color:{prim} !important; }}
button[data-baseweb="tab"][aria-selected="true"] {{ color:{prim} !important; }}
div[data-baseweb="tab-highlight"] {{ background-color:{prim} !important; }}
@media (max-width:760px) {{ .ff .band {{ grid-template-columns:1fr; }}
  .ff .stats {{ text-align:left; }} .ff .needs {{ grid-template-columns:1fr; }}
  .ff .cards {{ grid-template-columns:1fr; }} }}
</style>"""


# --- pieces ---------------------------------------------------------------------------------

def team_band(slug: str, name: str, record: str, posture: str, team_id, stats: list) -> str:
    """stats: [(value text, label), ...] shown on the right."""
    label = {"buyer": "Contender", "seller": "Seller", "middle": "Middle"}.get(posture, posture)
    logo = (f'<div class="logo" style="background-image:url({LOGO.format(tid=int(team_id))})">'
            '</div>' if team_id else "<div></div>")
    st = "".join(f'<div><div class="num">{esc(v)}</div><div class="lab">{esc(lab)}</div></div>'
                 for v, lab in stats)
    return (f'<div class="band">{logo}<div><h1>{esc(name)}</h1>'
            f'<div class="sub">{esc(record)}<span class="badge">{esc(label)}</span></div></div>'
            f'<div class="stats">{st}</div></div>')


def needs_block(needs: pd.DataFrame, top: int = 6) -> str:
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


def how_line(r) -> str:
    if r.get("route") == "picks only (trade exception)":
        s = "Absorb into a trade exception"
    elif r.get("route") == "two-way slot":
        s = "Two-way slot"
    else:
        send = str(r.get("send_out") or "")
        m = re.search(r"\(from (\w+ \d+)\)$", send)
        names = re.sub(r"\s*\(from .*\)$", "", send).split(" + ") if send else []
        s = "Send " + " + ".join(short_name(n) for n in names if n)
        if m:
            s += f", from {m.group(1)}"
    return s


def target_card(r, rank: int, team_ids: dict, need_labels: set[str]) -> str:
    slug = r["team_slug"]
    _, prim, _ = colors(slug)
    pid = r.get("nba_player_id")
    head = (f'<div class="head" style="background-image:url({HEADSHOT.format(pid=int(pid))})">'
            '</div>' if pid is not None and not pd.isna(pid) else "")
    tid = team_ids.get(slug)
    tlogo = (f'<div class="tlogo" style="background-image:url({LOGO.format(tid=int(tid))})">'
             '</div>' if tid else "")
    roles = split_roles(r.get("role")) + ([short(r["def_primary"])]
                                          if r.get("def_primary") not in NO_ROLE
                                          and isinstance(r.get("def_primary"), str) else [])
    tags = "".join(f'<span class="tag{" fit" if t in need_labels else ""}">{esc(t)}</span>'
                   for t in dict.fromkeys(roles))
    q = r.get("quality_pct")
    qtxt = "Quality unknown (no NBA sample yet)" if pd.isna(q) else f"Quality {q:.0%}"
    skill = r.get("skill_text") if isinstance(r.get("skill_text"), str) else ""
    skill = re.sub(r"\b(" + "|".join(map(re.escape, sorted(SHORT, key=len, reverse=True)))
                   + r")\b",
                   lambda m: SHORT[m.group(1)], skill) if skill else ""
    price = PRICE.get(str(r.get("price_tier", ""))[:1], "")
    keep = r.get("uses_keep")
    warn = []
    if isinstance(r.get("injury"), str) and r["injury"]:
        txt = r["injury"]
        m = re.search(r"~(\d{4}-\d{2}-\d{2})", txt)
        if m:
            d = pd.Timestamp(m.group(1))
            txt = txt.replace(m.group(0), f"about {d:%b} {d.day}")
        warn.append(txt[:1].upper() + txt[1:])
    from_team = colors(slug)[0]
    meta = "".join(f"<span>{x}</span>" for x in [
        f"{esc(from_team)} {esc(r['team_record'])}",
        f"age {r['age']:.0f}" if pd.notna(r.get("age")) else "",
        f"{money(r['cap_hit'])} this season"] if x)
    return f"""<div class="card" style="--seller:{prim};--seller-tint:{tint(prim, .14)}">
<div class="shot"><span class="ini">{esc(initials(r["player_name"]))}</span>{head}{tlogo}
<span class="rank">{rank}</span></div>
<div class="body"><span class="price">{esc(price)}</span>
<div class="name">{esc(r["player_name"])}</div><div class="meta">{meta}</div>
<div class="tags">{tags}</div>
<div class="row"><b>How:</b> {esc(how_line(r))}{
        f' <span class="keep">(costs {esc(short_name(keep))}, a keeper)</span>'
        if isinstance(keep, str) and keep else ""}</div>
<div class="row"><b>Fills:</b> {esc(", ".join(dict.fromkeys(
        short(x.replace(" (until return)", "")) for x in str(r.get("fills") or "").split("; ")
        if x and not x.startswith(("perimeter minutes", "big minutes"))))) or "open minutes"}</div>
<div class="q"><div class="bar"><span style="width:{0 if pd.isna(q) else q * 100:.0f}%">
</span></div><span>{qtxt}{f" ({esc(skill)})" if skill else ""}</span></div>
{"".join(f'<div class="warn">{esc(w)}</div>' for w in warn)}
</div></div>"""


def cards(targets: pd.DataFrame, team_ids: dict, need_labels: set[str], n: int = 8) -> str:
    return '<div class="cards">' + "".join(
        target_card(r, i + 1, team_ids, need_labels)
        for i, (_, r) in enumerate(targets.head(n).iterrows())) + "</div>"
