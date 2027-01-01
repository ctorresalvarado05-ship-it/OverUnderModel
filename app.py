import math
import re
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Model Sheet", layout="centered")

DECAY_HALF_LIFE_DAYS = 45.0
FORM_BLEND_WEIGHT = 0.35
PSEUDO_GAMES = 4.0
RHO = -0.13

PSEUDO_PACE, PSEUDO_ORTG, PSEUDO_DRTG = 3.0, 5.0, 8.0
HOME_COURT_ADJ = 3.5
SIGMA_NBA = 19.0
SIGMA_EUROLEAGUE = 16.0

HOME_COLS = ["home_team_name", "home_team", "home", "team_a"]
AWAY_COLS = ["away_team_name", "away_team", "away", "team_b"]
HG_COLS = ["home_team_goal_count", "home_goal_count", "home_goals", "fthg", "hg", "goals_home"]
AG_COLS = ["away_team_goal_count", "away_goal_count", "away_goals", "ftag", "ag", "goals_away"]
DATE_COLS = ["timestamp", "date_unix", "date_gmt", "date", "match_date", "datetime"]
STATUS_COLS = ["status", "match_status", "state"]
COMPLETED = {"complete", "completed", "final", "ft", "finished", "aet", "pen"}


def pick_col(df: pd.DataFrame, cands: list[str], req: bool = True):
    low = {str(c).lower().strip(): c for c in df.columns}
    for c in cands:
        if c in low:
            return low[c]
    if req:
        raise ValueError(f"Missing column. Tried {cands}. Found: {list(df.columns)}")
    return None


def parse_dates(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().sum() > 0 and (num.notna().sum() / max(int(s.notna().sum()), 1)) > 0.8:
        unit = "ms" if float(num.max()) > 1e11 else "s"
        return pd.to_datetime(num, unit=unit, utc=True, errors="coerce")
    return pd.to_datetime(s, utc=True, errors="coerce")


def shrink_rate(rate: float, n: float, prior: float, pseudo: float) -> float:
    if n <= 0:
        return prior
    return prior if (n + pseudo) <= 0 else (n * rate + pseudo * prior) / (n + pseudo)


def shrink_val(v: float, n: float, prior: float, pseudo: float) -> float:
    return prior if (n + pseudo) <= 0 else (n * v + pseudo * prior) / (n + pseudo)


def dec_odds(p: float) -> str:
    return f"{1.0 / p:.2f}" if p > 0.001 else "-"


def am_odds(p: float) -> str:
    if p <= 0.001 or p >= 0.999:
        return "-"
    if p >= 0.5:
        return str(-int(round(p / (1.0 - p) * 100)))
    return "+" + str(int(round((1.0 - p) / p * 100)))


def heat_bg(p: float, dark: bool) -> str:
    if dark:
        if p >= 0.70:
            return "#14532d"
        if p >= 0.55:
            return "#166534"
        if p >= 0.45:
            return "#242c3d"
        if p >= 0.30:
            return "#7c2d12"
        return "#7f1d1d"
    if p >= 0.70:
        return "#2e7d32"
    if p >= 0.55:
        return "#81c784"
    if p >= 0.45:
        return "#e2e8f0"
    if p >= 0.30:
        return "#ffab91"
    return "#e57373"


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def dc_tau(x: int, y: int, lh: float, la: float, rho: float = RHO) -> float:
    if x == 0 and y == 0:
        return max(0.0, 1.0 - lh * la * rho)
    if x == 0 and y == 1:
        return max(0.0, 1.0 + lh * rho)
    if x == 1 and y == 0:
        return max(0.0, 1.0 + la * rho)
    if x == 1 and y == 1:
        return max(0.0, 1.0 - rho)
    return 1.0


def step_line(key: str, delta: float) -> None:
    current = float(st.session_state.get(key, 200.0))
    st.session_state[key] = round(max(0.0, current + delta), 1)


def toggle_theme() -> None:
    st.session_state["dark_mode"] = not bool(st.session_state.get("dark_mode", True))


@st.cache_data(show_spinner=False)
def load_football_leagues(root_str: str) -> dict:
    src = Path(root_str) / "data" / "football"
    if not src.exists():
        src = Path(root_str) / "data" / "footystats"
    if not src.exists():
        return {}

    leagues = {}
    for p in sorted(src.rglob("*.csv")):
        if not p.is_file():
            continue
        try:
            df = pd.read_csv(p)
            ch, ca = pick_col(df, HOME_COLS), pick_col(df, AWAY_COLS)
            chg, cag = pick_col(df, HG_COLS), pick_col(df, AG_COLS)
            cd, cs = pick_col(df, DATE_COLS), pick_col(df, STATUS_COLS, False)
        except Exception:
            continue

        df["home_team"] = df[ch].astype(str).str.strip()
        df["away_team"] = df[ca].astype(str).str.strip()
        df["match_dt"] = parse_dates(df[cd])
        df["hg"] = pd.to_numeric(df[chg], errors="coerce")
        df["ag"] = pd.to_numeric(df[cag], errors="coerce")
        has_s = df["hg"].notna() & df["ag"].notna()
        played = (
            df[df[cs].astype(str).str.lower().str.strip().isin(COMPLETED) & has_s].copy()
            if cs
            else df[has_s].copy()
        )
        if played.empty:
            continue

        avg_h = max(float(played["hg"].mean()), 0.2)
        avg_a = max(float(played["ag"].mean()), 0.2)
        avg_all = max((avg_h + avg_a) / 2.0, 0.2)
        vd = played["match_dt"].dropna()
        ref = vd.max() if not vd.empty else pd.Timestamp.now(tz="UTC")
        dr = math.log(2.0) / DECAY_HALF_LIFE_DAYS

        recs = []
        for _, r in played.iterrows():
            days = max(0.0, (ref - r["match_dt"]).total_seconds() / 86400.0) if pd.notna(r["match_dt"]) else 30.0
            w = math.exp(-dr * days)
            recs.append((r["home_team"], "H", float(r["hg"]), float(r["ag"]), w))
            recs.append((r["away_team"], "A", float(r["ag"]), float(r["hg"]), w))
        tm = pd.DataFrame(recs, columns=["club", "venue", "gf", "ga", "w"])

        ratings = {}
        for club in sorted(tm["club"].unique()):
            sub = tm[tm["club"] == club]
            sh, sa = sub[sub["venue"] == "H"], sub[sub["venue"] == "A"]
            n_all = float(len(sub))
            w_all = float(sub["w"].sum())

            gf_rate = float(sub["gf"].mean()) if n_all > 0 else avg_all
            ga_rate = float(sub["ga"].mean()) if n_all > 0 else avg_all
            w_gf_rate = float((sub["gf"] * sub["w"]).sum()) / w_all if w_all > 0 else gf_rate
            w_ga_rate = float((sub["ga"] * sub["w"]).sum()) / w_all if w_all > 0 else ga_rate

            oa = shrink_rate(gf_rate, n_all, avg_all, PSEUDO_GAMES) / avg_all
            od = shrink_rate(ga_rate, n_all, avg_all, PSEUDO_GAMES) / avg_all
            fa = shrink_rate(w_gf_rate, w_all, avg_all, PSEUDO_GAMES) / avg_all
            fd = shrink_rate(w_ga_rate, w_all, avg_all, PSEUDO_GAMES) / avg_all

            if len(sh) > 0:
                ha = shrink_rate(float(sh["gf"].mean()), float(len(sh)), avg_h, PSEUDO_GAMES) / avg_h
                hd = shrink_rate(float(sh["ga"].mean()), float(len(sh)), avg_a, PSEUDO_GAMES) / avg_a
            else:
                ha, hd = oa, od

            if len(sa) > 0:
                aa = shrink_rate(float(sa["gf"].mean()), float(len(sa)), avg_a, PSEUDO_GAMES) / avg_a
                ad = shrink_rate(float(sa["ga"].mean()), float(len(sa)), avg_h, PSEUDO_GAMES) / avg_h
            else:
                aa, ad = oa, od

            ratings[club] = {
                "h_att": (1.0 - FORM_BLEND_WEIGHT) * ha + FORM_BLEND_WEIGHT * fa,
                "h_def": (1.0 - FORM_BLEND_WEIGHT) * hd + FORM_BLEND_WEIGHT * fd,
                "a_att": (1.0 - FORM_BLEND_WEIGHT) * aa + FORM_BLEND_WEIGHT * fa,
                "a_def": (1.0 - FORM_BLEND_WEIGHT) * ad + FORM_BLEND_WEIGHT * fd,
            }

        title = p.parent.name if p.parent != src else re.sub(r"[-_]+", " ", p.stem).title()
        leagues[title] = {"avg_h": avg_h, "avg_a": avg_a, "teams": sorted(ratings.keys()), "ratings": ratings}
    return leagues


def load_ratings_csv(path: Path, is_euro: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    m = {str(c).lower().strip(): c for c in df.columns}
    c_club = m.get("club") or m.get("team") or m.get("team_name")
    c_gms = m.get("gms") or m.get("gp") or m.get("g") or m.get("games")
    if is_euro:
        c_pace = m.get("pace/40") or m.get("pace 40") or m.get("pace40") or m.get("pace_40") or m.get("pace")
    else:
        c_pace = m.get("pace/48") or m.get("pace 48") or m.get("pace48") or m.get("pace_48") or m.get("pace")
    c_ortg = m.get("ortg") or m.get("ortg/100") or m.get("off_rtg") or m.get("o_rtg")
    c_drtg = m.get("drtg") or m.get("drtg/100") or m.get("def_rtg") or m.get("d_rtg")
    if not all([c_club, c_pace, c_ortg, c_drtg]):
        raise ValueError("Missing columns")
    return pd.DataFrame({
        "Club": df[c_club].astype(str).str.strip(),
        "GMS": pd.to_numeric(df[c_gms], errors="coerce").fillna(20.0) if c_gms else 20.0,
        "PACE": pd.to_numeric(df[c_pace], errors="coerce"),
        "ORTG": pd.to_numeric(df[c_ortg], errors="coerce"),
        "DRTG": pd.to_numeric(df[c_drtg], errors="coerce"),
    }).dropna(subset=["PACE", "ORTG", "DRTG"])


@st.cache_data(show_spinner=False)
def load_basketball_leagues(root_str: str) -> dict:
    src = Path(root_str) / "data" / "basketball"
    if not src.exists():
        return {}
    leagues = {}
    for ld in sorted(src.iterdir()):
        if not ld.is_dir():
            continue
        csvs = [p for p in sorted(ld.glob("*.csv")) if "slate" not in p.stem.lower() and "schedule" not in p.stem.lower()]
        if not csvs:
            continue
        is_euro = "euro" in ld.name.lower()
        try:
            rdf = load_ratings_csv(csvs[-1], is_euro=is_euro)
        except Exception:
            continue
        if rdf.empty:
            continue
        avg_p = float(rdf["PACE"].mean())
        avg_o = float(rdf["ORTG"].mean())
        avg_d = float(rdf["DRTG"].mean())
        ratings = {}
        for _, r in rdf.iterrows():
            gms = float(r["GMS"])
            ratings[r["Club"]] = {
                "pace": shrink_val(float(r["PACE"]), gms, avg_p, PSEUDO_PACE),
                "ortg": shrink_val(float(r["ORTG"]), gms, avg_o, PSEUDO_ORTG),
                "drtg": shrink_val(float(r["DRTG"]), gms, avg_d, PSEUDO_DRTG),
            }
        default_line = 164.0 if is_euro else 228.5
        sigma_total = SIGMA_EUROLEAGUE if is_euro else SIGMA_NBA
        pace_label = "Pace/40" if is_euro else "Pace/48"
        leagues[ld.name] = {
            "is_euro": is_euro,
            "avg_pace": avg_p,
            "avg_ortg": avg_o,
            "avg_drtg": avg_d,
            "default_line": default_line,
            "sigma_total": sigma_total,
            "pace_label": pace_label,
            "teams": sorted(ratings.keys()),
            "ratings": ratings,
        }
    return leagues


CSS_TEMPLATE = """
<style>
html, body, [class*="stApp"], .stMarkdown, .stSelectbox, .stNumberInput, .stButton, button, input, select, label, p, span, div {
    font-family: Arial, Helvetica, sans-serif !important;
}
[data-testid="stAppViewContainer"] {
    background: __BG_APP__ !important;
    color: __TEXT_MAIN__ !important;
    overflow-x: hidden !important;
}
[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer {
    display: none !important;
}
.block-container {
    max-width: 440px !important;
    width: 100% !important;
    padding: 0.35rem 0.5rem 0.5rem 0.5rem !important;
    overflow-x: hidden !important;
}
div[data-testid="stVerticalBlock"] > div { gap: 0.16rem; }
div[data-testid="stHorizontalBlock"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 0.3rem !important;
    align-items: flex-end !important;
    width: 100% !important;
    max-width: 100% !important;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
    flex: 1 1 0 !important;
    min-width: 0 !important;
    width: auto !important;
}
.top-row > div[data-testid="column"]:last-child,
.stepper-row > div[data-testid="column"]:first-child,
.stepper-row > div[data-testid="column"]:last-child {
    flex: 0 0 46px !important;
    width: 46px !important;
}
.stepper-row > div[data-testid="column"]:nth-child(2) {
    flex: 1 1 0 !important;
}
div[data-testid="stSelectbox"] label, div[data-testid="stNumberInput"] label {
    font-size: 0.58rem !important;
    color: __TEXT_SUB__ !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.35px;
    line-height: 1.0 !important;
    margin-bottom: -0.35rem !important;
}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
    background-color: __BG_CARD__ !important;
    border-color: __BORDER__ !important;
    color: __TEXT_MAIN__ !important;
    border-radius: 6px !important;
    min-height: 1.9rem !important;
    height: 1.9rem !important;
    font-size: 0.82rem !important;
}
div[data-baseweb="select"] span {
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    white-space: nowrap !important;
}
div[data-baseweb="input"] input {
    padding: 0.15rem 0.4rem !important;
    font-size: 0.84rem !important;
    font-weight: 700 !important;
    font-variant-numeric: tabular-nums !important;
}
.stButton > button {
    background: __BG_CARD__ !important;
    color: __TEXT_MAIN__ !important;
    border: 1px solid __BORDER__ !important;
    border-radius: 6px !important;
    min-height: 1.9rem !important;
    height: 1.9rem !important;
    padding: 0 !important;
    font-weight: 700 !important;
    font-size: 0.8rem !important;
    white-space: nowrap !important;
}
.stButton > button:hover {
    border-color: __ACCENT__ !important;
    color: __ACCENT__ !important;
}
.kpi-strip {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    background: __BG_CARD__;
    border: 1px solid __BORDER__;
    border-radius: 7px;
    padding: 4px 8px;
    margin: 2px 0;
    font-size: 11.5px;
}
.kpi-main {
    font-weight: 700;
    color: __TEXT_MAIN__;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.kpi-sub {
    color: __TEXT_SUB__;
    font-size: 10.5px;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
table.sheet {
    width: 100%;
    table-layout: fixed;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 12px;
    line-height: 1.12;
    background: __BG_CARD__;
    border: 1px solid __BORDER__;
    border-radius: 7px;
    overflow: hidden;
}
table.sheet td, table.sheet th {
    border-bottom: 1px solid __BORDER__;
    border-right: 1px solid __BORDER__;
    padding: 4px 5px;
    overflow-wrap: anywhere;
    vertical-align: middle;
}
table.sheet td:last-child, table.sheet th:last-child { border-right: none; }
table.sheet tr:last-child td { border-bottom: none; }
.col-hdr th {
    background: __MKT_BG__;
    color: __TEXT_SUB__;
    font-size: 9.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.35px;
    padding: 3px 5px;
    text-align: left;
}
.col-hdr th.num { text-align: right; }
.group-gap td { border: none !important; height: 3px; padding: 0 !important; background: __BG_APP__; }
.team-lbl { background: __BG_MUTED__; color: __TEXT_MAIN__; font-weight: 700; width: 34%; }
.h-cell { background: __H_BG__; color: __H_FG__; font-weight: 700; width: 22%; }
.h-val { background: __H_BG__; color: __H_FG__; font-weight: 700; text-align: right; font-variant-numeric: tabular-nums; }
.a-cell { background: __A_BG__; color: __A_FG__; font-weight: 700; width: 22%; }
.a-val { background: __A_BG__; color: __A_FG__; font-weight: 700; text-align: right; font-variant-numeric: tabular-nums; }
.mkt-cell { background: __MKT_BG__; color: __TEXT_MAIN__; width: 25%; font-weight: 700; }
.side-cell { background: __BG_MUTED__; color: __TEXT_MAIN__; width: 15%; font-weight: 600; }
.pct-cell { font-weight: 700; font-variant-numeric: tabular-nums; width: 16%; text-align: right; color: __PCT_FG__; }
.odds-cell { background: __ODDS_BG__; color: __TEXT_MAIN__; font-variant-numeric: tabular-nums; width: 14.5%; text-align: right; }
</style>
"""


def apply_theme_css(dark: bool) -> None:
    palette = (
        {
            "__BG_APP__": "#090d16",
            "__BG_CARD__": "#111827",
            "__BG_MUTED__": "#182234",
            "__BORDER__": "#28344b",
            "__TEXT_MAIN__": "#f8fafc",
            "__TEXT_SUB__": "#94a3b8",
            "__H_BG__": "#172554",
            "__H_FG__": "#dbeafe",
            "__A_BG__": "#2e1065",
            "__A_FG__": "#ede9fe",
            "__MKT_BG__": "#141d2e",
            "__ODDS_BG__": "#0d1422",
            "__PCT_FG__": "#f8fafc",
            "__ACCENT__": "#38bdf8",
        }
        if dark
        else {
            "__BG_APP__": "#eef2f6",
            "__BG_CARD__": "#ffffff",
            "__BG_MUTED__": "#f8fafc",
            "__BORDER__": "#cbd5e1",
            "__TEXT_MAIN__": "#0f172a",
            "__TEXT_SUB__": "#475569",
            "__H_BG__": "#dbeafe",
            "__H_FG__": "#0f172a",
            "__A_BG__": "#ede9fe",
            "__A_FG__": "#0f172a",
            "__MKT_BG__": "#e2e8f0",
            "__ODDS_BG__": "#f8fafc",
            "__PCT_FG__": "#0f172a",
            "__ACCENT__": "#0369a1",
        }
    )
    css = CSS_TEMPLATE
    for token, value in palette.items():
        css = css.replace(token, value)
    st.markdown(css, unsafe_allow_html=True)


def render_market_rows(rows_spec: list[tuple[str, str, float, str, float]], dark: bool) -> str:
    out = [
        "<tr class='col-hdr'><th>Market</th><th>Side</th><th class='num'>Prob</th><th class='num'>Dec</th><th class='num'>US</th></tr>",
    ]
    for idx, (mkt, s1, p1, s2, p2) in enumerate(rows_spec):
        if idx > 0:
            out.append("<tr class='group-gap'><td colspan='5'></td></tr>")
        out.append(
            f"<tr><td class='mkt-cell' rowspan='2'>{mkt}</td>"
            f"<td class='side-cell'>{s1}</td>"
            f"<td class='pct-cell' style='background:{heat_bg(p1, dark)}'>{p1*100:.1f}%</td>"
            f"<td class='odds-cell'>{dec_odds(p1)}</td>"
            f"<td class='odds-cell'>{am_odds(p1)}</td></tr>"
            f"<tr><td class='side-cell'>{s2}</td>"
            f"<td class='pct-cell' style='background:{heat_bg(p2, dark)}'>{p2*100:.1f}%</td>"
            f"<td class='odds-cell'>{dec_odds(p2)}</td>"
            f"<td class='odds-cell'>{am_odds(p2)}</td></tr>"
        )
    return "".join(out)


if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = True

dark_mode = bool(st.session_state["dark_mode"])
apply_theme_css(dark_mode)

root_dir = str(Path(__file__).resolve().parent)

st.markdown("<div class='top-row'>", unsafe_allow_html=True)
top_l, top_r = st.columns([8, 1])
model_mode = top_l.selectbox("Model", ["Basketball", "Football"], key="model_mode")
top_r.button(
    "☀️" if dark_mode else "🌙",
    use_container_width=True,
    key="theme_toggle",
    help="Switch to Light mode" if dark_mode else "Switch to Dark mode",
    on_click=toggle_theme,
)
st.markdown("</div>", unsafe_allow_html=True)

if model_mode == "Basketball":
    b_leagues = load_basketball_leagues(root_dir)
    if not b_leagues:
        st.info("No basketball stats CSVs found under data/basketball/.")
    else:
        b_league = st.selectbox("League", list(b_leagues.keys()), key="b_league")
        lg = b_leagues[b_league]
        c1, c2 = st.columns(2)
        home = c1.selectbox("Home", lg["teams"], index=0, key="b_home")
        away = c2.selectbox("Away", lg["teams"], index=min(1, len(lg["teams"]) - 1), key="b_away")

        line_key = f"b_line_{b_league}"
        if line_key not in st.session_state:
            st.session_state[line_key] = float(lg["default_line"])

        st.markdown("<div class='stepper-row'>", unsafe_allow_html=True)
        lc1, lc2, lc3 = st.columns([1, 6, 1])
        lc1.button("-0.5", use_container_width=True, key="b_minus", on_click=step_line, args=(line_key, -0.5))
        line = lc2.number_input("Line", min_value=0.0, step=0.5, format="%.1f", key=line_key, label_visibility="collapsed")
        lc3.button("+0.5", use_container_width=True, key="b_plus", on_click=step_line, args=(line_key, 0.5))
        st.markdown("</div>", unsafe_allow_html=True)

        hr = lg["ratings"][home]
        ar = lg["ratings"][away]
        pace_factor = ((hr["pace"] + ar["pace"]) - lg["avg_pace"]) / 100.0
        h_pts = pace_factor * (hr["ortg"] + ar["drtg"] - lg["avg_ortg"]) + HOME_COURT_ADJ
        a_pts = pace_factor * (ar["ortg"] + hr["drtg"] - lg["avg_ortg"]) - HOME_COURT_ADJ

        tot = h_pts + a_pts
        sigma = lg["sigma_total"]
        p_over = 1.0 - norm_cdf((line - tot) / sigma)
        p_under = 1.0 - p_over

        st.markdown(
            f"<div class='kpi-strip'><span class='kpi-main'>Proj {tot:.1f} · Edge {(tot - line):+.1f}</span>"
            f"<span class='kpi-sub'>{lg['pace_label']} · SD {sigma:.0f}</span></div>",
            unsafe_allow_html=True,
        )

        html = (
            "<table class='sheet'>"
            f"<tr><td class='team-lbl'>{home}</td><td class='h-cell'>Home Pts</td><td class='h-val' colspan='3'>{h_pts:.1f}</td></tr>"
            f"<tr><td class='team-lbl'>{away}</td><td class='a-cell'>Away Pts</td><td class='a-val' colspan='3'>{a_pts:.1f}</td></tr>"
            "<tr class='group-gap'><td colspan='5'></td></tr>"
            + render_market_rows([(f"O/U {line:.1f}", "Over", p_over, "Under", p_under)], dark_mode)
            + "</table>"
        )
        st.markdown(html, unsafe_allow_html=True)

else:
    f_leagues = load_football_leagues(root_dir)
    if not f_leagues:
        st.info("No football CSVs found under data/football/.")
    else:
        f_league = st.selectbox("League", list(f_leagues.keys()), key="f_league")
        lg = f_leagues[f_league]
        c1, c2 = st.columns(2)
        home = c1.selectbox("Home", lg["teams"], index=0, key="f_home")
        away = c2.selectbox("Away", lg["teams"], index=min(1, len(lg["teams"]) - 1), key="f_away")

        rh = lg["ratings"][home]
        ra = lg["ratings"][away]
        lh = max(0.15, lg["avg_h"] * rh["h_att"] * ra["a_def"])
        la = max(0.15, lg["avg_a"] * ra["a_att"] * rh["h_def"])

        max_g = 9
        hp = [poisson_pmf(i, lh) for i in range(max_g + 1)]
        ap = [poisson_pmf(j, la) for j in range(max_g + 1)]
        tot_p = o25 = o35 = btts = 0.0
        for i in range(max_g + 1):
            for j in range(max_g + 1):
                v = hp[i] * ap[j] * dc_tau(i, j, lh, la)
                tot_p += v
                if i + j >= 3:
                    o25 += v
                if i + j >= 4:
                    o35 += v
                if i > 0 and j > 0:
                    btts += v
        if tot_p > 0:
            o25 /= tot_p
            o35 /= tot_p
            btts /= tot_p

        st.markdown(
            f"<div class='kpi-strip'><span class='kpi-main'>Total xG {lh + la:.2f}</span>"
            "<span class='kpi-sub'>Dixon–Coles</span></div>",
            unsafe_allow_html=True,
        )

        html = (
            "<table class='sheet'>"
            f"<tr><td class='team-lbl'>{home}</td><td class='h-cell'>Home xG</td><td class='h-val' colspan='3'>{lh:.2f}</td></tr>"
            f"<tr><td class='team-lbl'>{away}</td><td class='a-cell'>Away xG</td><td class='a-val' colspan='3'>{la:.2f}</td></tr>"
            "<tr class='group-gap'><td colspan='5'></td></tr>"
            + render_market_rows(
                [
                    ("O/U 2.5", "Over", o25, "Under", 1.0 - o25),
                    ("O/U 3.5", "Over", o35, "Under", 1.0 - o35),
                    ("BTTS", "Yes", btts, "No", 1.0 - btts),
                ],
                dark_mode,
            )
            + "</table>"
        )
        st.markdown(html, unsafe_allow_html=True)