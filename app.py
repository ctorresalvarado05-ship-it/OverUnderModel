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
            return "#166534"
        if p >= 0.55:
            return "#14532d"
        if p >= 0.45:
            return "#27272a"
        if p >= 0.30:
            return "#7c2d12"
        return "#7f1d1d"
    if p >= 0.70:
        return "#43a047"
    if p >= 0.55:
        return "#a5d6a7"
    if p >= 0.45:
        return "#f3f4f6"
    if p >= 0.30:
        return "#f4a28c"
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


def apply_theme_css(dark: bool) -> None:
    if dark:
        bg_app = "#0b0f17"
        bg_card = "#111827"
        bg_muted = "#1f2937"
        border = "#2d3748"
        text_main = "#f3f4f6"
        text_sub = "#9ca3af"
        h_bg = "#172554"
        h_fg = "#dbeafe"
        a_bg = "#2e1065"
        a_fg = "#ede9fe"
        mkt_bg = "#182030"
        odds_bg = "#111827"
        pct_fg = "#f9fafb"
        accent = "#38bdf8"
    else:
        bg_app = "#f5f7fa"
        bg_card = "#ffffff"
        bg_muted = "#f1f5f9"
        border = "#cbd5e1"
        text_main = "#0f172a"
        text_sub = "#475569"
        h_bg = "#dbeafe"
        h_fg = "#0f172a"
        a_bg = "#ede9fe"
        a_fg = "#0f172a"
        mkt_bg = "#e2e8f0"
        odds_bg = "#f8fafc"
        pct_fg = "#0f172a"
        accent = "#0284c7"

    st.markdown(
        f"""
        <style>
        html, body, [class*="stApp"], .stMarkdown, .stSelectbox, .stNumberInput, .stButton, button, input, select, label, p, span, div {{
            font-family: Arial, Helvetica, sans-serif !important;
        }}
        [data-testid="stAppViewContainer"] {{
            background: {bg_app} !important;
            color: {text_main} !important;
        }}
        [data-testid="stHeader"] {{
            background: transparent !important;
        }}
        .block-container {{
            max-width: 500px !important;
            padding: 0.7rem 0.65rem 2rem 0.65rem !important;
        }}
        .app-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: {bg_card};
            border: 1px solid {border};
            border-radius: 10px;
            padding: 8px 12px;
            margin-bottom: 8px;
        }}
        .app-title {{
            font-size: 15px;
            font-weight: 700;
            color: {text_main};
            letter-spacing: 0.2px;
        }}
        .app-badge {{
            font-size: 11px;
            font-weight: 700;
            color: {accent};
            border: 1px solid {border};
            border-radius: 999px;
            padding: 2px 8px;
            background: {bg_muted};
        }}
        div[data-testid="stVerticalBlock"] > div {{ gap: 0.32rem; }}
        div[data-testid="stHorizontalBlock"] {{
            gap: 0.35rem !important;
            flex-wrap: nowrap !important;
        }}
        div[data-testid="stSelectbox"] label, div[data-testid="stNumberInput"] label {{
            font-size: 0.75rem !important;
            color: {text_sub} !important;
            font-weight: 600 !important;
            margin-bottom: -0.25rem !important;
        }}
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {{
            background-color: {bg_card} !important;
            border-color: {border} !important;
            color: {text_main} !important;
            border-radius: 8px !important;
            min-height: 2.2rem !important;
            font-size: 0.9rem !important;
        }}
        .stButton > button {{
            background: {bg_card} !important;
            color: {text_main} !important;
            border: 1px solid {border} !important;
            border-radius: 8px !important;
            min-height: 2.2rem !important;
            padding: 0.2rem 0.35rem !important;
            font-weight: 700 !important;
            font-size: 0.88rem !important;
        }}
        .stButton > button:hover {{
            border-color: {accent} !important;
        }}
        table.sheet {{
            width: 100%;
            table-layout: fixed;
            border-collapse: collapse;
            font-size: 13.5px;
            line-height: 1.25;
            background: {bg_card};
            border: 1px solid {border};
            border-radius: 10px;
            overflow: hidden;
        }}
        table.sheet td {{
            border: 1px solid {border};
            padding: 7px 8px;
            overflow-wrap: anywhere;
            vertical-align: middle;
        }}
        .spacer td {{ border: none; height: 5px; padding: 0; background: {bg_app}; }}
        .team-lbl {{ background: {bg_muted}; color: {text_main}; font-weight: 700; width: 31%; }}
        .h-cell {{ background: {h_bg}; color: {h_fg}; font-weight: 700; width: 22%; }}
        .h-val {{ background: {h_bg}; color: {h_fg}; font-weight: 700; text-align: right; }}
        .a-cell {{ background: {a_bg}; color: {a_fg}; font-weight: 700; width: 22%; }}
        .a-val {{ background: {a_bg}; color: {a_fg}; font-weight: 700; text-align: right; }}
        .hdr-cell {{ background: {mkt_bg}; color: {text_main}; font-weight: 700; padding: 5px 8px !important; }}
        .mkt-cell {{ background: {mkt_bg}; color: {text_main}; width: 25%; font-weight: 700; }}
        .side-cell {{ background: {bg_muted}; color: {text_main}; width: 15%; font-weight: 600; }}
        .pct-cell {{ font-weight: 700; font-variant-numeric: tabular-nums; width: 16%; text-align: right; color: {pct_fg}; }}
        .odds-cell {{ background: {odds_bg}; color: {text_main}; font-variant-numeric: tabular-nums; width: 14.5%; text-align: right; }}
        .compact-meta {{ font-size: 12px; color: {text_sub}; margin-top: 5px; text-align: right; }}
        @media (max-width: 480px) {{
            table.sheet {{ font-size: 12.5px; }}
            table.sheet td {{ padding: 6px 5px; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_market_rows(rows_spec: list[tuple[str, str, float, str, float]], dark: bool) -> str:
    out = []
    for mkt, s1, p1, s2, p2 in rows_spec:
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
            f"<tr class='spacer'><td colspan='5'></td></tr>"
        )
    return "".join(out)


root_dir = str(Path(__file__).resolve().parent)

top_l, top_r = st.columns([2.2, 1.0])
model_mode = top_l.selectbox("Model", ["Basketball", "Football"], key="model_mode")
theme_mode = top_r.selectbox("Theme", ["Dark", "Light"], key="theme_mode")
dark_mode = theme_mode == "Dark"

apply_theme_css(dark_mode)
st.markdown(
    f"<div class='app-topbar'><span class='app-title'>{model_mode} Sheet</span><span class='app-badge'>{theme_mode}</span></div>",
    unsafe_allow_html=True,
)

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

        lc1, lc2, lc3 = st.columns([0.85, 2.3, 0.85])
        lc1.button("-0.5", width="stretch", key="b_minus", on_click=step_line, args=(line_key, -0.5))
        line = lc2.number_input("Line", min_value=0.0, step=0.5, format="%.1f", key=line_key, label_visibility="collapsed")
        lc3.button("+0.5", width="stretch", key="b_plus", on_click=step_line, args=(line_key, 0.5))

        hr = lg["ratings"][home]
        ar = lg["ratings"][away]
        pace_factor = ((hr["pace"] + ar["pace"]) - lg["avg_pace"]) / 100.0
        h_pts = pace_factor * (hr["ortg"] + ar["drtg"] - lg["avg_ortg"]) + HOME_COURT_ADJ
        a_pts = pace_factor * (ar["ortg"] + hr["drtg"] - lg["avg_ortg"]) - HOME_COURT_ADJ

        tot = h_pts + a_pts
        sigma = lg["sigma_total"]
        p_over = 1.0 - norm_cdf((line - tot) / sigma)
        p_under = 1.0 - p_over

        html = (
            "<table class='sheet'>"
            f"<tr><td class='team-lbl'>{home}</td><td class='h-cell'>Home Pts</td><td class='h-val' colspan='3'>{h_pts:.1f}</td></tr>"
            "<tr class='spacer'><td colspan='5'></td></tr>"
            f"<tr><td class='team-lbl'>{away}</td><td class='a-cell'>Away Pts</td><td class='a-val' colspan='3'>{a_pts:.1f}</td></tr>"
            "<tr class='spacer'><td colspan='5'></td></tr>"
            + render_market_rows([(f"O/U {line:.1f}", "Over", p_over, "Under", p_under)], dark_mode)
            + "</table>"
            f"<div class='compact-meta'>Total: {tot:.1f} · {lg['pace_label']} · SD: {sigma:.0f}</div>"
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

        html = (
            "<table class='sheet'>"
            f"<tr><td class='team-lbl'>{home}</td><td class='h-cell'>Home xG</td><td class='h-val' colspan='3'>{lh:.2f}</td></tr>"
            "<tr class='spacer'><td colspan='5'></td></tr>"
            f"<tr><td class='team-lbl'>{away}</td><td class='a-cell'>Away xG</td><td class='a-val' colspan='3'>{la:.2f}</td></tr>"
            "<tr class='spacer'><td colspan='5'></td></tr>"
            "<tr><td class='hdr-cell' colspan='5'>Odds</td></tr>"
            "<tr class='spacer'><td colspan='5'></td></tr>"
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