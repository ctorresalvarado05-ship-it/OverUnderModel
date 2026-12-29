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


def heat_bg(p: float) -> str:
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


def load_ratings_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    m = {str(c).lower().strip(): c for c in df.columns}
    c_club = m.get("club") or m.get("team") or m.get("team_name")
    c_gms = m.get("gms") or m.get("gp") or m.get("g") or m.get("games")
    c_pace = m.get("pace 48") or m.get("pace") or m.get("pace48")
    c_ortg = m.get("ortg") or m.get("ortg/100") or m.get("off_rtg") or m.get("o_rtg")
    c_drtg = m.get("drtg") or m.get("drtg/100") or m.get("def_rtg") or m.get("d_rtg")
    if not all([c_club, c_pace, c_ortg, c_drtg]):
        raise ValueError("Missing columns")
    return pd.DataFrame({
        "Club": df[c_club].astype(str).str.strip(),
        "GMS": pd.to_numeric(df[c_gms], errors="coerce").fillna(20.0) if c_gms else 20.0,
        "PACE 48": pd.to_numeric(df[c_pace], errors="coerce"),
        "ORTG": pd.to_numeric(df[c_ortg], errors="coerce"),
        "DRTG": pd.to_numeric(df[c_drtg], errors="coerce"),
    }).dropna(subset=["PACE 48", "ORTG", "DRTG"])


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
        try:
            rdf = load_ratings_csv(csvs[-1])
        except Exception:
            continue
        if rdf.empty:
            continue
        avg_p = float(rdf["PACE 48"].mean())
        avg_o = float(rdf["ORTG"].mean())
        avg_d = float(rdf["DRTG"].mean())
        ratings = {}
        for _, r in rdf.iterrows():
            gms = float(r["GMS"])
            ratings[r["Club"]] = {
                "pace": shrink_val(float(r["PACE 48"]), gms, avg_p, PSEUDO_PACE),
                "ortg": shrink_val(float(r["ORTG"]), gms, avg_o, PSEUDO_ORTG),
                "drtg": shrink_val(float(r["DRTG"]), gms, avg_d, PSEUDO_DRTG),
            }
        is_euro = "euro" in ld.name.lower()
        default_line = 164.0 if is_euro else 228.5
        sigma_total = SIGMA_EUROLEAGUE if is_euro else SIGMA_NBA
        leagues[ld.name] = {
            "avg_pace": avg_p,
            "avg_ortg": avg_o,
            "avg_drtg": avg_d,
            "default_line": default_line,
            "sigma_total": sigma_total,
            "teams": sorted(ratings.keys()),
            "ratings": ratings,
        }
    return leagues


def sheet_css():
    st.markdown(
        """
        <style>
        html, body, [class*="stApp"], .stMarkdown, .stSelectbox, .stNumberInput, .stButton, .stRadio, button, input, select, label, p, span, div {
            font-family: Arial, Helvetica, sans-serif !important;
        }
        .block-container {
            max-width: 520px !important;
            padding: 0.65rem 0.65rem 1.5rem 0.65rem !important;
        }
        div[data-testid="stVerticalBlock"] > div {
            gap: 0.35rem;
        }
        div[data-testid="stHorizontalBlock"] {
            gap: 0.35rem !important;
        }
        div[data-testid="stRadio"] > div {
            gap: 0.5rem;
            border-bottom: 1px solid #d1d5db;
            padding-bottom: 0.35rem;
        }
        div[data-testid="stRadio"] label {
            background: #f3f4f6;
            border: 1px solid #d1d5db;
            border-radius: 6px;
            padding: 0.3rem 0.85rem !important;
            color: #111827 !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            cursor: pointer;
        }
        div[data-testid="stRadio"] label:has(input:checked) {
            background: #111827 !important;
            color: #ffffff !important;
            border-color: #111827 !important;
        }
        div[data-testid="stRadio"] label > div:first-child {
            display: none !important;
        }
        div[data-testid="stSelectbox"] label, div[data-testid="stNumberInput"] label {
            font-size: 0.78rem !important;
            margin-bottom: -0.25rem !important;
        }
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
            min-height: 2.15rem !important;
            font-size: 0.92rem !important;
        }
        .stButton > button {
            min-height: 2.15rem !important;
            padding: 0.2rem 0.4rem !important;
            font-size: 0.9rem !important;
        }
        table.sheet {
            width: 100%;
            table-layout: fixed;
            border-collapse: collapse;
            font-size: 14px;
            line-height: 1.2;
            font-family: Arial, Helvetica, sans-serif;
        }
        table.sheet td {
            border: 1px solid #d1d5db;
            padding: 6px 7px;
            overflow-wrap: anywhere;
            vertical-align: middle;
        }
        .spacer td {
            border: none;
            height: 5px;
            padding: 0;
            background: transparent;
        }
        .team-lbl { background: #f3f4f6; font-weight: 600; width: 30%; }
        .h-cell { background: #dbeafe; font-weight: 700; width: 22%; }
        .h-val { background: #dbeafe; font-weight: 700; text-align: right; }
        .a-cell { background: #ede9fe; font-weight: 700; width: 22%; }
        .a-val { background: #ede9fe; font-weight: 700; text-align: right; }
        .hdr-cell { background: #e5e7eb; font-weight: 700; padding: 5px 7px !important; }
        .mkt-cell { background: #e5e7eb; width: 26%; font-weight: 600; }
        .side-cell { background: #e5e7eb; width: 16%; }
        .pct-cell { font-weight: 700; font-variant-numeric: tabular-nums; width: 18%; text-align: right; color: #111827; }
        .odds-cell { background: #e5e7eb; font-variant-numeric: tabular-nums; width: 20%; text-align: right; }
        .compact-meta
