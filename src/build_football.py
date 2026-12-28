from pathlib import Path
import json, math, re
import pandas as pd

DECAY_HALF_LIFE_DAYS, FORM_BLEND_WEIGHT, PSEUDO_GAMES, RHO = 45.0, 0.35, 4.0, -0.13
HOME_COLS = ["home_team_name", "home_team", "home", "team_a"]
AWAY_COLS = ["away_team_name", "away_team", "away", "team_b"]
HG_COLS = ["home_team_goal_count", "home_goal_count", "home_goals", "fthg", "hg", "goals_home"]
AG_COLS = ["away_team_goal_count", "away_goal_count", "away_goals", "ftag", "ag", "goals_away"]
DATE_COLS = ["timestamp", "date_unix", "date_gmt", "date", "match_date", "datetime"]
STATUS_COLS = ["status", "match_status", "state"]
COMPLETED = {"complete", "completed", "final", "ft", "finished", "aet", "pen"}

FOOTBALL_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Football Sheet</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#fff;color:#111827;font-family:Calibri,Inter,system-ui,-apple-system,sans-serif;padding:14px}
  .wrap{max-width:760px;margin:0 auto;display:grid;gap:12px}
  .top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px}
  .nav{display:flex;gap:6px;flex-wrap:wrap}
  .nav a{text-decoration:none;color:#111827;background:#f3f4f6;border:1px solid #d1d5db;padding:6px 12px;border-radius:6px;font-size:13px;font-weight:600}
  .controls{display:flex;flex-wrap:wrap;gap:10px;align-items:end;background:#f9fafb;border:1px solid #e5e7eb;padding:12px;border-radius:8px}
  label{display:grid;gap:4px;font-size:12px;font-weight:700;color:#374151}
  select,button{height:38px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#111827;font-size:14px;padding:0 10px}
  .copy{background:#111827;color:#fff;font-weight:700;cursor:pointer}
  .scroll{overflow-x:auto}
  .sheet{width:100%;min-width:540px;border-collapse:collapse;font-size:15px}
  .sheet td{border:1px solid #e5e7eb;padding:8px 12px;vertical-align:middle}
  .spacer td{border:none;height:10px;padding:0;background:#fff}
  .team-cell{background:#f3f4f6;width:26%}
  .team-cell select{width:100%;height:34px;font-weight:600}
  .metric-h{background:#dbeafe;width:22%}
  .val-h{background:#dbeafe;font-weight:700;font-variant-numeric:tabular-nums}
  .metric-a{background:#ede9fe}
  .val-a{background:#ede9fe;font-weight:700;font-variant-numeric:tabular-nums}
  .hdr-bar td{background:#e5e7eb;font-weight:600}
  .mkt-lbl{background:#e5e7eb;width:22%}
  .side-lbl{background:#e5e7eb;width:16%}
  .odds-cell{background:#e5e7eb;font-variant-numeric:tabular-nums;width:12%}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <h1 style="margin:0;font-size:20px">Football Model</h1>
    <div class="nav">
      <a href="../">Hub</a>
      <a href="../basketball/">Basketball</a>
      <a href="./">Football</a>
    </div>
  </div>
  <div class="controls">
    <label>League <select id="league"></select></label>
    <button id="copyBtn" class="copy" type="button">Copy for Sheets</button>
  </div>
  <div class="scroll">
    <table class="sheet" id="sheet"></table>
  </div>
</div>
<script>
const DATA = __DATA_JSON__;
const RHO = -0.13;

function pmf(k,l){let r=Math.exp(-l);for(let i=1;i<=k;i++)r*=l/i;return r;}
function tau(x,y,lh,la){
  if(x===0&&y===0)return Math.max(0,1-lh*la*RHO);
  if(x===0&&y===1)return Math.max(0,1+lh*RHO);
  if(x===1&&y===0)return Math.max(0,1+la*RHO);
  if(x===1&&y===1)return Math.max(0,1-RHO);
  return 1;
}
function decOdds(p){return p>0.001?(1/p).toFixed(2):"-";}
function amOdds(p){
  if(p<=0.001||p>=0.999)return "-";
  return p>=0.5?String(-Math.round(p/(1-p)*100)):"+"+String(Math.round((1-p)/p*100));
}
function heatBg(p){
  if(p>=0.70)return "#43a047";
  if(p>=0.55)return "#a5d6a7";
  if(p>=0.45)return "#f3f4f6";
  if(p>=0.30)return "#f4a28c";
  return "#e57373";
}
function calc(lg,h,a){
  const rh=lg.ratings[h]||{h_att:1,h_def:1,a_att:1,a_def:1};
  const ra=lg.ratings[a]||{h_att:1,h_def:1,a_att:1,a_def:1};
  const lh=Math.max(0.15,lg.avg_h*rh.h_att*ra.a_def);
  const la=Math.max(0.15,lg.avg_a*ra.a_att*rh.h_def);
  const maxG=9;
  const hp=Array.from({length:maxG+1},(_,i)=>pmf(i,lh));
  const ap=Array.from({length:maxG+1},(_,j)=>pmf(j,la));
  let tot=0,o25=0,o35=0,btts=0;
  for(let i=0;i<=maxG;i++)for(let j=0;j<=maxG;j++){
    const v=hp[i]*ap[j]*tau(i,j,lh,la);
    tot+=v;
    if(i+j>=3)o25+=v;
    if(i+j>=4)o35+=v;
    if(i>0&&j>0)btts+=v;
  }
  if(tot>0){o25/=tot;o35/=tot;btts/=tot;}
  return {lh,la,o25,u25:1-o25,o35,u35:1-o35,btts,bttsNo:1-btts};
}

const lSel=document.getElementById("league");
let curHome="", curAway="";

function opts(teams, selected){
  return teams.map((t,i)=>`<option value="${i}"${t===selected?" selected":""}>${t}</option>`).join("");
}
function mktBlock(title, s1, p1, s2, p2){
  return `
    <tr>
      <td class="mkt-lbl" rowspan="2">${title}</td>
      <td class="side-lbl">${s1}</td>
      <td style="background:${heatBg(p1)};font-weight:700;font-variant-numeric:tabular-nums">${(p1*100).toFixed(1)}%</td>
      <td class="odds-cell">${decOdds(p1)}</td>
      <td class="odds-cell">${amOdds(p1)}</td>
    </tr>
    <tr>
      <td class="side-lbl">${s2}</td>
      <td style="background:${heatBg(p2)};font-weight:700;font-variant-numeric:tabular-nums">${(p2*100).toFixed(1)}%</td>
      <td class="odds-cell">${decOdds(p2)}</td>
      <td class="odds-cell">${amOdds(p2)}</td>
    </tr>
    <tr class="spacer"><td colspan="5"></td></tr>
  `;
}

function renderSheet(){
  const lg=DATA.leagues[lSel.value];
  const m=calc(lg,curHome,curAway);
  document.getElementById("sheet").innerHTML=`
    <tr>
      <td class="team-cell"><select id="homeSel">${opts(lg.teams,curHome)}</select></td>
      <td class="metric-h">Home xG</td>
      <td class="val-h" colspan="3">${m.lh.toFixed(2)}</td>
    </tr>
    <tr class="spacer"><td colspan="5"></td></tr>
    <tr>
      <td class="team-cell"><select id="awaySel">${opts(lg.teams,curAway)}</select></td>
      <td class="metric-a">Away xG</td>
      <td class="val-a" colspan="3">${m.la.toFixed(2)}</td>
    </tr>
    <tr class="spacer"><td colspan="5"></td></tr>
    <tr class="hdr-bar"><td colspan="5">Odds</td></tr>
    <tr class="spacer"><td colspan="5"></td></tr>
    ${mktBlock("Total O/U 2.5","Over",m.o25,"Under",m.u25)}
    ${mktBlock("Total O/U 3.5","Over",m.o35,"Under",m.u35)}
    ${mktBlock("BTTS","Yes",m.btts,"No",m.bttsNo)}
  `;
  document.getElementById("homeSel").onchange=(e)=>{curHome=lg.teams[e.target.value];renderSheet();};
  document.getElementById("awaySel").onchange=(e)=>{curAway=lg.teams[e.target.value];renderSheet();};
}

function onLeagueChange(){
  const lg=DATA.leagues[lSel.value];
  curHome=lg.teams[0]||"";
  curAway=lg.teams[1]||lg.teams[0]||"";
  renderSheet();
}

lSel.innerHTML=DATA.leagues.map((l,i)=>`<option value="${i}">${l.title}</option>`).join("");
lSel.onchange=onLeagueChange;
document.getElementById("copyBtn").onclick=()=>{
  const lg=DATA.leagues[lSel.value];
  const m=calc(lg,curHome,curAway);
  const txt=[
    `${curHome}\tHome xG\t${m.lh.toFixed(2)}`,
    `${curAway}\tAway xG\t${m.la.toFixed(2)}`,
    `Total O/U 2.5\tOver\t${(m.o25*100).toFixed(1)}%\t${decOdds(m.o25)}\t${amOdds(m.o25)}`,
    `Total O/U 2.5\tUnder\t${(m.u25*100).toFixed(1)}%\t${decOdds(m.u25)}\t${amOdds(m.u25)}`,
    `Total O/U 3.5\tOver\t${(m.o35*100).toFixed(1)}%\t${decOdds(m.o35)}\t${amOdds(m.o35)}`,
    `Total O/U 3.5\tUnder\t${(m.u35*100).toFixed(1)}%\t${decOdds(m.u35)}\t${amOdds(m.u35)}`,
    `BTTS\tYes\t${(m.btts*100).toFixed(1)}%\t${decOdds(m.btts)}\t${amOdds(m.btts)}`,
    `BTTS\tNo\t${(m.bttsNo*100).toFixed(1)}%\t${decOdds(m.bttsNo)}\t${amOdds(m.bttsNo)}`
  ].join("\\n");
  navigator.clipboard?.writeText(txt);
};
onLeagueChange();
</script>
</body>
</html>"""


def pick_col(df, cands, req=True):
    low = {str(c).lower().strip(): c for c in df.columns}
    for c in cands:
        if c in low:
            return low[c]
    if req:
        raise ValueError(f"Missing column. Tried {cands}. Found: {list(df.columns)}")
    return None


def parse_dates(s):
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().sum() > 0 and (num.notna().sum() / max(int(s.notna().sum()), 1)) > 0.8:
        return pd.to_datetime(num, unit="ms" if float(num.max()) > 1e11 else "s", utc=True, errors="coerce")
    return pd.to_datetime(s, utc=True, errors="coerce")


def shrink_rate(ws, wsum, prior, pseudo):
    return prior if (wsum + pseudo) <= 0 else (ws + pseudo * prior) / (wsum + pseudo)


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "league"


def process_league(csv_path: Path, src_root: Path, ratings_root: Path):
    rel = csv_path.relative_to(src_root)
    slug = slugify(rel.parts[0] if len(rel.parts) >= 2 else csv_path.stem)
    df = pd.read_csv(csv_path)
    ch, ca = pick_col(df, HOME_COLS), pick_col(df, AWAY_COLS)
    chg, cag = pick_col(df, HG_COLS), pick_col(df, AG_COLS)
    cd, cs = pick_col(df, DATE_COLS), pick_col(df, STATUS_COLS, False)
    df["home_team"], df["away_team"] = df[ch].astype(str).str.strip(), df[ca].astype(str).str.strip()
    df["match_dt"] = parse_dates(df[cd])
    df["hg"], df["ag"] = pd.to_numeric(df[chg], errors="coerce"), pd.to_numeric(df[cag], errors="coerce")
    has_s = df["hg"].notna() & df["ag"].notna()
    played = df[df[cs].astype(str).str.lower().str.strip().isin(COMPLETED) & has_s].copy() if cs else df[has_s].copy()
    if played.empty:
        return None

    avg_h, avg_a = max(float(played["hg"].mean()), 0.2), max(float(played["ag"].mean()), 0.2)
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

    ratings, orows = {}, []
    for club in sorted(tm["club"].unique()):
        sub = tm[tm["club"] == club]
        sh, sa = sub[sub["venue"] == "H"], sub[sub["venue"] == "A"]
        ga_n, wa = int(len(sub)), float(sub["w"].sum())
        oa = shrink_rate(float(sub["gf"].sum()), float(ga_n), avg_all, PSEUDO_GAMES) / avg_all
        od = shrink_rate(float(sub["ga"].sum()), float(ga_n), avg_all, PSEUDO_GAMES) / avg_all
        fa = shrink_rate(float((sub["gf"] * sub["w"]).sum()), wa, avg_all, PSEUDO_GAMES) / avg_all
        fd = shrink_rate(float((sub["ga"] * sub["w"]).sum()), wa, avg_all, PSEUDO_GAMES) / avg_all
        ha = shrink_rate(float(sh["gf"].sum()), float(len(sh)), avg_h, PSEUDO_GAMES) / avg_h if len(sh) else oa
        hd = shrink_rate(float(sh["ga"].sum()), float(len(sh)), avg_a, PSEUDO_GAMES) / avg_a if len(sh) else od
        aa = shrink_rate(float(sa["gf"].sum()), float(len(sa)), avg_a, PSEUDO_GAMES) / avg_a if len(sa) else oa
        ad = shrink_rate(float(sa["ga"].sum()), float(len(sa)), avg_h, PSEUDO_GAMES) / avg_h if len(sa) else od
        ratings[club] = {
            "h_att": round((1 - FORM_BLEND_WEIGHT) * ha + FORM_BLEND_WEIGHT * fa, 4),
            "h_def": round((1 - FORM_BLEND_WEIGHT) * hd + FORM_BLEND_WEIGHT * fd, 4),
            "a_att": round((1 - FORM_BLEND_WEIGHT) * aa + FORM_BLEND_WEIGHT * fa, 4),
            "a_def": round((1 - FORM_BLEND_WEIGHT) * ad + FORM_BLEND_WEIGHT * fd, 4),
        }
        orows.append({"Club": club, "Games": ga_n, "Attack": round(oa, 2), "Defense": round(od, 2)})

    (ratings_root / slug).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(orows).sort_values("Club").to_csv(ratings_root / slug / "table_overall.csv", index=False)

    title = rel.parts[0] if len(rel.parts) >= 2 else csv_path.stem
    return {
        "slug": slug,
        "title": title,
        "avg_h": round(avg_h, 3),
        "avg_a": round(avg_a, 3),
        "teams": sorted(ratings.keys()),
        "ratings": ratings,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    src = root / "data" / "football"
    if not src.exists():
        src = root / "data" / "footystats"
    src.mkdir(parents=True, exist_ok=True)
    leagues = [
        info for p in sorted(src.rglob("*.csv"))
        if p.is_file() and (info := process_league(p, src, root / "data" / "ratings"))
    ]
    if not leagues:
        raise FileNotFoundError("No FootyStats CSVs under data/football/ or data/footystats/.")
    docs = root / "docs"
    fdocs = docs / "football"
    fdocs.mkdir(parents=True, exist_ok=True)
    payload = {"sport": "football", "title": "Football Sheet", "leagues": leagues}
    (fdocs / "data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    safe_json = json.dumps(payload).replace("</", "<\\/")
    (fdocs / "index.html").write_text(FOOTBALL_TEMPLATE.replace("__DATA_JSON__", safe_json), encoding="utf-8")
    (docs / ".nojekyll").write_text("", encoding="utf-8")


if __name__ == "__main__":
    main()
