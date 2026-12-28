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
<title>Football Model Sheet</title>
<style>
  :root{--bg:#f4f6f9;--card:#fff;--line:#cbd5e1;--ink:#0f172a;--muted:#475569;--blue:#dbeafe;--purp:#ede9fe}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font-family:Inter,system-ui,-apple-system,sans-serif;padding:12px}
  .wrap{max-width:720px;margin:0 auto;display:grid;gap:12px}
  .top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px}
  .nav{display:flex;gap:6px;flex-wrap:wrap}
  .nav a{text-decoration:none;color:var(--ink);background:var(--card);border:1px solid var(--line);padding:8px 12px;border-radius:8px;font-size:13px;font-weight:700}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;display:grid;gap:12px}
  .grid2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
  @media(max-width:600px){.grid2{grid-template-columns:1fr}}
  label{display:grid;gap:5px;font-size:12px;font-weight:700;color:var(--muted)}
  select,button{height:44px;border-radius:8px;border:1px solid var(--line);font-size:15px;padding:0 10px;background:#fff;color:var(--ink)}
  button{background:#0f172a;color:#fff;font-weight:700;cursor:pointer}
  .sheet{width:100%;border-collapse:collapse;font-size:14px}
  .sheet td,.sheet th{border:1px solid var(--line);padding:9px 10px}
  .sheet th{background:#cbd5e1;text-align:left;font-size:13px}
  .lbl{background:#e2e8f0;font-weight:700;width:32%}
  .sub{background:#f1f5f9;color:var(--muted);font-weight:600;width:18%}
  .xg-h{background:var(--blue);font-weight:800}
  .xg-a{background:var(--purp);font-weight:800}
  .num{font-variant-numeric:tabular-nums;font-weight:700;text-align:right}
  .status{font-size:12px;color:var(--muted);font-weight:600}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <h1 style="margin:0;font-size:20px">Football Model Sheet</h1>
      <div class="status" id="meta"></div>
    </div>
    <div class="nav">
      <a href="../">Hub</a>
      <a href="./">Football</a>
      <a href="../basketball/">Basketball</a>
    </div>
  </div>
  <div class="card">
    <div class="grid2">
      <label>League <select id="league"></select></label>
      <label>Export <button id="copyBtn" type="button">Copy for Sheets</button></label>
    </div>
    <div class="grid2">
      <label>Home Team <select id="home"></select></label>
      <label>Away Team <select id="away"></select></label>
    </div>
  </div>
  <div class="card" style="padding:0;overflow-x:auto">
    <table class="sheet" id="tbl"></table>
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
function heat(p){
  const alpha=Math.min(0.62,Math.max(0.14,Math.abs(p-0.5)*1.25));
  return p>=0.5?`rgba(34,197,94,${alpha.toFixed(2)})`:`rgba(239,68,68,${alpha.toFixed(2)})`;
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
function marketRows(label,pA,pB,nameA,nameB){
  return `
    <tr><td class="lbl" rowspan="2">${label}</td><td class="sub">${nameA}</td><td class="num" style="background:${heat(pA)}">${(pA*100).toFixed(1)}%</td><td class="num">${decOdds(pA)}</td><td class="num">${amOdds(pA)}</td></tr>
    <tr><td class="sub">${nameB}</td><td class="num" style="background:${heat(pB)}">${(pB*100).toFixed(1)}%</td><td class="num">${decOdds(pB)}</td><td class="num">${amOdds(pB)}</td></tr>
  `;
}
const lSel=document.getElementById("league"),hSel=document.getElementById("home"),aSel=document.getElementById("away");
function render(){
  const lg=DATA.leagues[lSel.value],h=hSel.value,a=aSel.value,m=calc(lg,h,a);
  document.getElementById("meta").textContent=`Decay 45d · Form 35% · Pseudo 4 · Avg xG ${lg.avg_h.toFixed(2)} / ${lg.avg_a.toFixed(2)}`;
  document.getElementById("tbl").innerHTML=`
    <tr><th colspan="2">Team</th><th>Metric</th><th colspan="2" style="text-align:right">Projection</th></tr>
    <tr><td class="xg-h" colspan="2">${h}</td><td class="sub">Home xG</td><td class="num xg-h" colspan="2">${m.lh.toFixed(2)}</td></tr>
    <tr><td class="xg-a" colspan="2">${a}</td><td class="sub">Away xG</td><td class="num xg-a" colspan="2">${m.la.toFixed(2)}</td></tr>
    <tr><th colspan="2">Market</th><th>Side</th><th style="text-align:right">Prob</th><th style="text-align:right">Odds</th></tr>
    ${marketRows("Total O/U 2.5",m.o25,m.u25,"Over","Under")}
    ${marketRows("Total O/U 3.5",m.o35,m.u35,"Over","Under")}
    ${marketRows("BTTS",m.btts,m.bttsNo,"Yes","No")}
  `;
}
function fillTeams(){
  const lg=DATA.leagues[lSel.value];
  hSel.innerHTML=lg.teams.map(t=>`<option>${t}</option>`).join("");
  aSel.innerHTML=lg.teams.map(t=>`<option>${t}</option>`).join("");
  if(lg.teams.length>1)aSel.selectedIndex=1;
  render();
}
lSel.innerHTML=DATA.leagues.map((l,i)=>`<option value="${i}">${l.title}</option>`).join("");
lSel.onchange=fillTeams;hSel.onchange=render;aSel.onchange=render;
document.getElementById("copyBtn").onclick=()=>{
  const lg=DATA.leagues[lSel.value],h=hSel.value,a=aSel.value,m=calc(lg,h,a);
  const txt=[`${h} vs ${a}\tHome xG\t${m.lh.toFixed(2)}\tAway xG\t${m.la.toFixed(2)}`,`O/U 2.5 Over\t${(m.o25*100).toFixed(1)}%\t${decOdds(m.o25)}\t${amOdds(m.o25)}`,`O/U 3.5 Over\t${(m.o35*100).toFixed(1)}%\t${decOdds(m.o35)}\t${amOdds(m.o35)}`,`BTTS Yes\t${(m.btts*100).toFixed(1)}%\t${decOdds(m.btts)}\t${amOdds(m.btts)}`].join("\\n");
  navigator.clipboard?.writeText(txt);
};
fillTeams();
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

    return {
        "slug": slug,
        "title": slug.replace("-", " ").title(),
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
    payload = {"sport": "football", "title": "Football Model Sheet", "leagues": leagues}
    payload_str = json.dumps(payload, indent=2)
    (fdocs / "data.json").write_text(payload_str, encoding="utf-8")
    safe_json = json.dumps(payload).replace("</", "<\\/")
    (fdocs / "index.html").write_text(FOOTBALL_TEMPLATE.replace("__DATA_JSON__", safe_json), encoding="utf-8")
    (docs / ".nojekyll").write_text("", encoding="utf-8")


if __name__ == "__main__":
    main()
