from pathlib import Path
import json, re
import pandas as pd

PSEUDO_PACE, PSEUDO_ORTG, PSEUDO_DRTG = 3.0, 5.0, 8.0
HOME_COURT_ADJ, SIGMA_TOTAL = 3.5, 17.5

HUB_HTML = """<!doctype html><html><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/><title>Models Hub</title><style>body{font-family:Inter,system-ui,sans-serif;background:#f4f6f9;color:#0f172a;margin:0;padding:24px}.wrap{max-width:520px;margin:0 auto;display:grid;gap:12px}a{display:block;text-decoration:none;color:inherit;background:#fff;border:1px solid #cbd5e1;border-radius:12px;padding:18px;font-weight:700}a span{display:block;font-size:13px;font-weight:500;color:#475569;margin-top:4px}</style></head><body><div class="wrap"><h1 style="margin:0;">Models Hub</h1><a href="./basketball/">Basketball Model Sheet<span>Pick Home/Away, set any point line, Over/Under % &amp; odds</span></a><a href="./football/">Football Model Sheet<span>Pick Home/Away, O/U 2.5, O/U 3.5 &amp; BTTS odds</span></a></div></body></html>"""

BASKETBALL_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Basketball Model Sheet</title>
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
  select,input,button{height:44px;border-radius:8px;border:1px solid var(--line);font-size:15px;padding:0 10px;background:#fff;color:var(--ink)}
  .line-row{display:flex;gap:8px;align-items:center}
  .line-row input{width:110px;text-align:center;font-weight:700}
  .line-row button{width:58px;font-weight:800;cursor:pointer}
  .copy{background:#0f172a;color:#fff;font-weight:700;cursor:pointer}
  .sheet{width:100%;border-collapse:collapse;font-size:14px}
  .sheet td,.sheet th{border:1px solid var(--line);padding:9px 10px}
  .sheet th{background:#cbd5e1;text-align:left;font-size:13px}
  .lbl{background:#e2e8f0;font-weight:700;width:30%}
  .sub{background:#f1f5f9;color:var(--muted);font-weight:600;width:18%}
  .pts-h{background:var(--blue);font-weight:800}
  .pts-a{background:var(--purp);font-weight:800}
  .num{font-variant-numeric:tabular-nums;font-weight:700;text-align:right}
  .status{font-size:12px;color:var(--muted);font-weight:600}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <h1 style="margin:0;font-size:20px">Basketball Model Sheet</h1>
      <div class="status" id="meta"></div>
    </div>
    <div class="nav">
      <a href="../">Hub</a>
      <a href="./">Basketball</a>
      <a href="../football/">Football</a>
    </div>
  </div>
  <div class="card">
    <div class="grid2">
      <label>League <select id="league"></select></label>
      <label>Point Line
        <div class="line-row">
          <button id="minus" type="button">-0.5</button>
          <input id="line" type="number" step="0.5" value="228.5"/>
          <button id="plus" type="button">+0.5</button>
        </div>
      </label>
    </div>
    <div class="grid2">
      <label>Home Team <select id="home"></select></label>
      <label>Away Team <select id="away"></select></label>
    </div>
    <button id="copyBtn" class="copy" type="button">Copy for Sheets</button>
  </div>
  <div class="card" style="padding:0;overflow-x:auto">
    <table class="sheet" id="tbl"></table>
  </div>
</div>
<script>
const DATA = __DATA_JSON__;

function normCdf(z){
  const t=1/(1+0.2316419*Math.abs(z));
  const d=0.3989423*Math.exp(-z*z/2);
  let p=d*t*(0.3193815+t*(-0.3565638+t*(1.781478+t*(-1.821256+t*1.330274))));
  return z>0?1-p:p;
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
function calc(lg,h,a,line){
  const hr=lg.ratings[h]||{pace:lg.avg_pace,ortg:lg.avg_ortg,drtg:lg.avg_drtg};
  const ar=lg.ratings[a]||{pace:lg.avg_pace,ortg:lg.avg_ortg,drtg:lg.avg_drtg};
  const pace=(hr.pace+ar.pace)-lg.avg_pace;
  const hPts=(pace/100)*((hr.ortg+ar.drtg)-lg.avg_ortg)+lg.home_court_adj;
  const aPts=(pace/100)*((ar.ortg+hr.drtg)-lg.avg_drtg)-lg.home_court_adj;
  const tot=hPts+aPts;
  const over=1-normCdf((line-tot)/lg.sigma_total);
  return {hPts,aPts,tot,over,under:1-over};
}
const lSel=document.getElementById("league"),hSel=document.getElementById("home"),aSel=document.getElementById("away"),lInp=document.getElementById("line");
function render(){
  const lg=DATA.leagues[lSel.value],h=hSel.value,a=aSel.value,line=parseFloat(lInp.value)||lg.default_line,m=calc(lg,h,a,line);
  document.getElementById("meta").textContent=`Pseudo 3/5/8 · HCA ${lg.home_court_adj} · Sigma ${lg.sigma_total} · Proj Total ${m.tot.toFixed(1)}`;
  document.getElementById("tbl").innerHTML=`
    <tr><th colspan="2">Team</th><th>Metric</th><th colspan="2" style="text-align:right">Points</th></tr>
    <tr><td class="pts-h" colspan="2">${h}</td><td class="sub">Home Pts</td><td class="num pts-h" colspan="2">${m.hPts.toFixed(1)}</td></tr>
    <tr><td class="pts-a" colspan="2">${a}</td><td class="sub">Away Pts</td><td class="num pts-a" colspan="2">${m.aPts.toFixed(1)}</td></tr>
    <tr><th colspan="2">Total O/U ${line.toFixed(1)}</th><th>Side</th><th style="text-align:right">Prob</th><th style="text-align:right">Odds</th></tr>
    <tr><td class="lbl">Total O/U</td><td class="sub">Over</td><td class="num" style="background:${heat(m.over)}">${(m.over*100).toFixed(1)}%</td><td class="num">${decOdds(m.over)}</td><td class="num">${amOdds(m.over)}</td></tr>
    <tr><td class="lbl">${line.toFixed(1)}</td><td class="sub">Under</td><td class="num" style="background:${heat(m.under)}">${(m.under*100).toFixed(1)}%</td><td class="num">${decOdds(m.under)}</td><td class="num">${amOdds(m.under)}</td></tr>
  `;
}
function fillTeams(){
  const lg=DATA.leagues[lSel.value];
  hSel.innerHTML=lg.teams.map(t=>`<option>${t}</option>`).join("");
  aSel.innerHTML=lg.teams.map(t=>`<option>${t}</option>`).join("");
  if(lg.teams.length>1)aSel.selectedIndex=1;
  lInp.value=lg.default_line;
  render();
}
lSel.innerHTML=DATA.leagues.map((l,i)=>`<option value="${i}">${l.title}</option>`).join("");
lSel.onchange=fillTeams;hSel.onchange=render;aSel.onchange=render;lInp.oninput=render;
document.getElementById("minus").onclick=()=>{lInp.value=(parseFloat(lInp.value||0)-0.5).toFixed(1);render();};
document.getElementById("plus").onclick=()=>{lInp.value=(parseFloat(lInp.value||0)+0.5).toFixed(1);render();};
document.getElementById("copyBtn").onclick=()=>{
  const lg=DATA.leagues[lSel.value],h=hSel.value,a=aSel.value,line=parseFloat(lInp.value)||lg.default_line,m=calc(lg,h,a,line);
  const txt=[`${h} vs ${a}\tHome Pts\t${m.hPts.toFixed(1)}\tAway Pts\t${m.aPts.toFixed(1)}`,`Total O/U ${line.toFixed(1)} Over\t${(m.over*100).toFixed(1)}%\t${decOdds(m.over)}\t${amOdds(m.over)}`,`Under\t${(m.under*100).toFixed(1)}%\t${decOdds(m.under)}\t${amOdds(m.under)}`].join("\\n");
  navigator.clipboard?.writeText(txt);
};
fillTeams();
</script>
</body>
</html>"""


def shrink_val(v, gms, prior, pseudo):
    return prior if (gms + pseudo) <= 0 else (gms * v + pseudo * prior) / (gms + pseudo)


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "league"


def load_ratings_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    m = {str(c).lower().strip(): c for c in df.columns}
    c_club = m.get("club") or m.get("team") or m.get("team_name")
    c_gms = m.get("gms") or m.get("gp") or m.get("g") or m.get("games")
    c_pace = m.get("pace 48") or m.get("pace") or m.get("pace48")
    c_ortg = m.get("ortg") or m.get("ortg/100") or m.get("off_rtg") or m.get("o_rtg")
    c_drtg = m.get("drtg") or m.get("drtg/100") or m.get("def_rtg") or m.get("d_rtg")
    if not all([c_club, c_pace, c_ortg, c_drtg]):
        raise ValueError(f"Ratings CSV {path} missing columns. Found: {list(df.columns)}")
    return pd.DataFrame({
        "Club": df[c_club].astype(str).str.strip(),
        "GMS": pd.to_numeric(df[c_gms], errors="coerce").fillna(20.0) if c_gms else 20.0,
        "PACE 48": pd.to_numeric(df[c_pace], errors="coerce"),
        "ORTG": pd.to_numeric(df[c_ortg], errors="coerce"),
        "DRTG": pd.to_numeric(df[c_drtg], errors="coerce"),
    }).dropna(subset=["PACE 48", "ORTG", "DRTG"])


def process_league_dir(league_dir: Path, ratings_root: Path):
    slug = slugify(league_dir.name)
    csvs = sorted(league_dir.glob("*.csv"))
    ratings = [p for p in csvs if "slate" not in p.stem.lower() and "schedule" not in p.stem.lower()]
    if not ratings:
        return None
    rdf = load_ratings_csv(ratings[-1])
    if rdf.empty:
        return None

    avg_p, avg_o, avg_d = float(rdf["PACE 48"].mean()), float(rdf["ORTG"].mean()), float(rdf["DRTG"].mean())
    lookup, srows = {}, []
    for _, r in rdf.iterrows():
        club = r["Club"]
        gms = float(r["GMS"])
        sp = shrink_val(float(r["PACE 48"]), gms, avg_p, PSEUDO_PACE)
        so = shrink_val(float(r["ORTG"]), gms, avg_o, PSEUDO_ORTG)
        sd = shrink_val(float(r["DRTG"]), gms, avg_d, PSEUDO_DRTG)
        lookup[club] = {"pace": round(sp, 2), "ortg": round(so, 2), "drtg": round(sd, 2)}
        srows.append({"Club": club, "GMS": int(gms), "Shrunk Pace": round(sp, 1), "Shrunk Ortg": round(so, 1), "Shrunk Drtg": round(sd, 1)})

    (ratings_root / slug).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(srows).sort_values("Club").to_csv(ratings_root / slug / "table_overall.csv", index=False)

    default_line = 164.0 if "euro" in slug else 228.5
    return {
        "slug": slug,
        "title": slug.replace("-", " ").title(),
        "avg_pace": round(avg_p, 2),
        "avg_ortg": round(avg_o, 2),
        "avg_drtg": round(avg_d, 2),
        "home_court_adj": HOME_COURT_ADJ,
        "sigma_total": SIGMA_TOTAL,
        "default_line": default_line,
        "teams": sorted(lookup.keys()),
        "ratings": lookup,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    src = root / "data" / "basketball"
    src.mkdir(parents=True, exist_ok=True)
    leagues = [info for ld in sorted(src.iterdir()) if ld.is_dir() and (info := process_league_dir(ld, root / "data" / "ratings_bball"))]
    if not leagues:
        raise FileNotFoundError("No league folders with ratings CSVs under data/basketball/.")
    docs = root / "docs"
    bdocs = docs / "basketball"
    bdocs.mkdir(parents=True, exist_ok=True)
    payload = {"sport": "basketball", "title": "Basketball Model Sheet", "leagues": leagues}
    payload_str = json.dumps(payload, indent=2)
    (bdocs / "data.json").write_text(payload_str, encoding="utf-8")
    safe_json = json.dumps(payload).replace("</", "<\\/")
    (bdocs / "index.html").write_text(BASKETBALL_TEMPLATE.replace("__DATA_JSON__", safe_json), encoding="utf-8")
    (docs / ".nojekyll").write_text("", encoding="utf-8")
    if not (docs / "index.html").exists():
        (docs / "index.html").write_text(HUB_HTML, encoding="utf-8")


if __name__ == "__main__":
    main()
