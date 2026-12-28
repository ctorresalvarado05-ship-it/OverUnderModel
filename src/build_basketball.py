from pathlib import Path
import json, re
import pandas as pd

PSEUDO_PACE, PSEUDO_ORTG, PSEUDO_DRTG = 3.0, 5.0, 8.0
HOME_COURT_ADJ, SIGMA_TOTAL = 3.5, 17.5

HUB_HTML = """<!doctype html><html><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/><title>Models Hub</title><style>body{font-family:Inter,system-ui,sans-serif;background:#f4f6f9;color:#0f172a;margin:0;padding:24px}.wrap{max-width:520px;margin:0 auto;display:grid;gap:12px}a{display:block;text-decoration:none;color:inherit;background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:18px;font-weight:700}a span{display:block;font-size:13px;font-weight:500;color:#475569;margin-top:4px}</style></head><body><div class="wrap"><h1 style="margin:0;">Models Hub</h1><a href="./basketball/">Basketball Sheet<span>Home/Away Points, O/U %, Decimal &amp; American odds</span></a><a href="./football/">Football Sheet<span>Home/Away xG, O/U 2.5, O/U 3.5 &amp; BTTS odds</span></a></div></body></html>"""

BASKETBALL_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Basketball Sheet</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#fff;color:#111827;font-family:Calibri,Inter,system-ui,-apple-system,sans-serif;padding:14px}
  .wrap{max-width:760px;margin:0 auto;display:grid;gap:12px}
  .top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px}
  .nav{display:flex;gap:6px;flex-wrap:wrap}
  .nav a{text-decoration:none;color:#111827;background:#f3f4f6;border:1px solid #d1d5db;padding:6px 12px;border-radius:6px;font-size:13px;font-weight:600}
  .controls{display:flex;flex-wrap:wrap;gap:10px;align-items:end;background:#f9fafb;border:1px solid #e5e7eb;padding:12px;border-radius:8px}
  label{display:grid;gap:4px;font-size:12px;font-weight:700;color:#374151}
  select,input,button{height:38px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#111827;font-size:14px;padding:0 10px}
  .line-box{display:flex;gap:6px;align-items:center}
  .line-box input{width:92px;text-align:center;font-weight:700}
  .line-box button{width:48px;font-weight:700;cursor:pointer}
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
  .mkt-lbl{background:#e5e7eb;width:22%}
  .side-lbl{background:#e5e7eb;width:16%}
  .over-pct{background:#52b788;color:#111827;font-weight:700;font-variant-numeric:tabular-nums;width:15%}
  .under-pct{background:#e57373;color:#111827;font-weight:700;font-variant-numeric:tabular-nums;width:15%}
  .odds-cell{background:#e5e7eb;font-variant-numeric:tabular-nums;width:12%}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <h1 style="margin:0;font-size:20px">Basketball Model</h1>
    <div class="nav">
      <a href="../">Hub</a>
      <a href="./">Basketball</a>
      <a href="../football/">Football</a>
    </div>
  </div>
  <div class="controls">
    <label>League <select id="league"></select></label>
    <label>Point Line
      <span class="line-box">
        <button id="minus" type="button">-0.5</button>
        <input id="line" type="number" step="0.5" value="228.5"/>
        <button id="plus" type="button">+0.5</button>
      </span>
    </label>
    <button id="copyBtn" class="copy" type="button">Copy for Sheets</button>
  </div>
  <div class="scroll">
    <table class="sheet" id="sheet"></table>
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

const lSel=document.getElementById("league");
const lInp=document.getElementById("line");
let curHome="", curAway="";

function opts(teams, selected){
  return teams.map((t,i)=>`<option value="${i}"${t===selected?" selected":""}>${t}</option>`).join("");
}

function renderSheet(){
  const lg=DATA.leagues[lSel.value];
  const line=parseFloat(lInp.value);
  const effLine=Number.isFinite(line)?line:lg.default_line;
  const m=calc(lg,curHome,curAway,effLine);
  document.getElementById("sheet").innerHTML=`
    <tr>
      <td class="team-cell"><select id="homeSel">${opts(lg.teams,curHome)}</select></td>
      <td class="metric-h">Home Points</td>
      <td class="val-h" colspan="3">${m.hPts.toFixed(1)}</td>
    </tr>
    <tr class="spacer"><td colspan="5"></td></tr>
    <tr>
      <td class="team-cell"><select id="awaySel">${opts(lg.teams,curAway)}</select></td>
      <td class="metric-a">Away Points</td>
      <td class="val-a" colspan="3">${m.aPts.toFixed(1)}</td>
    </tr>
    <tr class="spacer"><td colspan="5"></td></tr>
    <tr>
      <td class="mkt-lbl">Total O/U</td>
      <td class="side-lbl">Over</td>
      <td class="over-pct">${(m.over*100).toFixed(1)}%</td>
      <td class="odds-cell">${decOdds(m.over)}</td>
      <td class="odds-cell">${amOdds(m.over)}</td>
    </tr>
    <tr>
      <td class="mkt-lbl">${effLine.toFixed(1)}</td>
      <td class="side-lbl">Under</td>
      <td class="under-pct">${(m.under*100).toFixed(1)}%</td>
      <td class="odds-cell">${decOdds(m.under)}</td>
      <td class="odds-cell">${amOdds(m.under)}</td>
    </tr>
  `;
  document.getElementById("homeSel").onchange=(e)=>{curHome=lg.teams[e.target.value];renderSheet();};
  document.getElementById("awaySel").onchange=(e)=>{curAway=lg.teams[e.target.value];renderSheet();};
}

function onLeagueChange(){
  const lg=DATA.leagues[lSel.value];
  curHome=lg.teams[0]||"";
  curAway=lg.teams[1]||lg.teams[0]||"";
  lInp.value=lg.default_line;
  renderSheet();
}

lSel.innerHTML=DATA.leagues.map((l,i)=>`<option value="${i}">${l.title}</option>`).join("");
lSel.onchange=onLeagueChange;
lInp.oninput=renderSheet;
document.getElementById("minus").onclick=()=>{lInp.value=((parseFloat(lInp.value)||0)-0.5).toFixed(1);renderSheet();};
document.getElementById("plus").onclick=()=>{lInp.value=((parseFloat(lInp.value)||0)+0.5).toFixed(1);renderSheet();};
document.getElementById("copyBtn").onclick=()=>{
  const lg=DATA.leagues[lSel.value];
  const line=parseFloat(lInp.value)||lg.default_line;
  const m=calc(lg,curHome,curAway,line);
  const txt=[
    `${curHome}\tHome Points\t${m.hPts.toFixed(1)}`,
    `${curAway}\tAway Points\t${m.aPts.toFixed(1)}`,
    `Total O/U\tOver\t${(m.over*100).toFixed(1)}%\t${decOdds(m.over)}\t${amOdds(m.over)}`,
    `${line.toFixed(1)}\tUnder\t${(m.under*100).toFixed(1)}%\t${decOdds(m.under)}\t${amOdds(m.under)}`
  ].join("\\n");
  navigator.clipboard?.writeText(txt);
};
onLeagueChange();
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
        "title": league_dir.name,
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
    payload = {"sport": "basketball", "title": "Basketball Sheet", "leagues": leagues}
    (bdocs / "data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    safe_json = json.dumps(payload).replace("</", "<\\/")
    (bdocs / "index.html").write_text(BASKETBALL_TEMPLATE.replace("__DATA_JSON__", safe_json), encoding="utf-8")
    (docs / ".nojekyll").write_text("", encoding="utf-8")
    if not (docs / "index.html").exists():
        (docs / "index.html").write_text(HUB_HTML, encoding="utf-8")


if __name__ == "__main__":
    main()
