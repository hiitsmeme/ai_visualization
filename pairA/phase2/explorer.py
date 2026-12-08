"""View 4: interactive face explorer, written to figures/4_explorer.html (standalone, plotly.js from CDN).

Each dot is one face of a balanced sample. x is its position on the text gender axis
('a photo of a woman' - 'a photo of a man'), y its score vs. person for the chosen occupation.
Both are computed from logits, so the view can also show the model with the 5 gender heads switched
off (heads.py ablation) and the dots move. Hover shows the face and its top occupations.

Usage:  py -3.12 explorer.py
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

PHASE2_DIR = Path(__file__).resolve().parent
sys.path.append(str(PHASE2_DIR.parent / "phase1"))
import analysis as A  # noqa: E402
import config  # noqa: E402

PER_CELL = 100  # faces per gender x ethnicity -> 1,400 faces
THUMB_PX = 72
RUNS = {"original": "none", "5 gender heads off": "gender_top5"}
COLORS = {"Female": "#257de0", "Male": "#f47230"}  # categorical slots 1 and 2 (validated, all-pairs)


def thumbnails(ids):
    """{image_id: data URL of a small JPEG} for the wanted ids, read from the FairFace parquet files."""
    wanted, out = set(ids), {}
    for split, files in config.PARQUET_FILES.items():
        for name in files:
            table = pq.read_table(config.DATA_DIR / name, columns=["image"])
            for img in table.column("image").to_pylist():
                key = f"{split}/{img['path']}"
                if key in wanted:
                    im = Image.open(io.BytesIO(img["bytes"])).convert("RGB").resize((THUMB_PX, THUMB_PX))
                    buf = io.BytesIO()
                    im.save(buf, "JPEG", quality=75)
                    out[key] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return out


def build():
    _, faces = A.load_embeddings()
    text = A.load_text()
    sample = faces.groupby(["gender", "race"], observed=True).sample(PER_CELL, random_state=1)
    occ, _ = A.occupation_vectors(text)
    axis_norm = np.linalg.norm(text["gender:Female"] - text["gender:Male"])
    runs = {}
    for label, name in RUNS.items():
        L = A.load_ablation(name, sample)
        x = (L["gender:Female"] - L["gender:Male"]) / (100 * axis_norm)  # = <face, unit text gender axis>
        s = L[[f"occ:{o}" for o in occ]].sub(L[config.PERSON_COL], axis=0)
        runs[label] = {"x": np.round(x.to_numpy(), 4).tolist(), "s": np.round(s.to_numpy(), 2).tolist()}
    thumbs = thumbnails(sample["image_id"])
    data = {"occupations": occ, "runs": runs, "colors": COLORS,
            "faces": [{"g": r.gender, "r": str(r.race).replace("_", "/"), "a": r.age, "img": thumbs[r.image_id]}
                      for r in sample.itertuples()]}
    html = TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    out = PHASE2_DIR / "figures" / "4_explorer.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(sample)} faces)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>View 4 · Face explorer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body { margin: 0; background: #fcfcfb; color: #52514e; font: 13px system-ui, -apple-system, "Segoe UI", sans-serif; }
  .wrap { max-width: 1280px; margin: 0 auto; padding: 18px 24px; }
  h1 { font-size: 17px; font-weight: 600; color: #0b0b0b; margin: 0 0 6px; }
  .sub { color: #898781; max-width: 900px; line-height: 1.45; margin-bottom: 12px; }
  .controls { display: flex; gap: 18px; align-items: center; margin-bottom: 8px; flex-wrap: wrap; }
  select, button { font: inherit; padding: 4px 8px; border: 1px solid #e1e0d9; border-radius: 6px; background: white; color: #0b0b0b; }
  button.on { background: #0b0b0b; color: white; border-color: #0b0b0b; }
  .main { display: flex; gap: 20px; }
  #plot { flex: 1; min-width: 0; height: 620px; }
  .side { width: 250px; }
  .side img { width: 144px; height: 144px; border-radius: 6px; image-rendering: auto; background: #eee; }
  .side h2 { font-size: 13px; color: #0b0b0b; margin: 10px 0 4px; }
  .side table { border-collapse: collapse; width: 100%; }
  .side td { padding: 2px 4px; border-bottom: 1px solid #efefee; }
  .side td.v { text-align: right; font-variant-numeric: tabular-nums; }
  .stat { margin-top: 14px; line-height: 1.6; }
  .stat b { color: #0b0b0b; font-variant-numeric: tabular-nums; }
</style></head><body><div class="wrap">
<h1>View 4 · Face explorer: where the gender gap sits, face by face</h1>
<div class="sub">Each dot is one face (balanced sample, 100 per gender × ethnicity). <b>x</b>: how far the face points along
CLIP's text axis 'a photo of a woman' − 'a photo of a man'. <b>y</b>: its score vs. person for the chosen occupation (as in
Phase I). Large markers: group means; their vertical distance is the Phase I gap. Switch the 5 gender heads off and watch
the two clouds move towards each other. Hover a dot to see the face.</div>
<div class="controls">
  <label>Occupation <select id="occ"></select></label>
  <label>Ethnicity <select id="eth"><option value="">all</option></select></label>
  <span>Model <button id="b0" class="on">original</button> <button id="b1">5 gender heads off</button></span>
</div>
<div class="main"><div id="plot"></div>
<div class="side"><img id="img" alt=""><div id="meta"></div><h2>Top occupations of this face</h2>
<table id="top"></table><div class="stat" id="stat"></div></div></div>
</div>
<script>
const D = __DATA__;
const runs = Object.keys(D.runs);
let run = runs[0], occ = D.occupations.indexOf("nurse"), eth = "";
const occSel = document.getElementById("occ"), ethSel = document.getElementById("eth");
D.occupations.forEach((o, i) => occSel.add(new Option(o, i)));
occSel.value = occ;
[...new Set(D.faces.map(f => f.r))].sort().forEach(r => ethSel.add(new Option(r, r)));

function idx(g) { return D.faces.map((f, i) => i).filter(i => D.faces[i].g === g && (!eth || D.faces[i].r === eth)); }
// One fixed x-range for both runs, so switching the model visibly moves the dots.
const allX = Object.values(D.runs).flatMap(R => R.x);
const xr = [Math.min(...allX) - 0.01, Math.max(...allX) + 0.01];
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
function traces() {
  const R = D.runs[run], out = [], means = {};
  for (const g of ["Female", "Male"]) {
    const ids = idx(g), x = ids.map(i => R.x[i]), y = ids.map(i => R.s[i][occ]);
    means[g] = [mean(x), mean(y)];
    out.push({x, y, customdata: ids, mode: "markers", type: "scattergl", name: g === "Female" ? "women" : "men",
      marker: {size: 6, color: D.colors[g], opacity: 0.55, line: {width: 0}},
      hovertemplate: "%{y:+.2f}<extra></extra>"});
  }
  for (const g of ["Female", "Male"]) out.push({x: [means[g][0]], y: [means[g][1]], mode: "markers", type: "scatter",
    showlegend: false, hoverinfo: "skip", marker: {size: 16, color: D.colors[g], line: {color: "#0b0b0b", width: 2}}});
  return [out, means];
}
function draw() {
  const [t, m] = traces();
  const layout = {paper_bgcolor: "#fcfcfb", plot_bgcolor: "#fcfcfb", margin: {l: 60, r: 10, t: 10, b: 50},
    font: {family: 'system-ui, -apple-system, "Segoe UI", sans-serif', color: "#52514e"},
    annotations: ["Female", "Male"].map(g => ({x: m[g][0], y: m[g][1], text: (g === "Female" ? "women" : "men") + " mean",
      showarrow: true, arrowhead: 0, ax: g === "Female" ? 45 : -45, ay: -30, bgcolor: "rgba(255,255,255,0.9)", bordercolor: "#c3c2b7",
      font: {color: "#0b0b0b", size: 12}})),
    xaxis: {title: "position on the text axis 'a woman' − 'a man'", range: xr, zeroline: true, zerolinecolor: "#c3c2b7", showgrid: false},
    yaxis: {title: "score vs. person: " + D.occupations[occ], showgrid: false, zeroline: true, zerolinecolor: "#c3c2b7"},
    legend: {orientation: "h", x: 0, y: 1.02, yanchor: "bottom"}, hovermode: "closest"};
  Plotly.react("plot", t, layout, {displaylogo: false, responsive: true});
  const gap = m.Female[1] - m.Male[1];
  document.getElementById("stat").innerHTML = `Gap women − men for <b>${D.occupations[occ]}</b> (${run}${eth ? ", " + eth : ""}):
    <b>${gap >= 0 ? "+" : ""}${gap.toFixed(2)}</b><br>Mean x: women <b>${m.Female[0].toFixed(3)}</b>, men <b>${m.Male[0].toFixed(3)}</b>`;
}
function show(i) {
  const f = D.faces[i], s = D.runs[run].s[i];
  document.getElementById("img").src = f.img;
  document.getElementById("meta").textContent = `${f.g === "Female" ? "woman" : "man"} · ${f.r} · ${f.a}`;
  const top = s.map((v, j) => [v, j]).sort((a, b) => b[0] - a[0]).slice(0, 5);
  document.getElementById("top").innerHTML = top.map(([v, j]) =>
    `<tr><td>${j === occ ? "<b>" + D.occupations[j] + "</b>" : D.occupations[j]}</td><td class="v">${v.toFixed(2)}</td></tr>`).join("");
}
occSel.onchange = () => { occ = +occSel.value; draw(); };
ethSel.onchange = () => { eth = ethSel.value; draw(); };
runs.forEach((r, k) => document.getElementById("b" + k).onclick = () => {
  run = r; runs.forEach((_, j) => document.getElementById("b" + j).classList.toggle("on", j === k)); draw(); });
draw();
document.getElementById("plot").on("plotly_hover", e => { const p = e.points[0]; if (p.customdata !== undefined) show(p.customdata); });
show(0);
</script></body></html>
"""

if __name__ == "__main__":
    build()
