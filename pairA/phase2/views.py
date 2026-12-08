"""Plotly figures for the Phase II views. Same look as Phase I (colors, fonts, title + subtitle).

Sign convention as in Phase I: a positive gap (red) means CLIP leans to the occupation more for
the first group (women, or the named ethnicity), negative (blue) for the other.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

PHASE2_DIR = Path(__file__).resolve().parent
sys.path.append(str(PHASE2_DIR.parent / "phase1"))  # after phase2, so phase2 modules win on name clashes
import config  # noqa: E402
import importlib.util  # noqa: E402

# phase1/views.py has the same module name as this file, so it is loaded from its path.
_spec = importlib.util.spec_from_file_location("phase1_views", PHASE2_DIR.parent / "phase1" / "views.py")
_p1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p1)
AXIS, DIVERGING_MARKS, INK, INK2, SURFACE = _p1.AXIS, _p1.DIVERGING_MARKS, _p1.INK, _p1.INK2, _p1.SURFACE
_apply_style = _p1._apply_style

FIGURES_DIR = PHASE2_DIR / "figures"
# Diverging scale for heatmap cells: the midpoint is a near-surface gray, so "no effect" recedes.
DIVERGING_CELLS = [[0.0, "#184f95"], [0.25, "#3987e5"], [0.5, "#efefee"], [0.75, "#e14c4a"], [1.0, "#902123"]]

SERIES_2 = "#f47230"  # categorical slot 2 of the reference palette
NEUTRAL_LIGHT = "#c3c2b7"
ROW_PX = 16


def save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(FIGURES_DIR / f"{name}.html", include_plotlyjs="cdn")


def _lim(values):
    return 1.1 * max(float(np.nanmax(np.abs(values))), 0.1)


# ---------------------------------------------------------------- view 1: text predicts the gap
def fig_text_predicts(table):
    """table: analysis.text_axis_table. One dot per occupation."""
    r = np.corrcoef(table["text_position"], table["gap"])[0, 1]
    lim = _lim(table["gap"])
    # Selective labels: the two ends and the two occupations furthest off the line (largest 'rest').
    show = pd.concat([table.nlargest(1, "gap"), table.nsmallest(1, "gap"),
                      table.loc[table["rest"].abs().nlargest(2).index]]).drop_duplicates("occupation")
    fig = go.Figure(go.Scatter(
        x=table["text_position"], y=table["gap"], mode="markers",
        marker=dict(size=9, color=table["gap"], colorscale=DIVERGING_MARKS, cmin=-lim, cmax=lim,
                    line=dict(color=SURFACE, width=2)),
        customdata=table[["occupation", "along_axis", "rest"]].to_numpy(),
        hovertemplate=("<b>%{customdata[0]}</b><br>position on text axis %{x:.3f}<br>Phase I gap %{y:+.2f}"
                       "<br>= %{customdata[1]:+.2f} along the axis %{customdata[2]:+.2f} rest<extra></extra>"),
    ))
    for _, row in show.iterrows():
        fig.add_annotation(x=row["text_position"], y=row["gap"], text=row["occupation"], showarrow=False,
                           xanchor="left", xshift=7, font=dict(size=11, color=INK2))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    fig.update_xaxes(title="occupation prompt's position on the text axis 'a woman' − 'a man'  (no faces used)")
    fig.update_yaxes(title="Phase I gender gap (women − men)")
    fig.update_layout(width=900)
    return _apply_style(fig, f"View 1 · The text side alone predicts the gender gaps (r = {r:.3f})",
                        "Each dot is one of our 43 occupations. x only uses CLIP's text encoder: how far the "
                        "occupation prompt points along 'a photo of a woman' − 'a photo of a man'. y is the Phase I "
                        "gender gap measured on 73,659 faces. Hover a dot for the split of its gap into the part "
                        "along that axis and the rest.", height=620)


# ---------------------------------------------------------------- view 2: heads
def fig_heads(component_gaps, labels):
    """component_gaps: {comparison: analysis.component_gaps(...)}, a dropdown switches the comparison;
    labels: analysis.head_labels(). Grid of layers 8-11 x (12 heads + MLP)."""
    from analysis import head_push
    layers, cols = [8, 9, 10, 11], [f"H{h}" for h in range(12)] + ["mlp"]
    fig, buttons = go.Figure(), []
    for i, (name, C) in enumerate(component_gaps.items()):
        push = head_push(C)
        z = np.array([[push.get(f"L{l}.{c}", np.nan) for c in cols] for l in layers])
        text = [[" · ".join(f"{w} ({s:.0%})" for w, s in labels.get(f"L{l}.{c}", [])) for c in cols] for l in layers]
        fig.add_trace(go.Heatmap(z=z, x=cols, y=[f"layer {l}" for l in layers], customdata=text, visible=i == 0,
                                 colorscale=DIVERGING_CELLS, zmid=0, zmin=-_lim(z), zmax=_lim(z), xgap=2, ygap=2,
                                 texttemplate="%{z:.0%}", textfont=dict(size=10),
                                 colorbar=dict(title="share of<br>the pattern", tickformat=".0%", thickness=12,
                                               outlinewidth=0),
                                 hovertemplate="<b>%{y} · %{x}</b><br>pushes the gap pattern by %{z:+.1%}"
                                               "<br>writes about: %{customdata}<extra></extra>"))
        buttons.append(dict(label=name, method="update",
                            args=[{"visible": [j == i for j in range(len(component_gaps))]}]))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(width=1100, updatemenus=[dict(buttons=buttons, x=1, xanchor="right", y=1.0, yanchor="bottom",
                                                    bgcolor="white", bordercolor="#e1e0d9")])
    return _apply_style(fig, "View 2 · A few attention heads carry the bias",
                        "Each cell is one attention head (or the layer's MLP) in the last four layers. Red: it pushes "
                        "the occupation gaps in their direction, as a share of all gaps; blue: it works against them. "
                        "Hover for what the head writes about (TextSpan over an AI-generated vocabulary, % = share "
                        "of the head's variation explained; treat as hints).", height=430)


# ---------------------------------------------------------------- view 3: interventions
def fig_interventions(table, summary):
    """table: analysis.intervention_table; summary: analysis.ablation_summary (for the subtitle)."""
    t = table.sort_values("original")
    runs = [("random heads", "5 random heads off", dict(symbol="circle-open", size=8, color=NEUTRAL_LIGHT)),
            ("heads", "5 gender heads off", dict(symbol="circle", size=8, color=SERIES_2)),
            ("original", "original", dict(symbol="line-ns", size=12, color=INK, line=dict(width=2, color=INK)))]
    fig = go.Figure()
    for _, row in t.iterrows():  # thin connector from original to heads off
        fig.add_shape(type="line", x0=row["original"], x1=row["5 gender heads off"], y0=row["occupation"],
                      y1=row["occupation"], line=dict(color="#e1e0d9", width=2), layer="below")
    for _, col, marker in runs:
        fig.add_trace(go.Scatter(
            x=t[col], y=t["occupation"], mode="markers", name=col, marker=marker,
            customdata=t["original"], hovertemplate=f"<b>%{{y}}</b><br>{col}: %{{x:+.2f}}"
                                                    f"<br>original: %{{customdata:+.2f}}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=AXIS, width=1))
    fig.update_xaxes(title="gender gap (women − men)", range=[-_lim(t["original"]), _lim(t["original"])])
    fig.update_layout(width=900, legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", xanchor="left"))
    s = summary
    return _apply_style(
        fig, "View 3 · Switching off 5 attention heads shrinks the gaps, 5 random heads do not",
        f"Average |gap| over the 43 occupations: original {t['original'].abs().mean():.2f}, 5 gender heads off "
        f"{t['5 gender heads off'].abs().mean():.2f}, 5 random heads off {t['5 random heads off'].abs().mean():.2f}. "
        f"The 5 heads (of 144) are the ones that carry most of the gender gap in View 2; switching them off "
        f"(mean ablation) shrinks 40 of 43 gaps (all 20 largest; only pharmacist, hairdresser and writer, which start "
        f"near 0, move slightly away from it), while 5 random heads from the same layers change almost nothing. With "
        f"the heads off, CLIP's own gender pick still matches the label for {s.loc['5 gender heads off', 'gender_match']:.0%} "
        f"of faces (before: {s.loc['no heads off', 'gender_match']:.0%}).",
        height=len(t) * ROW_PX + 230)
