"""
Build trends.html, the long-run trends dashboard (2001-02 to 2024-25).

    pip install pandas numpy plotly
    python build_trends.py

Reads lfs_trends.csv: weighted indicators by survey round, province, urban/rural and sex, computed from the
pooled and harmonised Labour Force Survey (13 rounds). Every chart and every number quoted in the page text
is computed here from that table.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.utils import PlotlyJSONEncoder

HERE = Path(__file__).resolve().parent
T = pd.read_csv(HERE / "lfs_trends.csv", dtype={"area": str}).fillna({"cat": ""})

# ---------------------------------------------------------------------------------------------------------------
# style: same tokens as the district page; palettes checked with the dataviz palette validator
# ---------------------------------------------------------------------------------------------------------------
INK, INK2, GRID, AXIS = "#14325C", "#2E4D78", "#E6EBF2", "#B9C4D6"
FONT = "Source Sans 3, Segoe UI, Arial, sans-serif"
WOMEN, MEN = "#6a4ce2", "#d28e05"
PROV = {0: "Pakistan", 2: "Punjab", 3: "Sindh", 1: "Khyber Pakhtunkhwa", 4: "Balochistan"}
PCOL = {"Pakistan": INK, "Punjab": "#257de0", "Sindh": "#f47230", "Khyber Pakhtunkhwa": "#00b894", "Balochistan": "#b5179e"}
PSHORT = {"Pakistan": "Pakistan", "Punjab": "Punjab", "Sindh": "Sindh", "Khyber Pakhtunkhwa": "KP", "Balochistan": "Balochistan"}
PSYM = {k: "circle" for k in ("Pakistan", "Punjab", "Sindh", "Khyber Pakhtunkhwa", "Balochistan")}
SEQ = [[0, "#cce3fd"], [0.17, "#9dc8f7"], [0.33, "#6aabf1"], [0.5, "#338ced"], [0.67, "#2370cd"], [0.83, "#1757ac"], [1, "#0e3d7e"]]
EDU_RAMP = ["#84b9f3", "#519ced", "#2370cd", "#1b64be", "#0f4a96", "#0e3d7e"]       # ordinal: no schooling -> postgraduate
JOBS = ["Family worker, farm", "Self-employed, farm", "Family worker, non-farm", "Self-employed, non-farm",
        "Private-sector employee", "Public-sector employee", "Other"]
JOBCOL = dict(zip(JOBS, ["#a85d00", "#f2a600", "#c2255c", "#ee7fac", "#6aabf1", "#1757ac", "#8e9bb0"]))
JOBLAB = dict(zip(JOBS, ["Unpaid family work, farm", "Self-employed, farm", "Unpaid family work, non-farm", "Self-employed, non-farm",
                         "Private-sector employee", "Public-sector employee", "Other"]))
EDU = ["No formal education", "Up to primary", "Middle & matric", "Intermediate", "Bachelor's", "Postgraduate"]
UP, DOWN = "#2370cd", "#ec4647"           # diverging pair (blue / red)
EARN_SKIP = {"24_25"}                     # 2024-25 earnings are left out (see the note on the page)

W = T[["wave", "year"]].drop_duplicates().sort_values("year")
WLAB = {w: f"20{w[:2]}-{w[3:]}" for w in W["wave"]}
YLAB = dict(zip(W["year"], W["wave"].map(WLAB)))
FIRST, LAST = W["wave"].iloc[0], W["wave"].iloc[-1]
KEY_WAVES = ["01_02", "05_06", "09_10", "14_15", "20_21", "24_25"]


def darker(c, f=0.6):
    return "#" + "".join(f"{int(int(c[i:i + 2], 16) * f):02x}" for i in (1, 3, 5))


def rgba(c, a):
    return f"rgba({int(c[1:3], 16)},{int(c[3:5], 16)},{int(c[5:7], 16)},{a})"


def get(ind, sex=None, prov=0, area="all", cat=None, skip=()):
    s = T[(T["indicator"] == ind) & (T["prov"] == prov) & (T["area"] == area)]
    if sex is not None:
        s = s[s["sex"] == sex]
    if cat is not None:
        s = s[s["cat"] == cat]
    return s[~s["wave"].isin(skip)].sort_values("year")


def v(ind, wave, **kw):
    s = get(ind, **kw)
    s = s[s["wave"] == wave]["value"]
    return float(s.iloc[0]) if len(s) else np.nan


def style(fig, h, l=56, r=20, t=14, b=46, legend=None, **kw):
    fig.update_layout(height=h, margin=dict(l=l, r=r, t=t, b=b), paper_bgcolor="#fff", plot_bgcolor="#fff", template="none",
                      font=dict(family=FONT, color=INK, size=13), hovermode="closest", dragmode=False,
                      hoverlabel=dict(font=dict(family=FONT, color=INK, size=13), bgcolor="#fff", bordercolor=INK, align="left"),
                      showlegend=legend is not None, **kw)
    if legend is not None:
        fig.update_layout(legend=dict(font=dict(size=13, color=INK), bgcolor="rgba(0,0,0,0)", **legend))
    ax = dict(tickfont=dict(color=INK, size=13), gridcolor=GRID, linecolor=AXIS, showline=True, zeroline=False, automargin=True,
              title_font=dict(color=INK, size=13.5), title_standoff=10, ticks="")
    fig.update_xaxes(**ax)
    fig.update_yaxes(**ax)
    return fig


def wave_axis(fig, waves=KEY_WAVES, **kw):
    yrs = [int(W.set_index("wave").loc[w, "year"]) for w in waves]
    fig.update_xaxes(tickvals=yrs, ticktext=[WLAB[w] for w in waves], showgrid=False, **kw)


def end_labels(fig, labs, px_per_unit, gap=16, xshift=8, **kw):
    """direct labels at line ends, nudged apart so they do not overlap; labs = [(x, y, text, colour)]"""
    last = None
    for x, y, txt, col in sorted(labs, key=lambda t: t[1]):
        p = y * px_per_unit
        if last is not None and p - last < gap:
            p = last + gap
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False, xanchor="left", xshift=xshift, yshift=p - y * px_per_unit,
                           font=dict(size=13, color=darker(col, 0.85) if col != INK else INK), **kw)
        last = p


FIGS, TXT = {}, {}

# ---------------------------------------------------------------------------------------------------------------
# headline tiles
# ---------------------------------------------------------------------------------------------------------------
def spark(s, color, w=150, h=38):
    x, y = s["year"].to_numpy(float), s["value"].to_numpy(float)
    xs = 4 + (x - x.min()) / (x.max() - x.min()) * (w - 8)
    ys = h - 4 - (y - y.min()) / ((y.max() - y.min()) or 1) * (h - 8)
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-hidden="true"><polyline points="{pts}" fill="none" '
            f'stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/><circle cx="{xs[0]:.1f}" cy="{ys[0]:.1f}" r="3.2" '
            f'fill="#fff" stroke="{darker(color)}" stroke-width="1.6"/><circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3.6" '
            f'fill="{color}" stroke="{darker(color)}" stroke-width="1.6"/></svg>')


epr_w, epr_m = get("epr", "Women"), get("epr", "Men")
fpub, cfw, dun, ba = get("fem_pub", "All"), get("cfw", "Women"), get("duncan", "All"), get("ba_pop", "Women")
pk_cfw = cfw.loc[cfw["value"].idxmax()]
first_rise = fpub[fpub["value"] > fpub["value"].iloc[0] + 2]["wave"].iloc[0]
TILES = [
    ("Women in work", epr_w, "#257de0", "%", f"of women aged 15-64 were employed in {WLAB[LAST]}, up from {epr_w['value'].iloc[0]:.1f}% in "
     f"{WLAB[FIRST]}. Men: {epr_m['value'].iloc[-1]:.1f}%."),
    ("Public-sector jobs", fpub, "#b5179e", "%", f"of public-sector employees are women, against {fpub['value'].iloc[0]:.1f}% in {WLAB[FIRST]}; "
     f"the share stayed near 12-13% until it rose from {WLAB[first_rise]}."),
    ("Unpaid family work", cfw, "#a85d00", "%", f"of employed women are unpaid family workers, after a peak of {pk_cfw['value']:.1f}% in "
     f"{WLAB[pk_cfw['wave']]}."),
    ("Industry segregation", dun, "#6a4ce2", "", f"Duncan index (0 = women and men work in the same industries, 100 = fully separated), "
     f"up from {dun['value'].iloc[0]:.1f} in {WLAB[FIRST]}."),
    ("Women graduates", ba, "#00b894", "%", f"of women aged 15-64 hold a bachelor's degree or higher, against {ba['value'].iloc[0]:.1f}% in "
     f"{WLAB[FIRST]}."),
]
TILE_HTML = "".join(
    f'<div class="stat" style="--c:{c}"><div class="k">{k}</div><div class="row"><div class="v">{s["value"].iloc[-1]:.1f}{u}</div>'
    f'{spark(s, c)}</div><div class="d">{d}</div></div>' for k, s, c, u, d in TILES)

# ---------------------------------------------------------------------------------------------------------------
# 1. participation
# ---------------------------------------------------------------------------------------------------------------
fig = go.Figure()
labs = []
for p in [2, 3, 1, 4, 0]:
    name = PROV[p]
    s = get("epr", "Women", prov=p)
    c = PCOL[name]
    fig.add_trace(go.Scatter(x=s["year"], y=s["value"], name=PSHORT[name], mode="lines+markers",
                             line=dict(color=c, width=2 if p == 0 else 2.6, dash="dot" if p == 0 else "solid"),
                             marker=dict(size=7 if p else 6, color=c, symbol=PSYM[name], line=dict(color=darker(c, 0.5), width=1.2)),
                             customdata=s["wave"].map(WLAB), hovertemplate=f"{PSHORT[name]}, %{{customdata}}: %{{y:.1f}}%<extra></extra>"))
    labs.append((s["year"].iloc[-1], s["value"].iloc[-1], f"{PSHORT[name]} {s['value'].iloc[-1]:.0f}%", c))
style(fig, 400, r=110)
wave_axis(fig)
fig.update_yaxes(ticksuffix="%", rangemode="tozero", title_text="Women employed, % of women 15-64")
end_labels(fig, labs, 300 / (max(T[(T.indicator == "epr") & (T.sex == "Women") & (T.area == "all")]["value"]) * 1.05))
for a_, b_ in ((2015.4, 2017.6), (2021.4, 2024.6)):
    fig.add_vrect(x0=a_, x1=b_, fillcolor="#EEF2F8", line_width=0, layer="below")
    fig.add_annotation(x=(a_ + b_) / 2, y=1, yref="paper", text="no round<br>in the data", showarrow=False, yanchor="top",
                       font=dict(size=11.5, color=INK2))
FIGS["f_epr"] = fig
last = {PROV[p]: v("epr", LAST, sex="Women", prov=p) for p in [1, 2, 3, 4]}
TXT["f_epr"] = (f"Pakistan rose from {epr_w['value'].iloc[0]:.1f}% to {epr_w['value'].iloc[-1]:.1f}%. In {WLAB[LAST]} the rate ranged from "
                f"{min(last.values()):.1f}% in {min(last, key=last.get)} to {max(last.values()):.1f}% in {max(last, key=last.get)}.")

# dumbbell: first vs latest round, province x urban/rural (light = first round, dark = latest)
C0, C1 = "#9dc8f7", "#1757ac"
rows = []
for p in [0, 2, 3, 1, 4]:
    for a, al in (("1", "urban"), ("0", "rural")):
        rows.append((f"{PSHORT[PROV[p]]}, {al}", v("epr", FIRST, sex="Women", prov=p, area=a), v("epr", LAST, sex="Women", prov=p, area=a)))
rows.sort(key=lambda r: r[2])
fig = go.Figure()
lx, ly = [], []
for lab, a, b in rows:
    lx += [a, b, None]
    ly += [lab, lab, None]
fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color="#C9D3E3", width=5), hoverinfo="skip", showlegend=False))
for i, (w, c) in enumerate(((FIRST, C0), (LAST, C1))):
    fig.add_trace(go.Scatter(x=[r[1 + i] for r in rows], y=[r[0] for r in rows], mode="markers", name=WLAB[w],
                             marker=dict(size=14, color=c, line=dict(color=darker(c, 0.55), width=1.5)),
                             hovertemplate="%{y}, " + WLAB[w] + ": %{x:.1f}%<extra></extra>"))
for lab, a, b in rows:
    fig.add_annotation(x=max(a, b), y=lab, text=f"{b:.0f}% ({b - a:+.0f})", showarrow=False, xanchor="left", xshift=12,
                       font=dict(size=12.5, color=INK))
style(fig, 470, l=130, r=90, legend=dict(orientation="h", x=0, y=1.08))
fig.update_yaxes(categoryorder="array", categoryarray=[r[0] for r in rows], showgrid=False)
fig.update_xaxes(ticksuffix="%", rangemode="tozero", title_text="Women employed, % of women 15-64")
FIGS["f_dumb"] = fig
ch = sorted(rows, key=lambda r: r[2] - r[1])
TXT["f_dumb"] = (f"Sorted by the {WLAB[LAST]} rate; labels show the {WLAB[LAST]} rate and the change in points. The largest rise was in "
                 f"{ch[-1][0]} ({ch[-1][2] - ch[-1][1]:+.0f}), the smallest in {ch[0][0]} ({ch[0][2] - ch[0][1]:+.0f}).")

# heatmap: age x round
ages = ["15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64"]
s = get("epr_age", "Women")
z = s.pivot_table(index="cat", columns="wave", values="value").reindex(index=ages, columns=list(W["wave"]))
fig = go.Figure(go.Heatmap(z=z.values, x=[WLAB[w] for w in z.columns], y=ages, colorscale=SEQ, zmin=0, texttemplate="%{z:.0f}",
                           textfont=dict(size=12.5), xgap=2, ygap=2, colorbar=dict(thickness=10, len=0.8, ticksuffix="%", outlinewidth=0,
                           tickfont=dict(color=INK, size=12.5)), hovertemplate="Age %{y}, %{x}: %{z:.1f}%<extra></extra>"))
style(fig, 420, l=60, b=60)
fig.update_xaxes(type="category", showgrid=False, showline=False, tickangle=-45)
fig.update_yaxes(showgrid=False, showline=False, title_text="Age group", autorange="reversed")
FIGS["f_age"] = fig
pk = z[LAST].idxmax()
TXT["f_age"] = (f"Women employed (%) by age group and survey round. In {WLAB[LAST]} the rate peaked at {pk} ({z.loc[pk, LAST]:.0f}%); "
                f"in {WLAB[FIRST]} it peaked at {z[FIRST].idxmax()} ({z[FIRST].max():.0f}%).")

# grouped bars: education, first vs latest round
fig = go.Figure()
ev = {}
for w, c in ((FIRST, C0), (LAST, C1)):
    ev[w] = [v("epr_edu", w, sex="Women", cat=e) for e in EDU]
    fig.add_trace(go.Bar(y=EDU, x=ev[w], orientation="h", name=WLAB[w], marker=dict(color=c, line=dict(color=darker(c, 0.6), width=1)),
                         text=[f"{x:.0f}%" for x in ev[w]], textposition="outside", textfont=dict(size=12.5, color=INK), cliponaxis=False,
                         hovertemplate=f"%{{y}}, {WLAB[w]}: %{{x:.1f}}%<extra></extra>"))
style(fig, 470, l=150, r=40, legend=dict(orientation="h", x=0, y=1.08, traceorder="normal"), barmode="group", bargap=0.28, bargroupgap=0.06)
fig.update_yaxes(categoryorder="array", categoryarray=EDU[::-1], showgrid=False)
fig.update_xaxes(ticksuffix="%", rangemode="tozero", title_text="Women employed, % of women 15-64 with that education")
FIGS["f_edu"] = fig
fell = [e.lower() for e, a, b in zip(EDU, ev[FIRST], ev[LAST]) if b < a]
mid = min(ev[LAST][1:5])
ushape = ev[LAST][0] > mid and ev[LAST][-1] > mid
TXT["f_edu"] = (f"The rate rose for {len(EDU) - len(fell)} of {len(EDU)} education levels" + (f" and fell for {', '.join(fell)}" if fell else "")
                + (f". In {WLAB[LAST]} it is highest at the two ends, no formal education ({ev[LAST][0]:.0f}%) and postgraduate "
                   f"({ev[LAST][-1]:.0f}%), and lowest in between." if ushape else "."))

# ---------------------------------------------------------------------------------------------------------------
# 2. change across time
# ---------------------------------------------------------------------------------------------------------------
# small multiples: women and men over time, eight indicators
SM = [("epr", "Employment rate"), ("paid", "Paid employees"), ("cfw", "Unpaid family workers"), ("agri", "Work in agriculture"),
      ("prof", "Professional and technical jobs"), ("pub_nonag", "Public sector, of non-farm jobs"), ("ba_pop", "Bachelor's degree or higher"),
      ("pub_eduhealth", "Education and health, of public jobs")]
fig = make_subplots(rows=2, cols=4, subplot_titles=[t for _, t in SM], horizontal_spacing=0.07, vertical_spacing=0.22)
for k, (ind, _) in enumerate(SM):
    r, c = k // 4 + 1, k % 4 + 1
    for sx, col in (("Women", WOMEN), ("Men", MEN)):
        s = get(ind, sx)
        fig.add_trace(go.Scatter(x=s["year"], y=s["value"], mode="lines+markers", name=sx, legendgroup=sx, showlegend=k == 0,
                                 line=dict(color=col, width=2.4), marker=dict(size=5, color=col, line=dict(color=darker(col, 0.5), width=1)),
                                 customdata=s["wave"].map(WLAB), hovertemplate=f"{sx}, %{{customdata}}: %{{y:.1f}}%<extra></extra>"), row=r, col=c)
        fig.add_annotation(x=s["year"].iloc[-1], y=s["value"].iloc[-1], text=f"{s['value'].iloc[-1]:.0f}", showarrow=False, xanchor="left",
                           xshift=6, font=dict(size=12.5, color=darker(col, 0.8)), row=r, col=c)
style(fig, 600, t=46, r=24, legend=dict(orientation="h", x=0, y=1.13))
fig.update_xaxes(tickvals=[2002, 2025], ticktext=["2001-02", "2024-25"], range=[2000.5, 2027.8], showgrid=False, tickfont=dict(size=12, color=INK))
fig.update_yaxes(rangemode="tozero", ticksuffix="%", nticks=5)
for a in fig.layout.annotations[:len(SM)]:
    a.font = dict(size=14, color=INK)
FIGS["f_sm"] = fig
chg = [(t, get(i, "Women")["value"].iloc[0], get(i, "Women")["value"].iloc[-1]) for i, t in SM]
pw0, pw1 = get("paid", "Women")["value"].iloc[[0, -1]]
pm0, pm1 = get("paid", "Men")["value"].iloc[[0, -1]]
TXT["f_sm"] = (f"Percent. Employment rate and degree: % of people aged 15-64; paid, unpaid, agriculture and professional: % of the employed. "
               f"Paid employees fell from {pw0:.0f}% to {pw1:.0f}% of employed women while rising from {pm0:.0f}% to {pm1:.0f}% of employed men.")

def place_labels(xs, ys, names, ppu, char=7.3, h=17):
    """choose a text position per point so labels do not overlap each other or the other dots (greedy, in pixels)"""
    cand = {"middle right": (10, None, -h / 2), "middle left": (-10, "r", -h / 2), "top center": (0, "c", 9),
            "bottom center": (0, "c", -9 - h), "top right": (6, None, 6), "bottom right": (6, None, -6 - h)}
    pts = [(x * ppu, y * ppu) for x, y in zip(xs, ys)]
    boxes, out = [], []
    for (px, py), n in zip(pts, names):
        w = char * len(n) + 4
        best = "middle right"
        for pos, (dx, anchor, dy) in cand.items():
            x0 = px + dx - (w if anchor == "r" else w / 2 if anchor == "c" else 0)
            b = (x0, py + dy, x0 + w, py + dy + h)
            hit = any(not (b[2] < c[0] or b[0] > c[2] or b[3] < c[1] or b[1] > c[3]) for c in boxes)
            hit = hit or any(b[0] - 8 < qx < b[2] + 8 and b[1] - 8 < qy < b[3] + 8 for qx, qy in pts if (qx, qy) != (px, py))
            if not hit:
                best = pos
                boxes.append(b)
                break
        else:
            boxes.append((px, py, px, py))
        out.append(best)
    return out


# then and now: first round (across) against latest round (up), with a 45-degree line
THEN = [("epr", "Women", "Women's employment rate"), ("epr", "Men", "Men's employment rate"),
        ("paid", "Women", "Paid employees, % of employed women"), ("cfw", "Women", "Unpaid family workers, % of employed women"),
        ("agri", "Women", "Agriculture, % of employed women"), ("prof", "Women", "Professional and technical jobs, % of employed women"),
        ("pub_nonag", "Women", "Public sector, % of women's non-farm jobs"), ("ba_pop", "Women", "Women with a bachelor's degree or higher"),
        ("fem_pub", "All", "Women's share of public-sector employees"), ("fem_emp", "All", "Women's share of all employment")]
fig = go.Figure()
hi_ = []
for k, (ind, sx, lab) in enumerate(THEN):
    xs, ys, names, cols = [], [], [], []
    for p in [0, 2, 3, 1, 4]:
        a, b = v(ind, FIRST, sex=sx, prov=p), v(ind, LAST, sex=sx, prov=p)
        if np.isfinite(a) and np.isfinite(b):
            xs.append(a); ys.append(b); names.append(PSHORT[PROV[p]]); cols.append(PCOL[PROV[p]])
    hi_.append(max(xs + ys) * 1.12)
    tpos = place_labels(xs, ys, names, (520 - 60 - 46) / hi_[-1])
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=names, textposition=tpos, textfont=dict(size=13, color=INK),
                             marker=dict(size=[17 if n == "Pakistan" else 14 for n in names], color=cols, line=dict(color=[darker(c, 0.5) for c in cols], width=1.5)),
                             visible=k == 0, name=lab, hovertemplate=f"%{{text}}<br>{WLAB[FIRST]}: %{{x:.1f}}%<br>{WLAB[LAST]}: %{{y:.1f}}%<extra></extra>"))
fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color=INK, width=1.4, dash="dash"), hoverinfo="skip", showlegend=False))
style(fig, 520, l=60, r=30, t=60)
fig.update_xaxes(range=[0, hi_[0]], ticksuffix="%", title_text=f"{WLAB[FIRST]}", constrain="domain")
fig.update_yaxes(range=[0, hi_[0]], ticksuffix="%", title_text=f"{WLAB[LAST]}", scaleanchor="x", scaleratio=1)
fig.add_annotation(x=0.02, y=0.98, xref="paper", yref="paper", text="Above the line: higher in " + WLAB[LAST], showarrow=False, xanchor="left",
                   yanchor="top", font=dict(size=12.5, color=INK2))
fig.add_annotation(x=0.98, y=0.02, xref="paper", yref="paper", text="Below the line: lower", showarrow=False, xanchor="right", yanchor="bottom",
                   font=dict(size=12.5, color=INK2))
n = len(THEN)
fig.update_layout(updatemenus=[dict(type="dropdown", x=0, xanchor="left", y=1.13, yanchor="top", active=0, bgcolor="#fff", bordercolor=AXIS,
                                    font=dict(color=INK, size=13.5),
                                    buttons=[dict(label=lab, method="update", args=[{"visible": [j == k for j in range(n)] + [True]},
                                                                                     {"xaxis.range": [0, hi_[k]], "yaxis.range": [0, hi_[k]]}])
                                             for k, (_, _, lab) in enumerate(THEN)])])
FIGS["f_then"] = fig
up = sum(v("epr", LAST, sex="Women", prov=p) > v("epr", FIRST, sex="Women", prov=p) for p in [1, 2, 3, 4])
TXT["f_then"] = (f"Each dot is Pakistan or a province: its {WLAB[FIRST]} value across, its {WLAB[LAST]} value up; the dashed line marks no change. "
                 f"Pick an indicator from the menu. For women's employment, {up} of 4 provinces sit above the line.")

# change in points, Pakistan, the same ten indicators
SHORT = {"Women's employment rate": "Women's employment rate", "Men's employment rate": "Men's employment rate",
         "Paid employees, % of employed women": "Paid employees (women)", "Unpaid family workers, % of employed women": "Unpaid family workers (women)",
         "Agriculture, % of employed women": "Work in agriculture (women)", "Professional and technical jobs, % of employed women": "Professional & technical (women)",
         "Public sector, % of women's non-farm jobs": "Public sector, non-farm (women)", "Women with a bachelor's degree or higher": "Bachelor's degree+ (women)",
         "Women's share of public-sector employees": "Women's share of public jobs", "Women's share of all employment": "Women's share of all jobs"}
rows = sorted([(SHORT[lab], v(ind, FIRST, sex=sx), v(ind, LAST, sex=sx)) for ind, sx, lab in THEN], key=lambda r: r[2] - r[1])
fig = go.Figure(go.Bar(y=[r[0] for r in rows], x=[r[2] - r[1] for r in rows], orientation="h",
                       marker=dict(color=[UP if r[2] >= r[1] else DOWN for r in rows], line=dict(color=[darker(UP if r[2] >= r[1] else DOWN) for r in rows], width=1)),
                       text=[f"{r[2] - r[1]:+.1f}" for r in rows], textposition="outside", textfont=dict(size=12.5, color=INK), cliponaxis=False,
                       customdata=[[r[1], r[2]] for r in rows],
                       hovertemplate=f"%{{y}}<br>{WLAB[FIRST]}: %{{customdata[0]:.1f}}% · {WLAB[LAST]}: %{{customdata[1]:.1f}}%<extra></extra>"))
style(fig, 520, l=210, r=40)
dmin, dmax = min(r[2] - r[1] for r in rows), max(r[2] - r[1] for r in rows)
fig.update_xaxes(range=[min(dmin, 0) * 1.3 - 1, max(dmax, 0) * 1.25 + 1], zeroline=True, zerolinecolor=INK, zerolinewidth=1.2,
                 title_text=f"Change in points, {WLAB[FIRST]} to {WLAB[LAST]}, Pakistan")
fig.update_yaxes(showgrid=False)
FIGS["f_chg"] = fig
TXT["f_chg"] = (f"Blue = rose, red = fell. Largest rise: {rows[-1][0].lower()} ({rows[-1][1]:.1f}% → {rows[-1][2]:.1f}%); "
                f"largest fall: {rows[0][0].lower()} ({rows[0][1]:.1f}% → {rows[0][2]:.1f}%).")

# ---------------------------------------------------------------------------------------------------------------
# 3. type of work
# ---------------------------------------------------------------------------------------------------------------
fig = go.Figure()
for sx in ("Women", "Men"):
    for j in JOBS:
        s = get("job", sx, cat=j)
        fig.add_trace(go.Scatter(x=s["year"], y=s["value"], name=JOBLAB[j], stackgroup=sx, mode="lines", visible=sx == "Women",
                                 line=dict(color=darker(JOBCOL[j], 0.75), width=0.8), fillcolor=JOBCOL[j], legendgroup=j,
                                 customdata=s["wave"].map(WLAB), hovertemplate=f"{JOBLAB[j]}, %{{customdata}}: %{{y:.1f}}%<extra>{sx}</extra>"))
style(fig, 430, r=20, legend=dict(orientation="h", x=0, y=-0.12, yanchor="top", traceorder="normal", entrywidth=0.5, entrywidthmode="fraction"))
wave_axis(fig)
fig.update_yaxes(range=[0, 100], ticksuffix="%", title_text="Share of employed")
n = len(JOBS)
fig.update_layout(height=470, margin=dict(b=130, t=44), updatemenus=[dict(type="buttons", direction="left", x=1, xanchor="right", y=1.16, yanchor="top",
    showactive=True, bgcolor="#fff", bordercolor=AXIS, font=dict(color=INK, size=13), active=0,
    buttons=[dict(label="Women", method="update", args=[{"visible": [True] * n + [False] * n}]),
             dict(label="Men", method="update", args=[{"visible": [False] * n + [True] * n}])])])
FIGS["f_jobs"] = fig
ff, fl = v("job", FIRST, sex="Women", cat="Family worker, farm"), v("job", LAST, sex="Women", cat="Family worker, farm")
TXT["f_jobs"] = (f"Unpaid family work on farms was {ff:.1f}% of women's employment in {WLAB[FIRST]} and {fl:.1f}% in {WLAB[LAST]}. "
                 "Use the buttons to compare with men.")

# waffle: 100 employed women, latest round
vals = {j: v("job", LAST, sex="Women", cat=j) for j in JOBS}
tot = sum(vals.values())
raw = {j: 100 * x / tot for j, x in vals.items()}
cells = {j: int(np.floor(x)) for j, x in raw.items()}
for j in sorted(raw, key=lambda j: raw[j] - cells[j], reverse=True)[:100 - sum(cells.values())]:
    cells[j] += 1
seq = [j for j in JOBS for _ in range(cells[j])]
sq, gp = 22, 4
svg = [f'<svg viewBox="0 0 {10 * (sq + gp)} {10 * (sq + gp)}" width="{10 * (sq + gp)}" height="{10 * (sq + gp)}" role="img" '
       f'aria-label="Waffle chart: 100 employed women by type of work">']
for k, j in enumerate(seq):
    col, row = k // 10, 9 - k % 10
    svg.append(f'<rect x="{col * (sq + gp)}" y="{row * (sq + gp)}" width="{sq}" height="{sq}" rx="4" fill="{JOBCOL[j]}" '
               f'stroke="{darker(JOBCOL[j], 0.7)}" stroke-width="1"><title>{JOBLAB[j]}: {cells[j]} of 100</title></rect>')
svg.append("</svg>")
WAFFLE = "".join(svg)
WAFFLE_LEG = "".join(f'<div class="wl"><span class="sq" style="background:{JOBCOL[j]};border-color:{darker(JOBCOL[j], 0.7)}"></span>'
                     f'<b>{cells[j]}</b> {JOBLAB[j].lower()}</div>' for j in JOBS if cells[j])

# diverging bars: change in women's share of each industry's workforce
rows = []
for c in sorted(T[T.indicator == "fem_ind"]["cat"].unique()):
    a, b = v("fem_ind", FIRST, sex="All", cat=c), v("fem_ind", LAST, sex="All", cat=c)
    if np.isfinite(a) and np.isfinite(b):
        rows.append((c, a, b, b - a))
rows.sort(key=lambda r: r[3])
fig = go.Figure(go.Bar(y=[r[0] for r in rows], x=[r[3] for r in rows], orientation="h",
                       marker=dict(color=[UP if r[3] >= 0 else DOWN for r in rows], line=dict(color=[darker(UP if r[3] >= 0 else DOWN) for r in rows], width=1)),
                       text=[f"{r[3]:+.1f}" for r in rows], textposition="outside", textfont=dict(size=12.5, color=INK), cliponaxis=False,
                       customdata=[[r[1], r[2]] for r in rows],
                       hovertemplate="%{y}<br>Women's share: %{customdata[0]:.1f}% → %{customdata[1]:.1f}%<br>Change: %{x:+.1f} points<extra></extra>"))
style(fig, 440, l=200, r=50)
fig.update_xaxes(title_text=f"Change in women's share of the industry's workers, {WLAB[FIRST]} to {WLAB[LAST]} (points)", zeroline=True,
                 zerolinecolor=INK, zerolinewidth=1.2)
fig.update_yaxes(showgrid=False)
FIGS["f_ind"] = fig
TXT["f_ind"] = (f"Blue = women's share rose, red = fell. Largest rise: {rows[-1][0].lower()} ({rows[-1][1]:.0f}% → {rows[-1][2]:.0f}%); "
                f"largest fall: {rows[0][0].lower()} ({rows[0][1]:.0f}% → {rows[0][2]:.0f}%). Hover for levels.")

# area: segregation index
fig = go.Figure()
for a, al, c, d in (("1", "Urban", "#257de0", "dash"), ("0", "Rural", "#a85d00", "dot")):
    s = get("duncan", "All", area=a)
    fig.add_trace(go.Scatter(x=s["year"], y=s["value"], name=al, mode="lines+markers", line=dict(color=c, width=2, dash=d),
                             marker=dict(size=6, color=c, line=dict(color=darker(c, 0.5), width=1)),
                             customdata=s["wave"].map(WLAB), hovertemplate=f"{al}, %{{customdata}}: %{{y:.1f}}<extra></extra>"))
fig.add_trace(go.Scatter(x=dun["year"], y=dun["value"], name="Pakistan", mode="lines+markers", fill="tozeroy", fillcolor=rgba("#6a4ce2", 0.14),
                         line=dict(color="#6a4ce2", width=2.8), marker=dict(size=8, color="#6a4ce2", line=dict(color=darker("#6a4ce2", 0.5), width=1.3)),
                         customdata=dun["wave"].map(WLAB), hovertemplate="Pakistan, %{customdata}: %{y:.1f}<extra></extra>"))
style(fig, 380, legend=dict(orientation="h", x=0, y=1.1))
wave_axis(fig)
fig.update_yaxes(range=[0, 70], title_text="Duncan index (0-100)")
for i in (0, -1):
    fig.add_annotation(x=dun["year"].iloc[i], y=dun["value"].iloc[i], text=f"<b>{dun['value'].iloc[i]:.0f}</b>", showarrow=False, yshift=16,
                       font=dict(size=14, color=INK))
FIGS["f_dun"] = fig
TXT["f_dun"] = ("Share of women (or men) who would have to change industry for both sexes to have the same industry mix. "
                f"Pakistan: {dun['value'].iloc[0]:.0f} in {WLAB[FIRST]}, {dun['value'].iloc[-1]:.0f} in {WLAB[LAST]}.")

# ---------------------------------------------------------------------------------------------------------------
# 4. public sector
# ---------------------------------------------------------------------------------------------------------------
order = [0, 2, 3, 1, 4]
fig = make_subplots(rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=[PSHORT[PROV[p]] for p in order])
nat = get("fem_pub", "All")
for k, p in enumerate(order, start=1):
    s = get("fem_pub", "All", prov=p)
    c = PCOL[PROV[p]]
    if p:
        fig.add_trace(go.Scatter(x=nat["year"], y=nat["value"], mode="lines", line=dict(color=INK, width=1.3, dash="dot"), hoverinfo="skip",
                                 showlegend=False), row=1, col=k)
    fig.add_trace(go.Scatter(x=s["year"], y=s["value"], mode="lines+markers", fill="tozeroy", fillcolor=rgba(c, 0.13), line=dict(color=c, width=2.4),
                             marker=dict(size=6, color=c, line=dict(color=darker(c, 0.5), width=1)), showlegend=False,
                             customdata=s["wave"].map(WLAB), hovertemplate=f"{PSHORT[PROV[p]]}, %{{customdata}}: %{{y:.1f}}%<extra></extra>"),
                  row=1, col=k)
    fig.add_annotation(x=s["year"].iloc[-1], y=s["value"].iloc[-1], text=f"{s['value'].iloc[-1]:.0f}%", showarrow=False, yshift=14,
                       font=dict(size=13, color=INK), row=1, col=k)
style(fig, 330, t=36)
fig.update_xaxes(tickvals=[2002, 2025], ticktext=["2001-02", "2024-25"], range=[1999.5, 2027.5], showgrid=False, tickfont=dict(size=12, color=INK))
fig.update_yaxes(range=[0, max(T[(T.indicator == "fem_pub") & (T.area == "all")]["value"]) * 1.15], ticksuffix="%")
fig.update_yaxes(title_text="Women, % of public employees", row=1, col=1)
for a in fig.layout.annotations[:5]:
    a.font = dict(size=14, color=INK)
FIGS["f_pubsm"] = fig
fl = {PROV[p]: v("fem_pub", LAST, sex="All", prov=p) for p in [1, 2, 3, 4]}
TXT["f_pubsm"] = (f"Dotted line = Pakistan. In {WLAB[LAST]} women held {max(fl.values()):.0f}% of public jobs in {max(fl, key=fl.get)} "
                  f"and {min(fl.values()):.0f}% in {min(fl, key=fl.get)}.")

# 100% stacked bars: level of government, women and men, first and latest round
TIERS = ["Provincial", "Federal", "Local", "Public enterprise"]
TCOL = {"Provincial": "#1757ac", "Federal": "#6aabf1", "Local": "#f2a600", "Public enterprise": "#8e9bb0"}
rlab = [f"Women, {WLAB[FIRST]}", f"Women, {WLAB[LAST]}", f"Men, {WLAB[FIRST]}", f"Men, {WLAB[LAST]}"]
rkey = [("Women", FIRST), ("Women", LAST), ("Men", FIRST), ("Men", LAST)]
tot = {rk: sum(v("tier", rk[1], sex=rk[0], cat=t) for t in TIERS) for rk in rkey}
fig = go.Figure()
for t in TIERS:
    vals = [100 * v("tier", w, sex=sx, cat=t) / tot[(sx, w)] for sx, w in rkey]
    fig.add_trace(go.Bar(y=rlab, x=vals, orientation="h", name=t, marker=dict(color=TCOL[t], line=dict(color=darker(TCOL[t], 0.7), width=1)),
                         text=[f"{x:.0f}" if x >= 5 else "" for x in vals], textposition="inside", insidetextanchor="middle",
                         textfont=dict(size=13, color="#fff" if t == "Provincial" else INK), hovertemplate=f"%{{y}}: {t} %{{x:.1f}}%<extra></extra>"))
style(fig, 400, l=130, r=20, legend=dict(orientation="h", x=0, y=1.2, traceorder="normal", entrywidth=0.5, entrywidthmode="fraction"), barmode="stack", bargap=0.35)
fig.update_layout(margin=dict(t=50))
fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=False, title_text="Share of public-sector employees of each sex")
fig.update_yaxes(categoryorder="array", categoryarray=rlab[::-1], showgrid=False)
FIGS["f_tier"] = fig
wp0 = 100 * v("tier", FIRST, sex="Women", cat="Provincial") / tot[("Women", FIRST)]
wp1 = 100 * v("tier", LAST, sex="Women", cat="Provincial") / tot[("Women", LAST)]
mp1 = 100 * v("tier", LAST, sex="Men", cat="Provincial") / tot[("Men", LAST)]
TXT["f_tier"] = (f"Provincial governments employ {wp1:.0f}% of women in public jobs ({wp0:.0f}% in {WLAB[FIRST]}), against {mp1:.0f}% of men.")

# pyramid: education of public employees, women vs men, latest round
fig = go.Figure()
ew = [v("edu_pub", LAST, sex="Women", cat=e) for e in EDU]
em = [v("edu_pub", LAST, sex="Men", cat=e) for e in EDU]
fig.add_trace(go.Bar(y=EDU, x=[-x for x in ew], orientation="h", name="Women", marker=dict(color=WOMEN, line=dict(color=darker(WOMEN), width=1)),
                     text=[f"{x:.0f}%" for x in ew], textposition="outside", textfont=dict(size=12.5, color=INK), cliponaxis=False,
                     customdata=ew, hovertemplate="Women, %{y}: %{customdata:.1f}%<extra></extra>"))
fig.add_trace(go.Bar(y=EDU, x=em, orientation="h", name="Men", marker=dict(color=MEN, line=dict(color=darker(MEN), width=1)),
                     text=[f"{x:.0f}%" for x in em], textposition="outside", textfont=dict(size=12.5, color=INK), cliponaxis=False,
                     hovertemplate="Men, %{y}: %{x:.1f}%<extra></extra>"))
mx = max(ew + em) * 1.25
style(fig, 380, l=150, r=30, legend=dict(orientation="h", x=0.5, xanchor="center", y=1.1), barmode="overlay", bargap=0.25)
fig.update_xaxes(range=[-mx, mx], tickvals=[-40, -20, 0, 20, 40], ticktext=["40%", "20%", "0", "20%", "40%"], zeroline=True, zerolinecolor=INK,
                 title_text="Share of public-sector employees of each sex")
fig.update_yaxes(showgrid=False)
FIGS["f_pyr"] = fig
hi_w = sum(ew[3:]) if len(ew) == 6 else np.nan
TXT["f_pyr"] = (f"Highest education of public-sector employees, {WLAB[LAST]}. {hi_w:.0f}% of women in public jobs have intermediate "
                f"education or more, against {sum(em[3:]):.0f}% of men.")

# ribbon: adjusted public-sector pay premium with 95% confidence bands
fig = go.Figure()
for sx, c in (("Women", WOMEN), ("Men", MEN)):
    s = get("prem_adj", sx, skip=EARN_SKIP)
    fig.add_trace(go.Scatter(x=pd.concat([s["year"], s["year"][::-1]]), y=pd.concat([s["hi"], s["lo"][::-1]]), fill="toself",
                             fillcolor=rgba(c, 0.18), line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=s["year"], y=s["value"], name=sx, mode="lines+markers", line=dict(color=c, width=2.6),
                             marker=dict(size=8, color=c, line=dict(color=darker(c, 0.5), width=1.3)),
                             customdata=np.stack([s["wave"].map(WLAB), s["lo"], s["hi"]], axis=-1),
                             hovertemplate=f"{sx}, %{{customdata[0]}}: %{{y:.0f}}% (95% CI %{{customdata[1]:.0f}} to %{{customdata[2]:.0f}})<extra></extra>"))
style(fig, 380, legend=dict(orientation="h", x=0, y=1.1))
wave_axis(fig, ["01_02", "05_06", "09_10", "14_15", "20_21"])
fig.update_yaxes(ticksuffix="%", rangemode="tozero", title_text="Public-sector pay premium")
FIGS["f_prem"] = fig
pw, pm = get("prem_adj", "Women", skip=EARN_SKIP), get("prem_adj", "Men", skip=EARN_SKIP)
TXT["f_prem"] = (f"How much more public employees earn than private employees with the same education, age and location (bands: 95% "
                 f"confidence). {WLAB[pw['wave'].iloc[-1]]}: women {pw['value'].iloc[-1]:.0f}%, men {pm['value'].iloc[-1]:.0f}%.")

# ---------------------------------------------------------------------------------------------------------------
# 5. pay
# ---------------------------------------------------------------------------------------------------------------
fig = go.Figure()
bw = ["01_02", "10_11", "20_21"]
for sx, sec, c, fillc in (("Women", "Private", WOMEN, rgba(WOMEN, 0.25)), ("Women", "Public", WOMEN, rgba(WOMEN, 0.75)),
                          ("Men", "Private", MEN, rgba(MEN, 0.25)), ("Men", "Public", MEN, rgba(MEN, 0.75))):
    q = {k: [v("wq", w, sex=sx, cat=f"{sec}|{k}") for w in bw] for k in ("p10", "p25", "p50", "p75", "p90")}
    fig.add_trace(go.Box(x=[WLAB[w] for w in bw], q1=q["p25"], median=q["p50"], q3=q["p75"], lowerfence=q["p10"], upperfence=q["p90"],
                         name=f"{sx}, {sec.lower()}", fillcolor=fillc, line=dict(color=darker(c, 0.6), width=1.6), whiskerwidth=0.5,
                         offsetgroup=f"{sx}{sec}", hoverinfo="y"))
style(fig, 420, legend=dict(orientation="h", x=0, y=1.1), boxmode="group", boxgap=0.25, boxgroupgap=0.12)
fig.update_yaxes(type="log", tickvals=[5000, 10000, 20000, 50000, 100000, 200000], ticktext=["5k", "10k", "20k", "50k", "100k", "200k"],
                 title_text="Monthly earnings, rupees at constant prices (log scale)")
fig.update_xaxes(type="category", showgrid=False)
FIGS["f_box"] = fig
mw, mm = v("wq", "20_21", sex="Women", cat="Private|p50"), v("wq", "20_21", sex="Men", cat="Private|p50")
TXT["f_box"] = (f"Paid employees. Boxes: 25th to 75th percentile with the median; whiskers: 10th to 90th percentile. In 2020-21 the median "
                f"woman in a private paid job earned {mw / mm * 100:.0f}% of the median man's earnings.")

# grouped columns: raw gender pay gap
fig = go.Figure()
for sec, c in (("Private", "#6aabf1"), ("Public", "#1757ac")):
    s = get("paygap", "All", cat=sec, skip=EARN_SKIP)
    fig.add_trace(go.Bar(x=s["wave"].map(WLAB), y=s["value"], name=f"{sec} sector", marker=dict(color=c, line=dict(color=darker(c), width=1)),
                         text=[f"{x:.0f}" for x in s["value"]], textposition="outside", textfont=dict(size=12, color=INK), cliponaxis=False,
                         hovertemplate=f"{sec} sector, %{{x}}: women's median pay %{{y:.1f}}% below men's<extra></extra>"))
style(fig, 380, legend=dict(orientation="h", x=0, y=1.1), barmode="group", bargap=0.25, bargroupgap=0.08)
fig.update_xaxes(type="category", showgrid=False, tickangle=-45)
fig.update_yaxes(ticksuffix="%", title_text="Gap in median monthly pay, % of men's")
FIGS["f_gap"] = fig
gp_ = get("paygap", "All", cat="Private", skip=EARN_SKIP)
gu_ = get("paygap", "All", cat="Public", skip=EARN_SKIP)
TXT["f_gap"] = (f"Raw gap between women's and men's median pay. Private sector: {gp_['value'].min():.0f}% to {gp_['value'].max():.0f}% across "
                f"rounds; public sector: {gu_['value'].min():.0f}% to {gu_['value'].max():.0f}%.")

# forest plot: adjusted gender pay gap with 95% CI
fig = go.Figure()
for sec, c in (("Private", "#6aabf1"), ("Public", "#1757ac")):
    s = get("gap_adj", "All", cat=sec, skip=EARN_SKIP)
    fig.add_trace(go.Scatter(y=s["wave"].map(WLAB), x=s["value"], name=f"{sec} sector", mode="markers",
                             error_x=dict(type="data", symmetric=False, array=s["hi"] - s["value"], arrayminus=s["value"] - s["lo"],
                                          color=darker(c, 0.75), thickness=2, width=5),
                             marker=dict(size=11, color=c, symbol="circle", line=dict(color=darker(c, 0.5), width=1.4)),
                             customdata=np.stack([s["lo"], s["hi"]], axis=-1),
                             hovertemplate=f"{sec}, %{{y}}: %{{x:.0f}}% (95% CI %{{customdata[0]:.0f}} to %{{customdata[1]:.0f}})<extra></extra>"))
style(fig, 470, l=80, legend=dict(orientation="h", x=0, y=1.07), scattermode="group", scattergap=0.4)
fig.update_yaxes(type="category", autorange="reversed", showgrid=False)
fig.update_xaxes(ticksuffix="%", zeroline=True, zerolinecolor=INK, zerolinewidth=1.2, title_text="Women's pay gap after adjusting for education, age and location")
FIGS["f_adj"] = fig
ga = get("gap_adj", "All", cat="Private", skip=EARN_SKIP)
TXT["f_adj"] = (f"Dots: estimated gap; lines: 95% confidence intervals. Comparable women earned {ga['value'].iloc[-1]:.0f}% less than men in "
                f"private paid jobs in {WLAB[ga['wave'].iloc[-1]]}.")

# waterfall: Oaxaca-Blinder decomposition, 2020-21
ow = "20_21"
parts = ["Education", "Age", "Location", "Public sector", "Unexplained"]
vals = [v("oaxaca", ow, sex="All", cat=c) for c in parts]
total = v("oaxaca", ow, sex="All", cat="Total gap")
fig = go.Figure(go.Waterfall(x=parts + ["Total gap"], y=vals + [total], measure=["relative"] * len(parts) + ["total"],
                             text=[f"{x:+.1f}" for x in vals] + [f"{total:.1f}"], textposition="outside", textfont=dict(size=13, color=INK),
                             increasing=dict(marker=dict(color=DOWN, line=dict(color=darker(DOWN), width=1))),
                             decreasing=dict(marker=dict(color=UP, line=dict(color=darker(UP), width=1))),
                             totals=dict(marker=dict(color=INK, line=dict(color="#061a33", width=1))),
                             connector=dict(line=dict(color=AXIS, width=1.2, dash="dot")), cliponaxis=False,
                             hovertemplate="%{x}: %{y:+.1f} log points<extra></extra>"))
style(fig, 380, t=24)
fig.update_xaxes(showgrid=False)
fig.update_yaxes(title_text="Log points (×100)", zeroline=True, zerolinecolor=INK)
FIGS["f_oax"] = fig
TXT["f_oax"] = (f"Why women's average log pay is lower than men's, 2020-21: red bars widen the gap, blue bars narrow it. Differences in "
                f"education narrow it by {abs(vals[0]):.1f} points; the unexplained part is {vals[-1]:.1f} points, larger than the total "
                f"gap of {total:.1f}.")

# ---------------------------------------------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------------------------------------------
def card(fid, title, wide=False, extra=""):
    return (f'<div class="card{" wide" if wide else ""}"><div class="ct">{title}</div><div class="cs">{TXT[fid]}</div>{extra}'
            f'<div id="{fid}"></div></div>')


SECTIONS = [
    ("Participation", "How many women work, and who", [
        card("f_epr", "Women's employment rate by province", wide=True),
        card("f_dumb", f"Women's employment rate, {WLAB[FIRST]} and {WLAB[LAST]}, urban and rural"),
        card("f_edu", f"Women's employment rate by education, {WLAB[FIRST]} and {WLAB[LAST]}"),
        card("f_age", "Women's employment rate by age and survey round", wide=True),
    ]),
    ("Change across time", f"How the other indicators moved between {WLAB[FIRST]} and {WLAB[LAST]}", [
        card("f_sm", f"Women and men, {WLAB[FIRST]} to {WLAB[LAST]}", wide=True),
        card("f_then", f"Then and now: {WLAB[FIRST]} against {WLAB[LAST]}"),
        card("f_chg", "Change for women in Pakistan, ten indicators"),
    ]),
    ("Type of work", "What kind of work women do", [
        card("f_jobs", "Employed women by type of work"),
        f'<div class="card"><div class="ct">Of every 100 employed women, {WLAB[LAST]}</div><div class="cs">Each square is one in 100 employed women, '
        f'coloured by type of work.</div><div class="waffle">{WAFFLE}<div class="wleg">{WAFFLE_LEG}</div></div></div>',
        card("f_ind", "Women's share of each industry's workers: change"),
        card("f_dun", "Industry segregation between women and men"),
    ]),
    ("Public sector", "Women in public employment", [
        card("f_pubsm", "Women's share of public-sector employees, by province", wide=True),
        card("f_tier", "Where public employees work, by level of government"),
        card("f_pyr", f"Education of public-sector employees, {WLAB[LAST]}"),
        card("f_prem", "Public-sector pay premium, women and men", wide=True),
    ]),
    ("Pay", "What paid employees earn", [
        card("f_box", "Monthly earnings by sex and sector"),
        card("f_gap", "Raw gender pay gap, private and public sector"),
        card("f_adj", "Adjusted gender pay gap, private and public sector"),
        card("f_oax", "Decomposing the gender pay gap, 2020-21"),
    ]),
]
body = "".join(f'<section><h2>{h}</h2><div class="sub">{s}</div><div class="grid2">{"".join(cards)}</div></section>' for h, s, cards in SECTIONS)
figs_json = json.dumps({k: json.loads(f.to_json()) for k, f in FIGS.items()}, cls=PlotlyJSONEncoder, separators=(",", ":"))

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Women and work in Pakistan, 2001-02 to 2024-25</title>
<meta name="description" content="Long-run trends in women's employment, type of work, public-sector jobs and pay in Pakistan, Labour Force Survey 2001-02 to 2024-25.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@4.1.1/plotly.min.js"></script>
<style>
:root { --ink:#14325C; --ink2:#2E4D78; --page:#F4F6FA; --card:#FFFFFF; --line:#DCE3EE; --grid:#E6EBF2; --accent:#0E3D7E;
        --font:'Source Sans 3','Segoe UI',Arial,sans-serif; }
* { box-sizing:border-box; }
body { margin:0; background:var(--page); font-family:var(--font); color:var(--ink); }
a { color:var(--accent); }
.top { position:sticky; top:0; z-index:20; background:var(--card); border-bottom:1px solid var(--line);
       display:flex; align-items:center; justify-content:space-between; gap:16px; padding:10px 28px; flex-wrap:wrap; }
.brand { display:flex; align-items:center; gap:12px; }
.logo { width:30px; height:30px; border-radius:8px; background:linear-gradient(135deg,#257de0 0 50%,#b5179e 50% 100%); }
.tt { font-size:19px; font-weight:600; } .ts { font-size:13px; color:var(--ink2); }
.tabs { display:flex; gap:4px; background:#EDF1F7; border-radius:10px; padding:4px; }
.tabs a { text-decoration:none; color:var(--ink); font-size:14px; padding:7px 14px; border-radius:7px; }
.tabs a.on { background:var(--card); box-shadow:0 1px 3px rgba(20,50,92,.15); font-weight:600; }
main { max-width:1500px; margin:0 auto; padding:18px 28px 10px; }
.hero { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:14px; }
.stat { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; border-top:4px solid var(--c); }
.stat .k { font-size:13px; font-weight:600; text-transform:uppercase; letter-spacing:.04em; }
.stat .row { display:flex; align-items:center; justify-content:space-between; gap:8px; margin:4px 0 2px; }
.stat .v { font-size:32px; font-weight:700; line-height:1.15; }
.stat .d { font-size:14px; line-height:1.4; }
section h2 { font-size:22px; margin:30px 0 0; } section .sub { font-size:14.5px; margin:2px 0 0; }
.grid2 { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; margin-top:12px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px 8px; min-width:0; }
.wide { grid-column:1 / -1; }
.ct { font-size:17px; font-weight:400; } .cs { font-size:13.5px; color:var(--ink2); margin-top:2px; line-height:1.45; }
.waffle { display:flex; gap:22px; align-items:center; flex-wrap:wrap; padding:16px 4px 10px; }
.waffle svg { max-width:100%; height:auto; }
.wleg { display:flex; flex-direction:column; gap:7px; font-size:14px; }
.wl { display:flex; align-items:center; gap:8px; } .wl b { min-width:22px; text-align:right; font-size:16px; }
.sq { width:16px; height:16px; border-radius:4px; border:1px solid; display:inline-block; }
.notes { font-size:13.5px; line-height:1.55; margin-top:16px; }
.notes h3 { font-size:15px; margin:0 0 4px; }
footer { max-width:1500px; margin:0 auto; padding:6px 28px 26px; font-size:13px; }
@media (max-width:1150px) { .hero { grid-template-columns:repeat(2,minmax(0,1fr)); } .grid2 { grid-template-columns:1fr; } }
@media (max-width:640px) { .hero { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header class="top">
  <div class="brand"><div class="logo"></div>
    <div><div class="tt">Women and work in Pakistan, 2001-02 to 2024-25</div>
      <div class="ts">Labour Force Survey, 13 rounds · pooled and harmonised · women and men aged 15-64</div></div></div>
  <nav class="tabs"><a href="index.html">Districts, 2020-21</a><a class="on" href="trends.html">Trends, 2001-02 to 2024-25</a></nav>
</header>
<main>
  <section class="hero">__TILES__</section>
  __BODY__
  <div class="card notes">
    <h3>About the data</h3>
    Pakistan Bureau of Statistics, Labour Force Survey: 13 rounds from 2001-02 to 2024-25, harmonised into one dataset; estimates are
    weighted with the survey weights (author's calculations). The pooled data have no rounds between 2014-15 and 2017-18 or between 2020-21 and 2024-25,
    and districts are representative only in 2020-21, so this page reports Pakistan, provinces and urban/rural areas. Employment rate: employed women
    as a share of women aged 15-64. Unpaid family workers: contributing family workers. Earnings: monthly earnings of paid employees at
    constant prices. Adjusted pay gaps and premiums come from weighted regressions of log earnings on sex or sector, education, age,
    urban/rural and province, with standard errors clustered by primary sampling unit; the decomposition is a pooled Oaxaca-Blinder
    decomposition in log points. 2024-25 earnings are left out of the pay charts pending checks: reported values in that round are
    heavily rounded (several medians are exact round numbers) and the gender gap shifts abruptly. Charts can be downloaded as editable
    SVG from the camera icon. Code and method:
    <a href="https://github.com/danyalkhattak-git/pakistan-district-explorer">github.com/danyalkhattak-git/pakistan-district-explorer</a>.
  </div>
</main>
<footer>Danyal Khattak · Data: Pakistan Bureau of Statistics, Labour Force Survey 2001-02 to 2024-25</footer>
<script>
"use strict";
const FIGS = __FIGS__;
const CFG = {displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "zoom2d", "pan2d", "autoScale2d", "zoomIn2d", "zoomOut2d"],
             toImageButtonOptions: {format: "svg", filename: "pakistan_women_work_trends"}};
for (const [id, f] of Object.entries(FIGS)) {
  Plotly.newPlot(id, {data: f.data, layout: f.layout, frames: f.frames || [], config: Object.assign({}, CFG, {toImageButtonOptions: {format: "svg", filename: id}})});
}
</script>
</body>
</html>
"""
html = PAGE.replace("__TILES__", TILE_HTML).replace("__BODY__", body).replace("__FIGS__", figs_json)
(HERE / "trends.html").write_text(html, encoding="utf-8")
print(f"Saved trends.html ({len(html) / 1e3:.0f} KB, {len(FIGS)} charts)")
for k, t in TXT.items():
    print(f"  {k}: {t}")
