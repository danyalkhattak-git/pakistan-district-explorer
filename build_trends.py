"""
Build trends.html, the long-run trends dashboard (2001-02 to 2024-25).

    pip install pandas numpy plotly
    python build_trends.py

Reads lfs_trends.csv: weighted indicators by survey round, province, urban/rural and sex, computed from the
pooled and harmonised Labour Force Survey (13 rounds). Every chart and every number quoted in the page text
is computed here from that table.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.utils import PlotlyJSONEncoder

HERE = Path(__file__).resolve().parent
T = pd.read_csv(HERE / "lfs_trends.csv", dtype={"area": str}).fillna({"cat": ""})
LC = pd.read_csv(HERE / "lfs_lifecourse.csv", dtype={"area": str, "age": str})   # life course: by age group and birth cohort
AGE10 = ["15-24", "25-34", "35-44", "45-54", "55-64"]

# ---------------------------------------------------------------------------------------------------------------
# style: same tokens as the district page; palettes checked with the dataviz palette validator
# ---------------------------------------------------------------------------------------------------------------
INK, INK2, GRID, AXIS = "#14325C", "#2E4D78", "#E6EBF2", "#B9C4D6"
FONT = "'Source Sans 3', 'Segoe UI', Arial, sans-serif"   # quoted: an unquoted name with a digit is invalid CSS
WOMEN, MEN = "#6a4ce2", "#d28e05"
PROV = {0: "Pakistan", 2: "Punjab", 3: "Sindh", 1: "Khyber Pakhtunkhwa", 4: "Balochistan"}
PCOL = {"Pakistan": INK, "Punjab": "#2f6fd0", "Sindh": "#e9692c", "Khyber Pakhtunkhwa": "#00a383", "Balochistan": "#a3168f"}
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


MIN_N = 50                               # estimates from fewer sample cases are left out
SEL = {"prov": 0, "area": "all"}          # the province and area the page is showing


def get(ind, sex=None, prov=None, area=None, cat=None, skip=()):
    prov = SEL["prov"] if prov is None else prov
    area = SEL["area"] if area is None else area
    s = T[(T["indicator"] == ind) & (T["prov"] == prov) & (T["area"] == area)]
    if sex is not None:
        s = s[s["sex"] == sex]
    if cat is not None:
        s = s[s["cat"] == cat]
    s = s[~s["wave"].isin(skip)].sort_values("year").copy()
    s.loc[s["n"].notna() & (s["n"] < MIN_N), ["value", "lo", "hi"]] = np.nan
    return s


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
        if legend.get("y", 0) > 1 and "yanchor" not in legend:
            legend = {**legend, "y": 1.02, "yanchor": "bottom"}
            fig.update_layout(margin=dict(t=max(t, 48)))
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



def pad(x, f):
    """bar value label with an en-space gap on the side away from the bar"""
    if not np.isfinite(x):
        return ""
    t = format(x, f)
    return t + "\u2002" if x < 0 else "\u2002" + t


def build_view():
    """every chart, caption and tile for the province and area in SEL"""
    FIGS, TXT = {}, {}
    first_of = lambda s: s["value"].dropna().iloc[0] if s["value"].notna().any() else np.nan
    last_of = lambda s: s["value"].dropna().iloc[-1] if s["value"].notna().any() else np.nan
    SELNAME = {"all": "", "1": "urban ", "0": "rural "}[SEL["area"]] + PROV[SEL["prov"]]
    AREA_TXT = {"all": "", "1": " (urban areas)", "0": " (rural areas)"}[SEL["area"]]
    # ---------------------------------------------------------------------------------------------------------------
    # headline tiles
    # ---------------------------------------------------------------------------------------------------------------
    def spark(s, color, w=150, h=38):
        s = s.dropna(subset=["value"])
        if len(s) < 2:
            return ""
        x, y = s["year"].to_numpy(float), s["value"].to_numpy(float)
        xs = 4 + (x - x.min()) / (x.max() - x.min()) * (w - 8)
        ys = h - 4 - (y - y.min()) / ((y.max() - y.min()) or 1) * (h - 8)
        pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys))
        return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" aria-hidden="true"><polyline points="{pts}" fill="none" '
                f'stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/><circle cx="{xs[0]:.1f}" cy="{ys[0]:.1f}" r="3.2" '
                f'fill="#fff" stroke="{darker(color)}" stroke-width="1.6"/><circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3.6" '
                f'fill="{color}" stroke="{darker(color)}" stroke-width="1.6"/></svg>')


    epr_w, epr_m = get("epr", "Women"), get("epr", "Men")
    fpub, cfw, dun, ba = get("fem_pub", "All"), get("cfw", "Women"), get("duncan", "All", area="all"), get("ba_pop", "Women")
    pk_cfw = cfw.loc[cfw["value"].idxmax()] if cfw["value"].notna().any() else cfw.iloc[-1]
    TILES = [
        ("Women in work", epr_w, "#2f6fd0", "%", f"of women aged 15-64 were employed in {WLAB[LAST]}, against {first_of(epr_w):.1f}% in "
         f"{WLAB[FIRST]}. Men: {last_of(epr_m):.1f}%."),
        ("Public-sector jobs", fpub, "#a3168f", "%", f"of public-sector employees are women, against {first_of(fpub):.1f}% in {WLAB[FIRST]}."),
        ("Unpaid family work", cfw, "#a85d00", "%", f"of employed women are unpaid family workers; the peak was {pk_cfw['value']:.1f}% in "
         f"{WLAB[pk_cfw['wave']]}."),
        ("Industry segregation", dun, "#6a4ce2", "", f"Duncan index (0 = women and men work in the same industries, 100 = fully separated); "
         f"{first_of(dun):.1f} in {WLAB[FIRST]}."),
        ("Women graduates", ba, "#00a383", "%", f"of women aged 15-64 hold a bachelor's degree or higher, against {first_of(ba):.1f}% in "
         f"{WLAB[FIRST]}."),
    ]
    TILE_HTML = "".join(
        f'<div class="stat" style="--c:{c}"><div class="k">{k}</div><div class="row"><div class="v">{last_of(s):.1f}{u}</div>'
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
        op = 1.0 if (SEL["prov"] in (0, p) or p == 0) else 0.25
        fig.add_trace(go.Scatter(x=s["year"], y=s["value"], name=PSHORT[name], mode="lines+markers", opacity=op,
                                 line=dict(color=c, width=2 if p == 0 else 2.6, dash="dot" if p == 0 else "solid"),
                                 marker=dict(size=7 if p else 6, color=c, symbol=PSYM[name], line=dict(color=darker(c, 0.5), width=1.2)),
                                 customdata=s["wave"].map(WLAB), hovertemplate=f"{PSHORT[name]}, %{{customdata}}: %{{y:.1f}}%<extra></extra>"))
        s = s.dropna(subset=["value"])
        if len(s):
            labs.append((s["year"].iloc[-1], s["value"].iloc[-1], f"{PSHORT[name]} {s['value'].iloc[-1]:.0f}%", c if op == 1 else "#AEB9CB"))
    style(fig, 420, r=120)
    wave_axis(fig)
    ytop = max(r[1] for r in labs + [(0, max(get("epr", "Women", prov=p)["value"].max() for p in [0, 1, 2, 3, 4]))]) * 1.12
    fig.update_yaxes(ticksuffix="%", range=[0, ytop], title_text="Women employed, % of women 15-64")
    end_labels(fig, labs, (420 - 14 - 46) / ytop, gap=23)
    for a_, b_ in ((2015.4, 2017.6), (2021.4, 2024.6)):
        fig.add_vrect(x0=a_, x1=b_, fillcolor="#EEF2F8", line_width=0, layer="below")
        fig.add_annotation(x=(a_ + b_) / 2, y=1, yref="paper", text="no round<br>in the data", showarrow=False, yanchor="top", name="mhide",
                           font=dict(size=11.5, color=INK2))
    FIGS["f_epr"] = fig
    last = {PROV[p]: v("epr", LAST, sex="Women", prov=p) for p in [1, 2, 3, 4]}
    last = {k_: x_ for k_, x_ in last.items() if np.isfinite(x_)}
    try:
        TXT["f_epr"] = (f"{SELNAME[0].upper() + SELNAME[1:]}: {first_of(epr_w):.1f}% in {WLAB[FIRST]}, {last_of(epr_w):.1f}% in {WLAB[LAST]}. "
                        f"In {WLAB[LAST]} the provincial rate{AREA_TXT} ranged from "
                        f"{min(last.values()):.1f}% in {min(last, key=last.get)} to {max(last.values()):.1f}% in {max(last, key=last.get)}.")
    except Exception:
        TXT["f_epr"] = "Too few survey cases to describe this selection."

    # dumbbell: first vs latest round; rural and urban in separate panels, provinces in their own colours,
    # hollow dot = first round, solid dot = latest round
    C0, C1 = "#9dc8f7", "#1757ac"          # first and latest round (used by the education chart)
    PORD = [0, 2, 3, 1, 4]
    pcol = lambda p_: INK if p_ == 0 else PCOL[PROV[p_]]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.13, subplot_titles=["Rural areas", "Urban areas"])
    rows = []
    for k, (a_, al) in enumerate((("0", "rural"), ("1", "urban")), start=1):
        for p_ in PORD:
            x0, x1 = v("epr", FIRST, sex="Women", prov=p_, area=a_), v("epr", LAST, sex="Women", prov=p_, area=a_)
            on = SEL["prov"] in (0, p_) and SEL["area"] in ("all", a_)
            c = pcol(p_)
            nm = PSHORT[PROV[p_]]
            if not (np.isfinite(x0) and np.isfinite(x1)):
                continue
            rows.append((f"{nm}, {al}", x0, x1, on))
            fig.add_trace(go.Scatter(x=[x0, x1], y=[nm, nm], mode="lines+markers", showlegend=False, opacity=1 if on else 0.22,
                                     line=dict(color=rgba(c, 0.42), width=4),
                                     marker=dict(size=[13, 14], color=["#fff", c], line=dict(color=[c, darker(c, 0.6)], width=[2.4, 1.4])),
                                     customdata=[WLAB[FIRST], WLAB[LAST]],
                                     hovertemplate=f"{nm}, {al}<br>%{{customdata}}: %{{x:.1f}}%<extra></extra>"), row=k, col=1)
            fig.add_annotation(x=1, xref="paper", y=nm, yref="y" if k == 1 else "y2", text=f"{x1:.0f}% ({x1 - x0:+.0f})", showarrow=False,
                               xanchor="left", xshift=10, font=dict(size=12.5, color=INK if on else "#9AA8BE"))
    for nm_, sym in ((WLAB[FIRST], dict(color="#fff", line=dict(color=INK, width=2.4))), (WLAB[LAST], dict(color=INK, line=dict(color=INK, width=1.4)))):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=nm_, marker=dict(size=13, **sym), hoverinfo="skip"), row=1, col=1)
    fig.add_annotation(x=1, xref="paper", y=1.0, yref="paper", text=f"<b>{WLAB[LAST]}</b><br>(change)", showarrow=False, xanchor="left",
                       yanchor="bottom", xshift=10, yshift=4, font=dict(size=12, color=INK), align="left")
    style(fig, 540, l=100, r=95, t=64, legend=dict(orientation="h", xref="container", yref="container", x=0, y=0.995, yanchor="top"))
    for an in fig.layout.annotations[:2]:
        an.update(x=0, xanchor="left", font=dict(size=14, color=INK))
    for k in (1, 2):
        fig.update_yaxes(categoryorder="array", categoryarray=[PSHORT[PROV[p_]] for p_ in PORD][::-1], showgrid=False, row=k, col=1)
    hi_ = max([r[2] for r in rows] + [r[1] for r in rows] + [10])
    fig.update_xaxes(ticksuffix="%", range=[0, hi_ * 1.08 + 2], showticklabels=True)
    fig.update_xaxes(title_text="Women employed, % of women 15-64", row=2, col=1)
    FIGS["f_dumb"] = fig
    ch = sorted([r for r in rows if r[3]] or rows, key=lambda r: r[2] - r[1])
    try:
        TXT["f_dumb"] = (f"Hollow dot: {WLAB[FIRST]}; solid dot: {WLAB[LAST]}; labels show the {WLAB[LAST]} rate and the change in points. The largest rise was in "
                         f"{ch[-1][0]} ({ch[-1][2] - ch[-1][1]:+.0f}), the smallest in {ch[0][0]} ({ch[0][2] - ch[0][1]:+.0f}).")
    except Exception:
        TXT["f_dumb"] = "Too few survey cases to describe this selection."

    # heatmap: age x round
    ages = ["15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64"]
    s = get("epr_age", "Women")
    z = s.pivot_table(index="cat", columns="wave", values="value").reindex(index=ages, columns=list(W["wave"]))
    fig = go.Figure(go.Heatmap(z=z.values, x=[w.replace("_", "-") for w in z.columns], y=ages, colorscale=SEQ, zmin=0, texttemplate="%{z:.0f}",
                               textfont=dict(size=12.5), xgap=2, ygap=2, colorbar=dict(thickness=10, len=0.8, ticksuffix="%", outlinewidth=0,
                               tickfont=dict(color=INK, size=12.5)), customdata=[[WLAB[w] for w in z.columns]] * len(ages),
                               hovertemplate="Age %{y}, %{customdata}: %{z:.1f}%<extra></extra>"))
    style(fig, 420, l=60, b=60)
    fig.update_xaxes(type="category", showgrid=False, showline=False, tickangle=0, title_text="Survey round (01-02 = 2001-02)")
    fig.update_yaxes(showgrid=False, showline=False, title_text="Age group", autorange="reversed")
    FIGS["f_age"] = fig
    pk = z[LAST].idxmax()
    try:
        TXT["f_age"] = (f"Women employed (%) by age group and survey round. In {WLAB[LAST]} the rate peaked at {pk} ({z.loc[pk, LAST]:.0f}%); "
                        f"in {WLAB[FIRST]} it peaked at {z[FIRST].idxmax()} ({z[FIRST].max():.0f}%).")
    except Exception:
        TXT["f_age"] = "Too few survey cases to describe this selection."

    # grouped bars: education, first vs latest round
    fig = go.Figure()
    ev = {}
    for w, c in ((FIRST, C0), (LAST, C1)):
        ev[w] = [v("epr_edu", w, sex="Women", cat=e) for e in EDU]
        fig.add_trace(go.Bar(y=EDU, x=ev[w], orientation="h", name=WLAB[w], marker=dict(color=c, line=dict(color=darker(c, 0.6), width=1)),
                             text=[pad(x, ".0f") + ("%" if np.isfinite(x) else "") for x in ev[w]], textposition="outside", textfont=dict(size=12.5, color=INK), cliponaxis=False,
                             hovertemplate=f"%{{y}}, {WLAB[w]}: %{{x:.1f}}%<extra></extra>"))
    style(fig, 470, l=150, r=40, legend=dict(orientation="h", x=0, y=1.08, traceorder="normal"), barmode="group", bargap=0.28, bargroupgap=0.06)
    fig.update_yaxes(categoryorder="array", categoryarray=EDU[::-1], showgrid=False)
    fig.update_xaxes(ticksuffix="%", rangemode="tozero", title_text="Women employed, % of women 15-64 with that education")
    FIGS["f_edu"] = fig
    fell = [e.lower() for e, a, b in zip(EDU, ev[FIRST], ev[LAST]) if b < a]
    mid = min(ev[LAST][1:5])
    ushape = ev[LAST][0] > mid and ev[LAST][-1] > mid
    try:
        TXT["f_edu"] = (f"The rate rose for {len(EDU) - len(fell)} of {len(EDU)} education levels" + (f" and fell for {', '.join(fell)}" if fell else "")
                        + (f". In {WLAB[LAST]} it is highest at the two ends, no formal education ({ev[LAST][0]:.0f}%) and postgraduate "
                           f"({ev[LAST][-1]:.0f}%), and lowest in between." if ushape else "."))
    except Exception:
        TXT["f_edu"] = "Too few survey cases to describe this selection."

    # ---------------------------------------------------------------------------------------------------------------
    # 2. change across time
    # ---------------------------------------------------------------------------------------------------------------
    # small multiples: women and men over time, eight indicators
    SM = [("epr", "Employment rate"), ("paid", "Paid employees"), ("cfw", "Unpaid family<br>workers"), ("agri", "Work in<br>agriculture"),
          ("prof", "Professional &<br>technical jobs"), ("pub_nonag", "Public sector,<br>non-farm jobs"), ("ba_pop", "Bachelor's degree<br>or higher"),
          ("pub_eduhealth", "Education & health,<br>public jobs")]
    fig = make_subplots(rows=2, cols=4, subplot_titles=[t for _, t in SM], horizontal_spacing=0.09, vertical_spacing=0.25)
    for k, (ind, _) in enumerate(SM):
        r, c = k // 4 + 1, k % 4 + 1
        ends, top = {}, 1.0
        for sx, col in (("Women", WOMEN), ("Men", MEN)):
            s = get(ind, sx)
            fig.add_trace(go.Scatter(x=s["year"], y=s["value"], mode="lines+markers", name=sx, legendgroup=sx, showlegend=k == 0,
                                     line=dict(color=col, width=2.4), marker=dict(size=5, color=col, line=dict(color=darker(col, 0.5), width=1)),
                                     customdata=s["wave"].map(WLAB), hovertemplate=f"{sx}, %{{customdata}}: %{{y:.1f}}%<extra></extra>"), row=r, col=c)
            s = s.dropna(subset=["value"])
            if len(s):
                ends[sx] = (s["year"].iloc[-1], s["value"].iloc[-1], col)
                top = max(top, s["value"].max())
        shift = {"Women": 0, "Men": 0}
        if len(ends) == 2:
            px = abs(ends["Women"][1] - ends["Men"][1]) / (top * 1.08) * 165        # vertical distance in pixels (panels are 165-190px high)
            if px < 22:
                hi_ = "Women" if ends["Women"][1] >= ends["Men"][1] else "Men"
                shift[hi_], shift["Men" if hi_ == "Women" else "Women"] = (22 - px) / 2, -(22 - px) / 2
        for sx, (x_, y_, col) in ends.items():
            fig.add_annotation(x=x_, y=y_, text=f"{y_:.0f}", showarrow=False, xanchor="left", xshift=6, yshift=shift[sx],
                               font=dict(size=12.5, color=darker(col, 0.8)), row=r, col=c)
    style(fig, 680, t=110, r=24, legend=dict(orientation="h", x=0, y=1.13, yanchor="bottom"))
    fig.update_xaxes(tickvals=[2002, 2025], ticktext=["2001-02", "2024-25"], range=[1997.5, 2028.5], showgrid=False, tickfont=dict(size=12, color=INK))
    fig.update_yaxes(rangemode="tozero", ticksuffix="%", nticks=5)
    for a in fig.layout.annotations[:len(SM)]:
        a.font = dict(size=14, color=INK)
    FIGS["f_sm"] = fig
    chg = [(t, get(i, "Women")["value"].iloc[0], get(i, "Women")["value"].iloc[-1]) for i, t in SM]
    pw0, pw1 = get("paid", "Women")["value"].iloc[[0, -1]]
    pm0, pm1 = get("paid", "Men")["value"].iloc[[0, -1]]
    try:
        TXT["f_sm"] = (f"Percent. Employment rate and degree: % of people aged 15-64; paid, unpaid, agriculture and professional: % of the employed. "
                       f"Paid employees fell from {pw0:.0f}% to {pw1:.0f}% of employed women while rising from {pm0:.0f}% to {pm1:.0f}% of employed men.")
    except Exception:
        TXT["f_sm"] = "Too few survey cases to describe this selection."

    # the ten indicators compared below
    THEN = [("epr", "Women", "Women's employment rate"), ("epr", "Men", "Men's employment rate"),
            ("paid", "Women", "Paid employees, % of employed women"), ("cfw", "Women", "Unpaid family workers, % of employed women"),
            ("agri", "Women", "Agriculture, % of employed women"), ("prof", "Women", "Professional and technical jobs, % of employed women"),
            ("pub_nonag", "Women", "Public sector, % of women's non-farm jobs"), ("ba_pop", "Women", "Women with a bachelor's degree or higher"),
            ("fem_pub", "All", "Women's share of public-sector employees"), ("fem_emp", "All", "Women's share of all employment")]
    # change in points, Pakistan, the same ten indicators
    SHORT = {"Women's employment rate": "Women's employment rate", "Men's employment rate": "Men's employment rate",
             "Paid employees, % of employed women": "Paid employees (women)", "Unpaid family workers, % of employed women": "Unpaid family workers (women)",
             "Agriculture, % of employed women": "Work in agriculture (women)", "Professional and technical jobs, % of employed women": "Professional & technical (women)",
             "Public sector, % of women's non-farm jobs": "Public sector, non-farm (women)", "Women with a bachelor's degree or higher": "Bachelor's degree+ (women)",
             "Women's share of public-sector employees": "Women's share of public jobs", "Women's share of all employment": "Women's share of all jobs"}
    THEME = {"Employment": "#1f5fa6", "Type of work": "#c4700f", "Public sector": "#954097", "Education": "#1f8a5b"}
    TH_OF = {"Women's employment rate": "Employment", "Men's employment rate": "Employment", "Women's share of all jobs": "Employment",
             "Paid employees (women)": "Type of work", "Unpaid family workers (women)": "Type of work", "Work in agriculture (women)": "Type of work",
             "Professional & technical (women)": "Type of work", "Public sector, non-farm (women)": "Public sector",
             "Women's share of public jobs": "Public sector", "Bachelor's degree+ (women)": "Education"}
    rows = [(SHORT[lab], v(ind, FIRST, sex=sx), v(ind, LAST, sex=sx)) for ind, sx, lab in THEN]
    rows = sorted([r for r in rows if np.isfinite(r[1]) and np.isfinite(r[2])], key=lambda r: r[2] - r[1])
    fig = go.Figure()
    for th, col in THEME.items():
        rr = [r for r in rows if TH_OF[r[0]] == th]
        if not rr:
            continue
        fig.add_trace(go.Bar(y=[r[0] for r in rr], x=[r[2] - r[1] for r in rr], orientation="h", name=th,
                             marker=dict(color=col, line=dict(color=darker(col, 0.7), width=1), cornerradius=3),
                             text=[pad(r[2] - r[1], "+.1f") for r in rr], textposition="outside", textfont=dict(size=12.5, color=INK), cliponaxis=False,
                             customdata=[[r[1], r[2]] for r in rr],
                             hovertemplate=f"%{{y}}<br>{WLAB[FIRST]}: %{{customdata[0]:.1f}}% · {WLAB[LAST]}: %{{customdata[1]:.1f}}%<extra></extra>"))
    style(fig, 540, l=210, r=40, t=50, legend=dict(orientation="h", xref="container", yref="container", x=0, y=0.995, yanchor="top", traceorder="normal"))
    dmin, dmax = min([r[2] - r[1] for r in rows] + [0]), max([r[2] - r[1] for r in rows] + [0])
    sp = dmax - dmin or 1
    fig.update_xaxes(range=[dmin - (0.22 * sp + 1 if dmin < 0 else 0.03 * sp), dmax + 0.22 * sp + 1], zeroline=True, zerolinecolor=INK, zerolinewidth=1.2,
                     title_text=f"Change in points, {WLAB[FIRST]} to {WLAB[LAST]}")
    fig.update_yaxes(showgrid=False, categoryorder="array", categoryarray=[r[0] for r in rows])
    FIGS["f_chg"] = fig
    try:
        TXT["f_chg"] = (f"{SELNAME[0].upper() + SELNAME[1:]}. Bars to the right rose, to the left fell; colours group the indicators by theme. "
                        f"Largest rise: {rows[-1][0].lower()} ({rows[-1][1]:.1f}% → {rows[-1][2]:.1f}%); "
                        f"largest fall: {rows[0][0].lower()} ({rows[0][1]:.1f}% → {rows[0][2]:.1f}%).")
    except Exception:
        TXT["f_chg"] = "Too few survey cases to describe this selection."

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
    fig.update_xaxes(range=[1999.6, 2025.6])
    fig.update_yaxes(range=[0, 100], ticksuffix="%", title_text="Share of employed")
    n = len(JOBS)
    fig.update_layout(height=470, margin=dict(b=130, t=44), updatemenus=[dict(type="buttons", direction="left", x=1, xanchor="right", y=1.16, yanchor="top",
        showactive=True, bgcolor="#fff", bordercolor=AXIS, font=dict(color=INK, size=13), active=0,
        buttons=[dict(label="Women", method="update", args=[{"visible": [True] * n + [False] * n}]),
                 dict(label="Men", method="update", args=[{"visible": [False] * n + [True] * n}])])])
    FIGS["f_jobs"] = fig
    ff, fl = v("job", FIRST, sex="Women", cat="Family worker, farm"), v("job", LAST, sex="Women", cat="Family worker, farm")
    try:
        TXT["f_jobs"] = (f"Unpaid family work on farms was {ff:.1f}% of women's employment in {WLAB[FIRST]} and {fl:.1f}% in {WLAB[LAST]}. "
                         "Use the buttons to compare with men.")
    except Exception:
        TXT["f_jobs"] = "Too few survey cases to describe this selection."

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
                           text=[pad(r[3], "+.1f") for r in rows], textposition="outside", textfont=dict(size=12.5, color=INK), cliponaxis=False,
                           customdata=[[r[1], r[2]] for r in rows],
                           hovertemplate="%{y}<br>Women's share: %{customdata[0]:.1f}% → %{customdata[1]:.1f}%<br>Change: %{x:+.1f} points<extra></extra>"))
    style(fig, 440, l=200, r=50)
    dmin, dmax = min([r[3] for r in rows] + [0]), max([r[3] for r in rows] + [0])
    sp = dmax - dmin or 1
    fig.update_xaxes(title_text=f"Change in women's share of the industry's workers, {WLAB[FIRST]} to {WLAB[LAST]} (points)", zeroline=True,
                     zerolinecolor=INK, zerolinewidth=1.2, range=[dmin - (0.14 * sp + 0.5 if dmin < 0 else 0.03 * sp), dmax + 0.14 * sp + 0.5])
    fig.update_yaxes(showgrid=False)
    FIGS["f_ind"] = fig
    try:
        TXT["f_ind"] = (f"Blue = women's share rose, red = fell. Largest rise: {rows[-1][0].lower()} ({rows[-1][1]:.0f}% → {rows[-1][2]:.0f}%); "
                        f"largest fall: {rows[0][0].lower()} ({rows[0][1]:.0f}% → {rows[0][2]:.0f}%). Hover for levels.")
    except Exception:
        TXT["f_ind"] = "Too few survey cases to describe this selection."

    # area: segregation index
    fig = go.Figure()
    for a, al, c, d in (("1", "Urban", "#257de0", "dash"), ("0", "Rural", "#a85d00", "dot")):
        s = get("duncan", "All", area=a)
        fig.add_trace(go.Scatter(x=s["year"], y=s["value"], name=al, mode="lines+markers", line=dict(color=c, width=2, dash=d),
                                 marker=dict(size=6, color=c, line=dict(color=darker(c, 0.5), width=1)),
                                 customdata=s["wave"].map(WLAB), hovertemplate=f"{al}, %{{customdata}}: %{{y:.1f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=dun["year"], y=dun["value"], name=PSHORT[PROV[SEL["prov"]]], mode="lines+markers", fill="tozeroy", fillcolor=rgba("#6a4ce2", 0.14),
                             line=dict(color="#6a4ce2", width=2.8), marker=dict(size=8, color="#6a4ce2", line=dict(color=darker("#6a4ce2", 0.5), width=1.3)),
                             customdata=dun["wave"].map(WLAB), hovertemplate=PSHORT[PROV[SEL["prov"]]] + ", %{customdata}: %{y:.1f}<extra></extra>"))
    style(fig, 380, legend=dict(orientation="h", x=0, y=1.1))
    wave_axis(fig)
    fig.update_yaxes(range=[0, 70], title_text="Duncan index (0-100)")
    dd = dun.dropna(subset=["value"])
    for i in ((0, -1) if len(dd) else ()):
        w_, y0 = dd["wave"].iloc[i], dd["value"].iloc[i]
        others = [x_ for x_ in (v("duncan", w_, sex="All", area="1"), v("duncan", w_, sex="All", area="0")) if np.isfinite(x_)]
        room = lambda sh: min([abs(y0 * 4 + sh - o * 4) for o in others] + [99])     # pixels to the nearest other marker (about 4px per point)
        best = next((sh for sh in (16, -18, 30, -32) if room(sh) >= 15), max((16, -18, 30, -32), key=room))
        fig.add_annotation(x=dd["year"].iloc[i], y=y0, text=f"<b>{y0:.0f}</b>", showarrow=False, yshift=best, font=dict(size=14, color=INK))
    FIGS["f_dun"] = fig
    try:
        TXT["f_dun"] = ("Share of women (or men) who would have to change industry for both sexes to have the same industry mix. "
                        f"{PROV[SEL['prov']]}: {first_of(dun):.0f} in {WLAB[FIRST]}, {last_of(dun):.0f} in {WLAB[LAST]}.")
    except Exception:
        TXT["f_dun"] = "Too few survey cases to describe this selection."

    # ---------------------------------------------------------------------------------------------------------------
    # 4. public sector
    # ---------------------------------------------------------------------------------------------------------------
    order = [0, 2, 3, 1, 4]
    fig = make_subplots(rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=[PSHORT[PROV[p]] for p in order])
    nat = get("fem_pub", "All", prov=0)
    for k, p in enumerate(order, start=1):
        s = get("fem_pub", "All", prov=p)
        c = PCOL[PROV[p]] if (SEL["prov"] in (0, p)) else "#B7C2D3"
        if p:
            fig.add_trace(go.Scatter(x=nat["year"], y=nat["value"], mode="lines", line=dict(color=INK, width=1.3, dash="dot"), hoverinfo="skip",
                                     showlegend=False), row=1, col=k)
        fig.add_trace(go.Scatter(x=s["year"], y=s["value"], mode="lines+markers", fill="tozeroy", fillcolor=rgba(c, 0.13), line=dict(color=c, width=2.4),
                                 marker=dict(size=6, color=c, line=dict(color=darker(c, 0.5), width=1)), showlegend=False,
                                 customdata=s["wave"].map(WLAB), hovertemplate=f"{PSHORT[PROV[p]]}, %{{customdata}}: %{{y:.1f}}%<extra></extra>"),
                      row=1, col=k)
        s2 = s.dropna(subset=["value"])
        if len(s2):
            fig.add_annotation(x=s2["year"].iloc[-1], y=s2["value"].iloc[-1], text=f"{s2['value'].iloc[-1]:.0f}%", showarrow=False, yshift=14,
                               font=dict(size=13, color=INK), row=1, col=k, name="mhide")
    style(fig, 330, t=36)
    fig.update_xaxes(tickvals=[2002, 2025], ticktext=["2001-02", "2024-25"], range=[1996, 2028.5], showgrid=False, tickfont=dict(size=12, color=INK))
    fig.update_yaxes(range=[0, max(T[(T.indicator == "fem_pub") & (T.area == "all")]["value"]) * 1.15], ticksuffix="%")
    fig.update_yaxes(title_text="Women, % of public employees", row=1, col=1)
    for a in fig.layout.annotations[:5]:
        a.font = dict(size=14, color=INK)
    FIGS["f_pubsm"] = fig
    fl = {PROV[p]: v("fem_pub", LAST, sex="All", prov=p) for p in [1, 2, 3, 4]}
    fl = {k_: x_ for k_, x_ in fl.items() if np.isfinite(x_)}
    try:
        TXT["f_pubsm"] = (f"Dotted line = Pakistan. In {WLAB[LAST]} women held {max(fl.values()):.0f}% of public jobs in {max(fl, key=fl.get)} "
                          f"and {min(fl.values()):.0f}% in {min(fl, key=fl.get)}.")
    except Exception:
        TXT["f_pubsm"] = "Too few survey cases to describe this selection."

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
    try:
        TXT["f_tier"] = (f"Provincial governments employ {wp1:.0f}% of women in public jobs ({wp0:.0f}% in {WLAB[FIRST]}), against {mp1:.0f}% of men.")
    except Exception:
        TXT["f_tier"] = "Too few survey cases to describe this selection."

    # pyramid: education of public employees, women vs men, latest round
    fig = go.Figure()
    ew = [v("edu_pub", LAST, sex="Women", cat=e) for e in EDU]
    em = [v("edu_pub", LAST, sex="Men", cat=e) for e in EDU]
    fig.add_trace(go.Bar(y=EDU, x=[-x for x in ew], orientation="h", name="Women", marker=dict(color=WOMEN, line=dict(color=darker(WOMEN), width=1)),
                         text=[(f"{x:.0f}%\u2002" if np.isfinite(x) else "") for x in ew], textposition="outside", textfont=dict(size=12.5, color=INK), cliponaxis=False,
                         customdata=ew, hovertemplate="Women, %{y}: %{customdata:.1f}%<extra></extra>"))
    fig.add_trace(go.Bar(y=EDU, x=em, orientation="h", name="Men", marker=dict(color=MEN, line=dict(color=darker(MEN), width=1)),
                         text=[("\u2002" + f"{x:.0f}%" if np.isfinite(x) else "") for x in em], textposition="outside", textfont=dict(size=12.5, color=INK), cliponaxis=False,
                         hovertemplate="Men, %{y}: %{x:.1f}%<extra></extra>"))
    mx = max(ew + em) * 1.25
    style(fig, 380, l=150, r=30, legend=dict(orientation="h", x=0.5, xanchor="center", y=1.1), barmode="overlay", bargap=0.25)
    fig.update_xaxes(range=[-mx, mx], tickvals=[-40, -20, 0, 20, 40], ticktext=["40%", "20%", "0", "20%", "40%"], zeroline=True, zerolinecolor=INK,
                     title_text="Share of public-sector employees of each sex")
    fig.update_yaxes(showgrid=False)
    FIGS["f_pyr"] = fig
    hi_w = sum(ew[3:]) if len(ew) == 6 else np.nan
    try:
        TXT["f_pyr"] = (f"Highest education of public-sector employees, {WLAB[LAST]}. {hi_w:.0f}% of women in public jobs have intermediate "
                        f"education or more, against {sum(em[3:]):.0f}% of men.")
    except Exception:
        TXT["f_pyr"] = "Too few survey cases to describe this selection."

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
    try:
        TXT["f_prem"] = (f"How much more public employees earn than private employees with the same education, age and location (bands: 95% "
                         f"confidence). {WLAB[pw['wave'].iloc[-1]]}: women {pw['value'].iloc[-1]:.0f}%, men {pm['value'].iloc[-1]:.0f}%.")
    except Exception:
        TXT["f_prem"] = "Too few survey cases to describe this selection."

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
    try:
        TXT["f_box"] = (f"Paid employees. Boxes: 25th to 75th percentile with the median; whiskers: 10th to 90th percentile. In 2020-21 the median "
                        f"woman in a private paid job earned {mw / mm * 100:.0f}% of the median man's earnings.")
    except Exception:
        TXT["f_box"] = "Too few survey cases to describe this selection."

    # grouped columns: raw gender pay gap
    fig = go.Figure()
    for sec, c in (("Private", "#6aabf1"), ("Public", "#1757ac")):
        s = get("paygap", "All", cat=sec, skip=EARN_SKIP)
        fig.add_trace(go.Bar(x=s["year"], y=s["value"], name=f"{sec} sector", marker=dict(color=c, line=dict(color=darker(c), width=1)),
                             customdata=s["wave"].map(WLAB),
                             hovertemplate=f"{sec} sector, %{{customdata}}: women's median pay %{{y:.1f}}% below men's<extra></extra>"))
    style(fig, 380, legend=dict(orientation="h", x=0, y=1.1), barmode="group", bargap=0.18, bargroupgap=0.06)
    wave_axis(fig, ["01_02", "05_06", "09_10", "14_15", "20_21"])
    fig.update_xaxes(range=[2000.6, 2022.4])
    fig.update_yaxes(ticksuffix="%", title_text="Gap in median monthly pay, % of men's")
    FIGS["f_gap"] = fig
    gp_ = get("paygap", "All", cat="Private", skip=EARN_SKIP)
    gu_ = get("paygap", "All", cat="Public", skip=EARN_SKIP)
    try:
        TXT["f_gap"] = (f"Raw gap between women's and men's median pay. Private sector: {gp_['value'].min():.0f}% to {gp_['value'].max():.0f}% across "
                        f"rounds; public sector: {gu_['value'].min():.0f}% to {gu_['value'].max():.0f}%.")
    except Exception:
        TXT["f_gap"] = "Too few survey cases to describe this selection."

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
    try:
        TXT["f_adj"] = (f"Dots: estimated gap; lines: 95% confidence intervals. Comparable women earned {ga['value'].iloc[-1]:.0f}% less than men in "
                        f"private paid jobs in {WLAB[ga['wave'].iloc[-1]]}.")
    except Exception:
        TXT["f_adj"] = "Too few survey cases to describe this selection."

    # waterfall: Oaxaca-Blinder decomposition, 2020-21
    ow = "20_21"
    parts = ["Education", "Age", "Location", "Public sector", "Unexplained"]
    vals = [v("oaxaca", ow, sex="All", cat=c) for c in parts]
    total = v("oaxaca", ow, sex="All", cat="Total gap")
    fig = go.Figure(go.Waterfall(x=[p_.replace(" ", "<br>") for p_ in parts] + ["Total<br>gap"], y=vals + [total], measure=["relative"] * len(parts) + ["total"],
                                 text=[f"{x:+.1f}" for x in vals] + [f"{total:.1f}"], textposition="outside", textfont=dict(size=13, color=INK),
                                 increasing=dict(marker=dict(color=DOWN, line=dict(color=darker(DOWN), width=1))),
                                 decreasing=dict(marker=dict(color=UP, line=dict(color=darker(UP), width=1))),
                                 totals=dict(marker=dict(color=INK, line=dict(color="#061a33", width=1))),
                                 connector=dict(line=dict(color=AXIS, width=1.2, dash="dot")), cliponaxis=False,
                                 hovertemplate="%{y:+.1f} log points<extra></extra>"))
    style(fig, 380, t=24)
    fig.update_xaxes(showgrid=False)
    lev = np.cumsum([0] + [x for x in vals if np.isfinite(x)]).tolist() + ([total] if np.isfinite(total) else [])
    span = (max(lev) - min(lev)) or 1
    fig.update_yaxes(title_text="Log points (×100)", zeroline=True, zerolinecolor=INK, range=[min(lev) - 0.16 * span, max(lev) + 0.16 * span])
    FIGS["f_oax"] = fig
    try:
        TXT["f_oax"] = (f"Why women's average log pay is lower than men's, 2020-21: red bars widen the gap, blue bars narrow it. Differences in "
                        f"education narrow it by {abs(vals[0]):.1f} points; the unexplained part is {vals[-1]:.1f} points, larger than the total "
                        f"gap of {total:.1f}.")
    except Exception:
        TXT["f_oax"] = "Too few survey cases to describe this selection."

    # ---------------------------------------------------------------- life course
    def lc(ind, by="age", sex="Women", wave=None):
        s_ = LC[(LC["indicator"] == ind) & (LC["by"] == by) & (LC["sex"] == sex) & (LC["prov"] == SEL["prov"]) & (LC["area"] == SEL["area"])]
        if wave is not None:
            s_ = s_[s_["wave"] == wave]
        s_ = s_.copy()
        s_.loc[s_["n"] < MIN_N, ["value", "age_mean"]] = np.nan
        return s_

    def by_age(ind, wave):
        s_ = lc(ind, wave=wave).set_index("cat")["value"]
        return [s_.get(a_, np.nan) for a_ in AGE10]

    LCI = [("epr", "Employed", "% of women"), ("lit", "Literate", "% of women"), ("ba", "Bachelor's degree or higher", "% of women"),
           ("evmar", "Ever married", "% of women"), ("paid", "Paid employees", "% of employed women"),
           ("cfw", "Unpaid family workers", "% of employed women"), ("agri", "Work in agriculture", "% of employed women"),
           ("pub", "Public-sector jobs", "% of employed women")]
    MID = "12_13"
    RAMP3 = [(FIRST, "#9dc8f7", 2.2), (MID, "#338ced", 2.2), (LAST, "#0e3d7e", 3)]
    fig = make_subplots(rows=2, cols=4, subplot_titles=[f"{t}<br><span style='font-size:12.5px'>{u}</span>" for _, t, u in LCI],
                        horizontal_spacing=0.07, vertical_spacing=0.24)
    for k, (ind, t, u) in enumerate(LCI):
        r, c = k // 4 + 1, k % 4 + 1
        for w, col, lw in RAMP3:
            y = by_age(ind, w)
            fig.add_trace(go.Scatter(x=AGE10, y=y, mode="lines+markers", name=WLAB[w], legendgroup=w, showlegend=k == 0,
                                     line=dict(color=col, width=lw), marker=dict(size=7 if w == LAST else 6, color=col, line=dict(color=darker(col, 0.55), width=1)),
                                     hovertemplate=f"{t}, %{{x}}, {WLAB[w]}: %{{y:.1f}}%<extra></extra>"), row=r, col=c)
    style(fig, 700, t=118, r=20, legend=dict(orientation="h", xref="container", yref="container", x=0, y=0.995, yanchor="top"))
    fig.update_xaxes(showgrid=False, tickfont=dict(size=12, color=INK))
    fig.update_yaxes(rangemode="tozero", ticksuffix="%", nticks=5)
    for an in fig.layout.annotations[:len(LCI)]:
        an.font = dict(size=14, color=INK)
    FIGS["f_lc"] = fig
    try:
        L0, L1 = by_age("lit", FIRST), by_age("lit", LAST)
        E0, E1 = by_age("epr", FIRST), by_age("epr", LAST)
        M0, M1 = by_age("evmar", FIRST), by_age("evmar", LAST)
        TXT["f_lc"] = (f"{SELNAME[0].upper() + SELNAME[1:]}, women by age group. Literacy among women aged 15-24 went from {L0[0]:.0f}% to {L1[0]:.0f}%; "
                       f"employment at 35-44 from {E0[2]:.0f}% to {E1[2]:.0f}%; the share of women aged 15-24 who have married from {M0[0]:.0f}% "
                       f"to {M1[0]:.0f}%.")
    except Exception:
        TXT["f_lc"] = "Too few survey cases to describe this selection."

    # birth cohorts: each generation's path by age, all rounds pooled
    COH = ["1950s", "1960s", "1970s", "1980s", "1990s", "2000s"]
    CRAMP = ["#9dc8f7", "#6aabf1", "#3d8fe3", "#2370cd", "#1757ac", "#0e3d7e"]
    CIND = [("epr", "Employed"), ("lit", "Literate"), ("ba", "Bachelor's degree or higher"), ("evmar", "Ever married")]
    fig = go.Figure()
    vis, anns, cdat = [], [], {}
    for j, (ind, t) in enumerate(CIND):
        s_ = lc(ind, by="cohort_age").dropna(subset=["value", "age_mean"])
        ann_j = []
        for co, col in zip(COH, CRAMP):
            q = s_[s_["cat"] == co].sort_values("age_mean")
            if len(q) < 2:
                continue
            cdat[(ind, co)] = q
            fig.add_trace(go.Scatter(x=q["age_mean"], y=q["value"], mode="lines+markers", name=f"Born {co}", visible=j == 0, showlegend=True,
                                     line=dict(color=col, width=2.8),
                                     marker=dict(size=6, color=col, line=dict(color=darker(col, 0.55), width=1)), customdata=q["age"],
                                     hovertemplate=f"Born in the {co}, aged %{{customdata}}: %{{y:.1f}}%<extra></extra>"))
            vis.append(j)
    btn = [dict(label=t, method="update", args=[{"visible": [v_ == j for v_ in vis]}, {"yaxis.title.text": f"{t}, % of women"}])
           for j, (_, t) in enumerate(CIND)]
    style(fig, 500, t=58, r=24, b=96, legend=dict(orientation="h", xref="container", yref="container", x=0.5, xanchor="center", y=0.01, yanchor="bottom"))
    fig.update_layout(updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left", y=1.02, yanchor="bottom",
                      buttons=btn, showactive=True, active=0, pad=dict(r=6, t=0, b=0, l=0),
                      bgcolor="#fff", bordercolor="#B9C5D8", font=dict(size=12.5, color=INK))])
    fig.update_xaxes(title_text="Age", range=[14, 66], dtick=10)
    fig.update_yaxes(title_text="Employed, % of women", rangemode="tozero", ticksuffix="%")
    FIGS["f_coh"] = fig
    try:
        def at(ind, co, age):
            q = cdat.get((ind, co))
            if q is None or not (q["age_mean"].min() - 1 <= age <= q["age_mean"].max() + 1):
                return np.nan
            return float(np.interp(age, q["age_mean"], q["value"]))
        a70, a80 = at("epr", "1970s", 30), at("epr", "1980s", 30)
        TXT["f_coh"] = (f"{SELNAME[0].upper() + SELNAME[1:]}. Each line is the women born in one decade, followed by age across all 13 rounds. "
                        f"Around age 30, {a70:.0f}% of women born in the 1970s were employed, against {a80:.0f}% of those born in the 1980s. "
                        f"Use the buttons to switch the indicator.")
    except Exception:
        TXT["f_coh"] = "Too few survey cases to describe this selection."

    # change by age group, first to latest round
    Z, TX = [], []
    for ind, t, u in LCI:
        z = [b_ - a_ for a_, b_ in zip(by_age(ind, FIRST), by_age(ind, LAST))]
        Z.append(z)
        TX.append([("" if not np.isfinite(x) else ("0" if round(x) == 0 else f"{x:+.0f}")) for x in z])
    zz = np.array(Z, dtype=float)
    zmax = float(np.nanmax(np.abs(zz))) if np.isfinite(zz).any() else 1.0
    rows_lab = [t for _, t, _ in LCI]
    fig = go.Figure(go.Heatmap(z=Z, x=AGE10, y=rows_lab, text=TX, texttemplate="%{text}", textfont=dict(size=13),
                               zmid=0, zmin=-zmax, zmax=zmax, xgap=3, ygap=3,
                               colorscale=[[0, "#c7322f"], [0.25, "#f19b97"], [0.5, "#f4f6fa"], [0.75, "#8fbcef"], [1, "#1757ac"]],
                               colorbar=dict(title=dict(text="points", side="top", font=dict(size=12.5, color=INK)), thickness=12, len=0.8,
                                             tickfont=dict(size=12, color=INK), outlinewidth=0),
                               hovertemplate="%{y}, %{x}: %{z:+.1f} points<extra></extra>"))
    style(fig, 470, l=190, r=20, t=14)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=13, color=INK))
    fig.update_xaxes(showgrid=False, side="bottom", title_text="Age group")
    FIGS["f_lchg"] = fig
    try:
        flat = [(Z[i][j], rows_lab[i], AGE10[j]) for i in range(len(Z)) for j in range(len(AGE10)) if np.isfinite(Z[i][j])]
        up_, dn_ = max(flat), min(flat)
        NOUN = {"Employed": "employment", "Literate": "literacy", "Bachelor's degree or higher": "degree holding", "Ever married": "the share ever married",
                "Paid employees": "paid employment", "Unpaid family workers": "unpaid family work", "Work in agriculture": "farm work",
                "Public-sector jobs": "public-sector jobs"}
        TXT["f_lchg"] = (f"{SELNAME[0].upper() + SELNAME[1:]}, women. Blue: higher in {WLAB[LAST]} than in {WLAB[FIRST]}; red: lower. Largest rise: "
                         f"{NOUN[up_[1]]} at {up_[2]} ({up_[0]:+.0f} points); largest fall: {NOUN[dn_[1]]} at {dn_[2]} ({dn_[0]:+.0f}).")
    except Exception:
        TXT["f_lchg"] = "Too few survey cases to describe this selection."

    return {"figs": FIGS, "txt": TXT, "tiles": TILE_HTML, "waffle": WAFFLE + '<div class="wleg">' + WAFFLE_LEG + "</div>"}


# ---------------------------------------------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------------------------------------------
SCROLL = {"f_sm", "f_age", "f_pubsm", "f_lc"}


def card(fid, title, wide=False, extra=""):
    plot = f'<div class="scrollx"><div id="{fid}"></div></div>' if fid in SCROLL else f'<div id="{fid}"></div>'
    return (f'<div class="card{" wide" if wide else ""}"><div class="ct">{title}</div><div class="cs" id="cs_{fid}"></div>{extra}'
            f'{plot}</div>')


SECTIONS = [
    ("Participation", "How many women work, and who", [
        card("f_epr", "Women's employment rate by province", wide=True),
        card("f_dumb", f"Women's employment rate, {WLAB[FIRST]} and {WLAB[LAST]}, rural and urban"),
        card("f_edu", f"Women's employment rate by education, {WLAB[FIRST]} and {WLAB[LAST]}"),
    ]),
    ("Life course", f"How women's work, schooling and marriage change with age, and how the age pattern shifted from {WLAB[FIRST]} to {WLAB[LAST]}", [
        card("f_lc", f"Women across the life course: {WLAB[FIRST]}, 2012-13 and {WLAB[LAST]}", wide=True),
        card("f_coh", "Generations of women, followed as they age"),
        card("f_lchg", f"Change by age group, {WLAB[FIRST]} to {WLAB[LAST]} (points)"),
        card("f_age", "Women's employment rate by age and survey round", wide=True),
    ]),
    ("Change across time", f"How the other indicators moved between {WLAB[FIRST]} and {WLAB[LAST]}", [
        card("f_sm", f"Women and men, {WLAB[FIRST]} to {WLAB[LAST]}", wide=True),
        card("f_chg", "Change for women, ten indicators"),
        card("f_dun", "Industry segregation between women and men"),
    ]),
    ("Type of work", "What kind of work women do", [
        card("f_jobs", "Employed women by type of work"),
        f'<div class="card"><div class="ct">Of every 100 employed women, {WLAB[LAST]}</div><div class="cs">Each square is one in 100 employed women, '
        f'coloured by type of work.</div><div class="waffle" id="waffle"></div></div>',
        card("f_ind", "Women's share of each industry's workers: change", wide=True),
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
def rnd(o):
    """round numbers in a figure so the page stays small; missing values become null"""
    if isinstance(o, float):
        return None if not np.isfinite(o) else round(o, 3)
    if isinstance(o, list):
        return [rnd(x) for x in o]
    if isinstance(o, dict):
        return {k: rnd(x) for k, x in o.items()}
    return o


VIEWS = {}
for p_ in [0, 2, 3, 1, 4]:
    for a_ in ["all", "1", "0"]:
        SEL.update(prov=p_, area=a_)
        V = build_view()
        VIEWS[f"{p_}|{a_}"] = {"figs": {k: rnd(json.loads(f.to_json())) for k, f in V["figs"].items()},
                               "txt": {k: re.sub(r"\bnan%?", "n/a", t) for k, t in V["txt"].items()},
                               "tiles": re.sub(r"\bnan%?", "n/a", V["tiles"]), "waffle": V["waffle"]}
SEL.update(prov=0, area="all")
views_json = json.dumps(VIEWS, separators=(",", ":"), allow_nan=False)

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
:root { --ink:#14325C; --ink2:#2E4D78; --page:#F3F5F9; --card:#FFFFFF; --line:#E1E7F0; --grid:#E6EBF2; --accent:#0E3D7E;
        --font:'Source Sans 3','Segoe UI',Arial,sans-serif; }
* { box-sizing:border-box; }
body { margin:0; background:var(--page); font-family:var(--font); color:var(--ink); }
a { color:var(--accent); }
.top { position:sticky; top:0; z-index:20; background:var(--card); border-bottom:1px solid var(--line);
       display:flex; align-items:center; justify-content:space-between; gap:16px; padding:10px 28px; flex-wrap:wrap; }
.brand { display:flex; align-items:center; gap:12px; }
.logo { width:30px; height:30px; border-radius:8px; background:linear-gradient(135deg,#2f6fd0 0 50%,#a3168f 50% 100%); }
.tt { font-size:19px; font-weight:600; } .ts { font-size:13px; color:var(--ink2); }
.tabs { display:flex; gap:4px; background:#EDF1F7; border-radius:10px; padding:4px; }
.tabs a { text-decoration:none; color:var(--ink); font-size:14px; padding:7px 14px; border-radius:7px; }
.tabs a.on { background:var(--card); box-shadow:0 1px 3px rgba(20,50,92,.15); font-weight:600; }
main { max-width:1500px; margin:0 auto; padding:22px 28px 14px; }
.hero { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:18px; }
.stat { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px 18px 18px; border-top:4px solid var(--c);
        box-shadow:0 1px 2px rgba(16,40,80,.04); }
.stat .k { font-size:13px; font-weight:600; text-transform:uppercase; letter-spacing:.04em; }
.stat .row { display:flex; align-items:center; justify-content:space-between; gap:8px; margin:4px 0 2px; }
.stat .v { font-size:32px; font-weight:700; line-height:1.15; }
.stat .d { font-size:14px; line-height:1.4; }
section h2 { font-size:22px; font-weight:600; margin:40px 0 0; } section .sub { font-size:14.5px; margin:4px 0 0; }
.grid2 { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px; margin-top:14px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px 20px 12px; min-width:0;
        box-shadow:0 1px 2px rgba(16,40,80,.04), 0 2px 10px rgba(16,40,80,.04); }
.card .js-plotly-plot { margin-top:14px; }
.js-plotly-plot .legend .scrollbox { clip-path:none !important; }   /* Plotly sizes legend boxes a few px short; never cut the last label */
.scrollx { overflow-x:auto; } .scrollx > .js-plotly-plot { min-width:980px; }
.wide { grid-column:1 / -1; }
.ct { font-size:17.5px; font-weight:400; letter-spacing:.005em; } .cs { font-size:13.5px; color:var(--ink2); margin-top:4px; line-height:1.5; }
.controls { display:flex; align-items:center; gap:18px; flex-wrap:wrap; margin:0 0 18px; padding:12px 18px; position:sticky; top:62px; z-index:15;
            background:var(--card); border:1px solid var(--line); border-radius:14px; box-shadow:0 1px 2px rgba(16,40,80,.04); }
.ctl { display:flex; align-items:center; gap:8px; font-size:14px; font-weight:600; }
.seg { display:flex; border:1px solid #B9C5D8; border-radius:8px; overflow:hidden; }
.seg button { font-family:var(--font); font-size:14px; color:var(--ink); background:#fff; border:0; padding:7px 12px; cursor:pointer;
              border-right:1px solid #DCE3EE; display:flex; align-items:center; gap:6px; }
.seg button:last-child { border-right:0; }
.seg button.on { background:var(--ink); color:#fff; }
.sw { width:10px; height:10px; border-radius:50%; display:inline-block; }
.showing { font-size:13.5px; color:var(--ink2); }
.waffle { display:flex; gap:22px; align-items:center; flex-wrap:wrap; padding:16px 4px 10px; }
.waffle svg { max-width:100%; height:auto; }
.wleg { display:flex; flex-direction:column; gap:7px; font-size:14px; }
.wl { display:flex; align-items:center; gap:8px; } .wl b { min-width:22px; text-align:right; font-size:16px; }
.sq { width:16px; height:16px; border-radius:4px; border:1px solid; display:inline-block; }
.notes { font-size:13.5px; line-height:1.6; margin-top:28px; }
.notes h3 { font-size:15px; margin:0 0 4px; }
footer { max-width:1500px; margin:0 auto; padding:6px 28px 26px; font-size:13px; }
@media (max-width:1150px) { .hero { grid-template-columns:repeat(2,minmax(0,1fr)); } .grid2 { grid-template-columns:1fr; } }
@media (max-width:640px) { .hero { grid-template-columns:1fr; } }
@media (max-width:700px) {
  .top { position:static; padding:10px 14px; gap:10px; }
  .tt { font-size:16.5px; } .ts { font-size:12px; }
  .tabs { width:100%; } .tabs a { flex:1; text-align:center; padding:7px 6px; font-size:13.5px; }
  main { padding:12px 10px 10px; }
  .hero { gap:10px; } .stat { padding:12px 14px 14px; } .stat .v { font-size:28px; }
  .controls { gap:10px; padding:10px 12px; margin:12px 0; position:static; }
  .ctl { width:100%; flex-wrap:wrap; }
  select#ind { min-width:0; width:100%; }
  .ctl input[type=search] { flex:1; min-width:0; }
  .seg { overflow-x:auto; max-width:100%; } .seg button { white-space:nowrap; padding:7px 10px; }
  .grid-top, .grid2 { gap:12px; } .grid2 { margin-top:12px; }
  .card { padding:14px 12px 10px; border-radius:12px; }
  .ct { font-size:16px; } .cs { font-size:13px; }
  .pick select { max-width:100%; }
  .scrollx > .js-plotly-plot { min-width:0; }
  .showing { font-size:12.5px; }
}

</style>
<script data-goatcounter="https://danyalkhattak.goatcounter.com/count" async src="//gc.zgo.at/count.js"></script>
</head>
<body>
<header class="top">
  <div class="brand"><div class="logo"></div>
    <div><div class="tt">Women and work in Pakistan, 2001-02 to 2024-25</div>
      <div class="ts">Labour Force Survey, 13 rounds · pooled and harmonised · women and men aged 15-64</div></div></div>
  <nav class="tabs"><a href="./">Districts, 2020-21</a><a class="on" href="trends.html">Trends, 2001-02 to 2024-25</a></nav>
</header>
<main>
  <section class="controls">
    <div class="ctl">Province <div class="seg" id="tprov">
      <button data-p="0" class="on">Pakistan</button><button data-p="2"><span class="sw" style="background:#2f6fd0"></span>Punjab</button>
      <button data-p="3"><span class="sw" style="background:#e9692c"></span>Sindh</button>
      <button data-p="1"><span class="sw" style="background:#00a383"></span>KP</button>
      <button data-p="4"><span class="sw" style="background:#a3168f"></span>Balochistan</button></div></div>
    <div class="ctl">Area <div class="seg" id="tarea"><button data-a="all" class="on">Urban and rural</button><button data-a="1">Urban</button>
      <button data-a="0">Rural</button></div></div>
    <div class="showing" id="showing"></div>
  </section>
  <section class="hero" id="hero"></section>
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
    heavily rounded (several medians are exact round numbers) and the gender gap shifts abruptly. Life course: birth cohort = survey year
    minus age, in decades; the cohort lines pool all 13 rounds within each cohort and 5-year age group; ever married: married, widowed or
    divorced. Charts can be downloaded as editable
    SVG from the camera icon. Code and method:
    <a href="https://github.com/danyalkhattak-git/pakistan-district-explorer">github.com/danyalkhattak-git/pakistan-district-explorer</a>.
  </div>
</main>
<footer>Danyal Khattak · Data: Pakistan Bureau of Statistics, Labour Force Survey 2001-02 to 2024-25</footer>
<script>
"use strict";
const VIEWS = __VIEWS__;
const CFG = {displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "zoom2d", "pan2d", "autoScale2d", "zoomIn2d", "zoomOut2d"],
             toImageButtonOptions: {format: "svg", filename: "pakistan_women_work_trends"}};
// ---------------------------------------------------------------------------
// phones: the same figures, re-laid out for a narrow screen
// ---------------------------------------------------------------------------
const NARROW = () => window.innerWidth < 700;
function mobilize(fig) {
  if (!NARROW()) return fig;
  const L = JSON.parse(JSON.stringify(fig.layout)), W = Math.min(window.innerWidth, 700) - 26;
  const xs = Object.keys(L).filter(k => /^xaxis\d*$/.test(k)), ys = Object.keys(L).filter(k => /^yaxis\d*$/.test(k));
  L.margin = Object.assign({l: 56, r: 20, t: 14, b: 46}, L.margin || {});
  L.font = Object.assign({}, L.font || {}, {size: 12});
  // legend under the plot, with room made for it
  let legRows = 0, dt = 0;
  const shown = fig.data.filter(t => t.showlegend !== false && t.name && t.visible !== false && !["choropleth", "heatmap"].includes(t.type));
  if (L.showlegend !== false && shown.length > 1) {
    const uniq = [...new Set(shown.map(t => String(t.legendgroup || t.name) + "|" + String(t.name)))].map(s => s.split("|")[1]);
    let x = 0; legRows = 1;
    uniq.map(s => 44 + 6.3 * s.replace(/<[^>]+>/g, "").length).forEach(wd => { if (x + wd > W && x > 0) { legRows++; x = 0; } x += wd; });
    const wasTop = !L.legend || L.legend.y === undefined || L.legend.y >= 0.9;
    L.legend = Object.assign({}, L.legend || {}, {orientation: "h", xref: "container", yref: "container", x: 0, xanchor: "left", y: 0.004, yanchor: "bottom",
                                                  font: {size: 12, color: (L.legend && L.legend.font && L.legend.font.color) || "#14325C"}});
    if (L.legend.entrywidthmode === "fraction") { L.legend.entrywidth = 1; legRows = uniq.length; }
    L.margin.b += legRows * 21 + 6;
    const topNotes = (L.annotations || []).some(a => a.yref === "paper" && a.y >= 0.99) || (L.updatemenus || []).length;
    if (wasTop) { const t0 = L.margin.t; L.margin.t = topNotes ? Math.max(58, t0 - 50) : 16; dt = t0 - L.margin.t; }
  }
  // small multiples with their own y axes: two panels per row instead of one long row
  let reflowed = false;
  if (xs.length >= 3 && ys.length === xs.length && !L.geo) {
    const pan = xs.map(k => ({k, yk: "yaxis" + k.slice(5), x: (L[k].domain || [0, 1]).slice(), y: (L["yaxis" + k.slice(5)].domain || [0, 1]).slice()}))
      .sort((a, b) => (b.y[1] - a.y[1]) || (a.x[0] - b.x[0]));
    const lines = Math.max(1, ...(L.annotations || []).filter(a => a.xref === "paper" && a.yref === "paper").map(a => (String(a.text).match(/<br>/g) || []).length + 1));
    const cols = W < 480 && pan.length <= 4 ? 1 : 2, rows = Math.ceil(pan.length / cols), hg = cols === 2 && W < 480 ? 0.24 : 0.16, panelH = 190, gapPx = 44 + 17 * lines;
    const H = rows * panelH + (rows - 1) * gapPx + L.margin.t + L.margin.b, plotH = H - L.margin.t - L.margin.b;
    const vg = gapPx / plotH, h = (1 - vg * (rows - 1)) / rows, w = (1 - hg) / cols, anns = L.annotations || [];
    pan.forEach((p, i) => {
      const c = i % cols, r = Math.floor(i / cols), nx = [c * (w + hg), c * (w + hg) + w], ny = [1 - r * (h + vg) - h, 1 - r * (h + vg)];
      anns.forEach(a => {
        if (a.xref === "paper" && a.yref === "paper" && !a._moved && a.x >= p.x[0] - 0.02 && a.x <= p.x[1] + 0.02 && Math.abs(a.y - p.y[1]) < 0.03) {
          a.x = nx[0] + (a.x - p.x[0]) / ((p.x[1] - p.x[0]) || 1) * (nx[1] - nx[0]); a.y = ny[1]; a.yshift = (a.yshift || 0) + 7; a._moved = true;
        }
      });
      L[p.k].domain = nx; L[p.yk].domain = ny;
      if (r < rows - 1 && L[p.k].title) L[p.k].title = {text: ""};
      if (cols === 2 && W < 480) {                                     // two narrow columns: fewer, shorter ticks
        const ax = L[p.k], tr = fig.data.find(t => (t.xaxis || "x") === "x" + p.k.slice(5));
        if (Array.isArray(ax.ticktext)) ax.ticktext = ax.ticktext.map(s => String(s).replace(/^20(\d\d)-(\d\d)$/, "$1-$2"));
        else if (!ax.tickvals && tr && tr.x && typeof tr.x[0] === "string") {
          const cats = [...new Set(tr.x.filter(v => v !== null))];
          ax.tickmode = "array"; ax.tickvals = cats.filter((_, i) => i % 2 === 0); ax.range = [-0.6, cats.length - 0.4];
        }
        ax._tilt = true;
      }
    });
    anns.forEach(a => delete a._moved);
    L.height = H; reflowed = true;
  }
  if (!reflowed && legRows) L.height = (L.height || 400) - dt + legRows * 21 + 6;
  // ticks, axis titles and fonts
  xs.concat(ys).forEach(k => {
    const ax = L[k];
    ax.tickfont = Object.assign({}, ax.tickfont || {}, {size: 11});
    if (k[0] === "x" && Array.isArray(ax.tickvals) && ax.tickvals.length > 4 && ax.tickvals.every(v => typeof v === "number")) {
      const v = ax.tickvals, span = (ax.range ? ax.range[1] - ax.range[0] : v[v.length - 1] - v[0]) || 1, keep = v.map(() => false);
      const dom = ax.domain || [0, 1], pw = (W - L.margin.l - L.margin.r) * (dom[1] - dom[0]), gap = span * 80 / Math.max(pw, 80);
      let last = -Infinity, lastI = -1;
      v.forEach((x, i) => { if (x - last >= gap) { keep[i] = true; last = x; lastI = i; } });
      if (!keep[v.length - 1]) { if (v[v.length - 1] - v[lastI] < gap) keep[lastI] = false; keep[v.length - 1] = true; }
      ax.tickvals = v.filter((_, i) => keep[i]); if (Array.isArray(ax.ticktext)) ax.ticktext = ax.ticktext.filter((_, i) => keep[i]);
    } else if (k[0] === "x" && Array.isArray(ax.tickvals) && ax.tickvals.length > 4) {
      const n = ax.tickvals.length, step = Math.ceil((n - 1) / 3);
      const keep = ax.tickvals.map((_, i) => i % step === 0 || i === n - 1), lastKept = Math.floor((n - 1) / step) * step;
      if (lastKept !== n - 1 && n - 1 - lastKept < step / 2) keep[lastKept] = false;
      ax.tickvals = ax.tickvals.filter((_, i) => keep[i]); if (Array.isArray(ax.ticktext)) ax.ticktext = ax.ticktext.filter((_, i) => keep[i]);
    } else if (k[0] === "x" && !ax.tickvals && ax.dtick === undefined) ax.nticks = 5;
    if (k[0] === "x") ax.tickangle = 0;
    if (ax._tilt) { ax.tickfont.size = 10; delete ax._tilt; }
    const t = ax.title && (typeof ax.title === "string" ? ax.title : ax.title.text);
    if (t) {
      ax.title = typeof ax.title === "string" ? {text: t} : ax.title;
      ax.title.font = Object.assign({}, ax.title.font || {}, {size: 11.5});
      if (t.length > 28 && !t.includes("<br>")) { const m = t.lastIndexOf(" ", Math.ceil(t.length / 2) + 3); if (m > 0) ax.title.text = t.slice(0, m) + "<br>" + t.slice(m + 1); }
    }
  });
  // annotations: smaller, and optional ones dropped
  (L.annotations || []).forEach(a => {
    a.font = Object.assign({}, a.font || {}, {size: Math.min((a.font && a.font.size) || 12, 11.5)});
    if (a.name === "mhide") a.visible = false;
  });
  // button rows become a menu
  (L.updatemenus || []).forEach(u => { if (u.type === "buttons" && (u.buttons || []).length > 2) Object.assign(u, {type: "dropdown", direction: "down", x: 0, xanchor: "left"}); });
  // heatmaps: no colour bar when the cells carry their values; no cell text when the cells are narrow
  const data = fig.data.map(t => {
    if (t.type !== "heatmap") return t;
    const c = Object.assign({}, t), ncol = (t.x || []).length || (t.z && t.z[0] ? t.z[0].length : 0);
    if (ncol > 7) c.texttemplate = ""; else { c.showscale = false; c.textfont = Object.assign({}, t.textfont || {}, {size: 11}); }
    return c;
  });
  if (fig.data.some(t => t.type === "bar" && t.orientation === "h" && t.textposition === "outside") && L.xaxis && Array.isArray(L.xaxis.range)) {
    const [a, b] = L.xaxis.range, sp = b - a;
    L.xaxis.range = [a < 0 ? a - 0.28 * sp : a, b + 0.2 * sp];
  }
  if (L.geo) L.height = Math.min(L.height || 600, Math.round(W * 1.05) + 70);
  L.margin.l = Math.min(L.margin.l, 110); L.margin.r = Math.min(L.margin.r, 70);
  return {data, layout: L, frames: fig.frames};
}

const st = {p: "0", a: "all"};
const PN = {"0": "Pakistan", "2": "Punjab", "3": "Sindh", "1": "Khyber Pakhtunkhwa", "4": "Balochistan"};
const AN = {"all": "urban and rural areas", "1": "urban areas", "0": "rural areas"};
function show() {
  const V = VIEWS[st.p + "|" + st.a];
  document.getElementById("hero").innerHTML = V.tiles;
  document.getElementById("waffle").innerHTML = V.waffle;
  for (const [id, t] of Object.entries(V.txt)) { const e = document.getElementById("cs_" + id); if (e) e.textContent = t; }
  for (const [id, f] of Object.entries(V.figs))
  { const m = mobilize(f);
    Plotly.react(id, m.data, m.layout, Object.assign({}, CFG, {toImageButtonOptions: {format: "svg", filename: id + "_" + PN[st.p].replace(/ /g, "_")}},
                                                     NARROW() ? {displayModeBar: false} : {})); }
  document.querySelectorAll("#tprov button").forEach(b => b.classList.toggle("on", b.dataset.p === st.p));
  document.querySelectorAll("#tarea button").forEach(b => b.classList.toggle("on", b.dataset.a === st.a));
  document.getElementById("showing").textContent = `Showing ${PN[st.p]}, ${AN[st.a]}. Estimates from fewer than 50 survey cases are left out.`;
}
document.getElementById("tprov").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { st.p = b.dataset.p; show(); } });
document.getElementById("tarea").addEventListener("click", e => { const b = e.target.closest("button"); if (b) { st.a = b.dataset.a; show(); } });
let wasNarrow = NARROW();
window.addEventListener("resize", () => { if (NARROW() !== wasNarrow) { wasNarrow = NARROW(); show(); } });
(document.fonts ? document.fonts.ready : Promise.resolve()).then(show);   // draw once the web font is in, so labels are measured in it
</script>
</body>
</html>
"""
html = PAGE.replace("__BODY__", body).replace("__VIEWS__", views_json)
(HERE / "trends.html").write_text(html, encoding="utf-8")
print(f"Saved trends.html ({len(html) / 1e3:.0f} KB, {len(VIEWS)} views x {len(VIEWS['0|all']['figs'])} charts)")
for k, t in VIEWS["0|all"]["txt"].items():
    print(f"  {k}: {t}")
