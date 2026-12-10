"""
Embed the district data in index.html (the district dashboard).

    pip install pandas numpy
    python build_site.py

Reads lfs2021_districts.csv (from build_district_data.py) and districts.topojson; computes every district
indicator with the dashboard's definitions and suppression rule, simplifies the district boundaries, and
writes both into the <script id="district-data"> block of index.html.
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)

HERE = Path(__file__).resolve().parent
CSV, TOPO, PAGE = HERE / "lfs2021_districts.csv", HERE / "districts.topojson", HERE / "index.html"
MIN_N = 50          # unweighted cases below which a district value is suppressed
TOL = 0.004         # boundary simplification tolerance, degrees (~400 m)
AGES = ["15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64"]
JOBS = ["Family worker, farm", "Self-employed, farm", "Family worker, non-farm", "Self-employed, non-farm",
        "Private-sector employee", "Public-sector employee", "Other"]


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def rdp(pts, tol):
    """Douglas-Peucker simplification of one arc; end points are kept, so shared borders stay identical"""
    if len(pts) < 3:
        return pts
    a, b = np.array(pts[0]), np.array(pts[-1])
    p = np.array(pts)
    ab = b - a
    den = np.hypot(*ab)
    d = (np.abs(ab[0] * (p[:, 1] - a[1]) - ab[1] * (p[:, 0] - a[0])) / den) if den > 0 else np.hypot(*(p - a).T)
    i = int(np.argmax(d))
    if d[i] <= tol:
        return [pts[0], pts[-1]]
    return rdp(pts[:i + 1], tol)[:-1] + rdp(pts[i:], tol)


def topo_to_geojson(path, tol):
    t = json.load(open(path, encoding="utf-8"))
    sx, sy = t["transform"]["scale"]
    tx, ty = t["transform"]["translate"]
    arcs = []
    for a in t["arcs"]:
        x = y = 0
        pts = []
        for dx, dy in a:
            x += dx
            y += dy
            pts.append((round(x * sx + tx, 4), round(y * sy + ty, 4)))
        arcs.append(rdp(pts, tol))

    def ring(ids):
        out = []
        for i in ids:
            seg = arcs[i] if i >= 0 else arcs[~i][::-1]
            out.extend(seg if not out else seg[1:])
        return [[round(x, 3), round(y, 3)] for x, y in out]

    feats = []
    for g in t["objects"]["districts"]["geometries"]:
        if g["type"] == "Polygon":
            geom = {"type": "Polygon", "coordinates": [ring(r) for r in g["arcs"]]}
        elif g["type"] == "MultiPolygon":
            geom = {"type": "MultiPolygon", "coordinates": [[ring(r) for r in p] for p in g["arcs"]]}
        else:
            continue
        p = g["properties"]
        feats.append({"type": "Feature", "id": p["district"], "properties": {"id": p["district"]}, "geometry": geom,
                      "_name": p.get("district_name", p["district"].title()), "_prov": p.get("province")})
    return feats


def centroid(geom):
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    best = (0, 0, -1)
    for p in polys:
        x, y = np.array(p[0]).T
        a = x[:-1] * y[1:] - x[1:] * y[:-1]
        A = a.sum() / 2
        if abs(A) > best[2]:
            best = (((x[:-1] + x[1:]) * a).sum() / (6 * A), ((y[:-1] + y[1:]) * a).sum() / (6 * A), abs(A))
    return best[0], best[1]


feats = topo_to_geojson(TOPO, TOL)
meta = {f["id"]: (f.pop("_name"), f.pop("_prov"), centroid(f["geometry"])) for f in feats}

D = pd.read_csv(CSV)
D = D[D["district"].isin(meta)].reset_index(drop=True)
D["name"] = D["district"].map(lambda k: meta[k][0])
D["province"] = D["district"].map(lambda k: meta[k][1])
D["lon"] = D["district"].map(lambda k: round(meta[k][2][0], 4))
D["lat"] = D["district"].map(lambda k: round(meta[k][2][1], 4))
D["all_pubemp"], D["n_all_pubemp"] = D["f_pubemp"] + D["m_pubemp"], D["n_f_pubemp"] + D["n_m_pubemp"]
D["all_emp"], D["n_all_emp"] = D["f_emp"] + D["m_emp"], D["n_f_emp"] + D["n_m_emp"]

# indicator = 100 * numerator / denominator, suppressed below MIN_N sample cases in the denominator
IND = {"epr_f": ("f_wa_emp", "f_wa"), "epr_m": ("m_wa_emp", "m_wa"), "cfw_f": ("f_job_family_worker_farm", "f_emp"),
       "fpub": ("f_pubemp", "all_pubemp"), "pubjob_f": ("f_nonfarm_pub", "f_nonfarm"), "deg_f": ("f_deg", "f_wa"),
       "deg_m": ("m_deg", "m_wa"), "lit_f": ("f_lit", "f_wa"), "lit_m": ("m_lit", "m_wa"), "fem_emp": ("f_emp", "all_emp")}
for k, (num, den) in IND.items():
    D[k] = (100 * D[num] / D[den].replace(0, np.nan)).where(D["n_" + den] >= MIN_N)
D["gap_epr"] = D["epr_m"] - D["epr_f"]

# life course: 10-year age groups, district values plus Pakistan and province aggregates
AGE10 = ["15-24", "25-34", "35-44", "45-54", "55-64"]
LCIND = {"emp_f": ("f", "emp"), "lit_f": ("f", "lit"), "deg_f": ("f", "deg"), "mar_f": ("f", "mar"),
         "emp_m": ("m", "emp"), "lit_m": ("m", "lit"), "deg_m": ("m", "deg")}
LCVALS = []
for key, (sx, v) in LCIND.items():
    for i in range(len(AGE10)):
        num, den = f"{sx}_lc{i}_{v}", f"{sx}_lc{i}"
        D[f"lc_{key}{i}"] = (100 * D[num] / D[den].replace(0, np.nan)).where(D["n_" + den] >= MIN_N)
        LCVALS.append(f"lc_{key}{i}")
LCAGG = {}
for name, rows in [("Pakistan", D)] + [(p, D[D["province"] == p]) for p in sorted(D["province"].unique())]:
    LCAGG[name] = {key: [round(100 * rows[f"{sx}_lc{i}_{v}"].sum() / rows[f"{sx}_lc{i}"].sum(), 2) for i in range(len(AGE10))]
                   for key, (sx, v) in LCIND.items()}

JOBCOLS = [f"f_job_{slug(j)}" for j in JOBS]
AGECOLS = [f"f_age{i}{s}" for i in range(len(AGES)) for s in ("", "_emp")]
SUMS = list(dict.fromkeys([c for v in IND.values() for c in v] + JOBCOLS + AGECOLS))
VALS = list(IND) + ["gap_epr"] + LCVALS
COLS = ["district", "name", "province", "lon", "lat", "n_f_wa", "n_m_wa"] + VALS + SUMS
out = D[COLS].copy()
out[VALS] = out[VALS].round(3)
out[SUMS] = out[SUMS].round(0)
out[["n_f_wa", "n_m_wa"]] = out[["n_f_wa", "n_m_wa"]].astype(int)

payload = {"meta": {"min_n": MIN_N, "ages": AGES, "jobs": JOBS, "age10": AGE10, "lc": LCAGG},
           "cols": COLS, "rows": json.loads(out.to_json(orient="values", double_precision=10)),
           "geo": {"type": "FeatureCollection", "features": feats}}
block = "window.DATA = " + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";"
html = PAGE.read_text(encoding="utf-8")
html, n = re.subn(r'(<script id="district-data">).*?(</script>)', lambda m: m.group(1) + block + m.group(2), html, flags=re.S)
if n != 1:
    raise SystemExit('index.html needs exactly one <script id="district-data"></script> block')
PAGE.write_text(html, encoding="utf-8")
print(f"Updated {PAGE.name}: {len(out)} districts, data block {len(block) / 1e3:.0f} KB")
