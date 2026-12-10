"""
Build lfs2021_districts.csv from the PBS Labour Force Survey 2020-21 person file (Stata .dta).

    pip install pandas numpy
    python build_district_data.py path/to/LFS2020-21.dta

Writes, for every district, the weighted sum and the unweighted count of each numerator and
denominator the dashboard uses. The microdata are not included in this repository; they are
available from the Pakistan Bureau of Statistics.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TOPO = ROOT / "districts.topojson"
AGES = ["15-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64"]
AGE10 = ["15-24", "25-34", "35-44", "45-54", "55-64"]
# variable names as in the PBS LFS 2020-21 microdata


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


WANT = ["Province", "District", "S4C5", "S4C6", "S4C7", "S4C81", "S4C9", "S5C1", "S5C2", "S5C3",
        "S5C7", "S5C9", "S5C10", "Weights"]


def build():  # uses the globals RAW, CACHE and CENT set below
    if not RAW.exists():
        raise SystemExit(f"File not found: {RAW}")
    print(f"Reading {RAW} ...")
    with pd.io.stata.StataReader(RAW) as r:
        names = list(r.variable_labels().keys())
    low = {n.lower(): n for n in names}
    miss = [c for c in WANT if c.lower() not in low]
    if miss:
        raise SystemExit(f"These variables are missing from {RAW.name}: {miss}")
    parts = []
    for ch in pd.read_stata(RAW, columns=[low[c.lower()] for c in WANT], convert_categoricals=False, chunksize=300_000):
        ch = ch.rename(columns={low[c.lower()]: c for c in WANT})
        for c in WANT:
            if c != "District":
                ch[c] = pd.to_numeric(ch[c], errors="coerce")
        ch["District"] = ch["District"].astype(str).str.strip().str.upper()
        parts.append(ch)
    d = pd.concat(parts, ignore_index=True)
    if not d["District"].str.contains("[A-Z]", regex=True).any():       # stored as codes: use the value labels
        lab = pd.read_stata(RAW, columns=[low["district"]], convert_categoricals=True)[low["district"]]
        d["District"] = lab.astype(str).str.strip().str.upper().to_numpy()
    d = d[d["Weights"] > 0].reset_index(drop=True)
    dist = d["District"].replace({"EAST": "KARACHI EAST", "WEST": "KARACHI WEST"})
    w = d["Weights"].astype(float)
    age, st = d["S4C6"], d["S5C7"]
    female, male = d["S4C5"] == 2, d["S4C5"] == 1
    emp = ((d["S5C1"] == 1) | (d["S5C2"] == 1) | (d["S5C3"] == 1)) & (age >= 10)
    wa = age.between(15, 64)
    paid = emp & st.between(1, 4)                       # regular, casual, piece-rate, apprentice
    farm = emp & np.floor(d["S5C9"] / 100).between(1, 3)  # PSIC divisions 01-03
    nonfarm = emp & ~farm & d["S5C9"].notna()
    pub = emp & d["S5C10"].between(1, 4)                # federal, provincial, local govt, public enterprise
    jobs = {"Family worker, farm": emp & st.between(11, 12) & farm,
            "Self-employed, farm": emp & st.between(5, 10) & farm,
            "Family worker, non-farm": emp & st.between(11, 12) & ~farm,
            "Self-employed, non-farm": emp & st.between(5, 10) & ~farm,
            "Private-sector employee": paid & ~pub,
            "Public-sector employee": paid & pub}
    other = emp.copy()
    for m in jobs.values():
        other &= ~m
    jobs["Other"] = other

    M = {}
    for sx, sm in (("f", female), ("m", male)):
        M[f"{sx}_wa"] = wa & sm
        M[f"{sx}_wa_emp"] = wa & sm & emp
        M[f"{sx}_emp"] = emp & sm
        M[f"{sx}_nonfarm"] = nonfarm & sm
        M[f"{sx}_nonfarm_pub"] = nonfarm & sm & pub
        M[f"{sx}_pubemp"] = paid & pub & sm
        M[f"{sx}_deg"] = wa & sm & (d["S4C9"] >= 8)      # graduation or higher
        M[f"{sx}_lit"] = wa & sm & (d["S4C81"] == 1)
        for i in range(len(AGES)):
            band = age.between(15 + 5 * i, 19 + 5 * i) & sm
            M[f"{sx}_age{i}"] = band
            M[f"{sx}_age{i}_emp"] = band & emp
        for k, m in jobs.items():
            M[f"{sx}_job_{slug(k)}"] = m & sm
        for i in range(len(AGE10)):                         # life course: 10-year age groups
            band = age.between(15 + 10 * i, 24 + 10 * i) & sm
            M[f"{sx}_lc{i}"] = band
            M[f"{sx}_lc{i}_emp"] = band & emp
            M[f"{sx}_lc{i}_lit"] = band & (d["S4C81"] == 1)
            M[f"{sx}_lc{i}_deg"] = band & (d["S4C9"] >= 8)
            M[f"{sx}_lc{i}_mar"] = band & d["S4C7"].between(2, 4)      # ever married: married, widowed, divorced
    out = {}
    for k, m in M.items():
        out[k] = w.where(m, 0.0).groupby(dist).sum()
        out["n_" + k] = m.astype(int).groupby(dist).sum()
    t = pd.DataFrame(out).reset_index()
    t.columns = ["district"] + list(t.columns[1:])
    unmatched = sorted(set(t["district"]) - set(CENT))
    if unmatched:
        print("District names not on the map (left out):", unmatched)
    t.to_csv(CACHE, index=False)
    print("Saved", CACHE)
    return t


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    RAW = Path(sys.argv[1])
    CACHE = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "lfs2021_districts.csv"
    topo = json.loads(TOPO.read_text(encoding="utf-8"))
    CENT = {g["properties"]["district"] for g in topo["objects"]["districts"]["geometries"]}
    build()
