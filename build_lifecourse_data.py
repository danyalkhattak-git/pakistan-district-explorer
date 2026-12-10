"""
Build lfs_lifecourse.csv from the pooled, harmonised Labour Force Survey microdata
(13 rounds, 2001-02 to 2024-25), for the life-course charts on trends.html.

    pip install pandas numpy
    python build_lifecourse_data.py path/to/LFS_harmonised_final.dta

For every round, sex, province (0 = Pakistan) and area (all, urban = 1, rural = 0), writes weighted
percentages with the unweighted count behind each:
  - by 10-year age group (15-24 ... 55-64): employment rate, literacy, bachelor's degree or higher,
    ever married; and, among the employed, paid employees, unpaid family workers, agriculture,
    public sector and professional & technical jobs;
  - by 10-year birth cohort (born 1940s ... 2000s, ages 15-64): employment rate, literacy, degree,
    ever married, and the cohort's weighted mean age in that round;
  - by birth cohort and 5-year age group, pooling all rounds (wave = "pooled"): the same four indicators,
    so each generation's path through working life can be drawn as one smooth line.
Cells with fewer than 50 sample cases are left empty. The microdata are not included in this
repository; the LFS rounds are available from the Pakistan Bureau of Statistics.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
COLS = ["wave", "year", "female", "age", "prov4", "urban", "edu_6cat", "employed", "empstat", "ind_sec",
        "pub_emp", "occ1d_adj", "occ1d", "literate", "marital", "survey_weights"]
AGE10 = ["15-24", "25-34", "35-44", "45-54", "55-64"]
MIN_N = 50


def load(path):
    with pd.io.stata.StataReader(path) as r:
        names = set(r.variable_labels())
    have = [c for c in COLS if c in names]
    parts = []
    for ch in pd.read_stata(path, columns=have, convert_categoricals=False, chunksize=400_000):
        for c in ch.columns:
            if c != "wave":
                ch[c] = pd.to_numeric(ch[c], errors="coerce").astype("float32")
        parts.append(ch[(ch["survey_weights"] > 0) & ch["age"].between(15, 64) & ch["female"].notna()])
    d = pd.concat(parts, ignore_index=True)
    if "occ1d_adj" not in d:
        d["occ1d_adj"] = d["occ1d"]
    d["w"] = d["survey_weights"].astype("float64")
    d["sex"] = np.where(d["female"] == 1, "Women", "Men")
    d["age10"] = pd.cut(d["age"], [14, 24, 34, 44, 54, 64], labels=AGE10).astype(str)
    d["cohort"] = (np.floor((d["year"] - d["age"]) / 10) * 10).astype(int).astype(str) + "s"
    lo = (np.floor(d["age"] / 5) * 5).astype(int)
    d["age5"] = lo.astype(str) + "-" + (lo + 4).astype(str)
    return d


def share(d, num, den, by):
    s = d.loc[den]
    g = s.assign(wn=s["w"] * num.loc[s.index].astype(float), wa=s["w"] * s["age"]).groupby(by, observed=True)
    out = g.agg(wn=("wn", "sum"), wd=("w", "sum"), wa=("wa", "sum"), n=("w", "size")).reset_index()
    out["value"] = 100 * out["wn"] / out["wd"]
    out["age_mean"] = out["wa"] / out["wd"]
    return out.drop(columns=["wn", "wd", "wa"])


def indicators(d):
    emp, every = d["employed"] == 1, pd.Series(True, index=d.index)
    pop = {"epr": (emp, every), "lit": (d["literate"] == 1, d["literate"].notna()),
           "ba": (d["edu_6cat"] >= 5, every), "evmar": (d["marital"].isin([2, 3, 4]), d["marital"].notna())}
    work = {"paid": d["empstat"] == 1, "cfw": d["empstat"] == 4, "agri": d["ind_sec"] == 1,
            "pub": d["pub_emp"] == 1, "prof": d["occ1d_adj"].isin([2, 3])}
    out = []
    for ind, (num, den) in pop.items():
        out.append(share(d, num, den, ["wave", "year", "sex", "age10"]).rename(columns={"age10": "cat"}).assign(indicator=ind, by="age"))
        out.append(share(d, num, den, ["wave", "year", "sex", "cohort"]).rename(columns={"cohort": "cat"}).assign(indicator=ind, by="cohort"))
        out.append(share(d, num, den, ["sex", "cohort", "age5"]).rename(columns={"cohort": "cat", "age5": "age"})
                   .assign(indicator=ind, by="cohort_age", wave="pooled", year=np.nan))
    for ind, num in work.items():
        out.append(share(d, num, emp, ["wave", "year", "sex", "age10"]).rename(columns={"age10": "cat"}).assign(indicator=ind, by="age"))
    t = pd.concat(out, ignore_index=True)
    t.loc[t["by"] == "age", "age_mean"] = np.nan
    return t


def build(path, dest):
    print(f"Reading {path} ...", flush=True)
    d = load(path)
    print(f"{len(d):,} people aged 15-64", flush=True)
    res = []
    for p in [0, 1, 2, 3, 4]:
        dp = d if p == 0 else d[d["prov4"] == p]
        for a in ["all", "1", "0"]:
            da = dp if a == "all" else dp[dp["urban"] == int(a)]
            res.append(indicators(da).assign(prov=p, area=a))
    t = pd.concat(res, ignore_index=True)
    t.loc[t["n"] < MIN_N, ["value", "age_mean"]] = np.nan
    t["value"], t["age_mean"] = t["value"].round(2), t["age_mean"].round(2)
    if "age" not in t:
        t["age"] = ""
    t = t[["indicator", "by", "wave", "year", "sex", "cat", "age", "prov", "area", "value", "n", "age_mean"]]
    t.to_csv(dest, index=False)
    print(f"Saved {dest} ({len(t):,} rows)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    build(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "lfs_lifecourse.csv")
