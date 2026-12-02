"""
Why does the creatinine differ between the rebuilt and the old cohort?  (Spyder, F5, on MyDRE; counts only)
For scans where both cohorts have a creatinine but a different value: does the OLD value occur in the new
Labuitslag, and at what time distance from the scan?
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\Max.Reijers\Desktop")
NEW_CSV = BASE / "Analyse 2-12" / "rebuild_output" / "Cohort_rebuild.csv"
OLD_CSV = BASE / "CohortMLgeslacht.csv"
LAB_CSV = BASE / "Analyse 2-12" / "BloodcountsPE_Labuitslag.csv"
ID = "BeeldvormingsonderzoekOrderId"


def read(path, usecols=None):
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        first = f.readline()
    sep = ";" if first.count(";") > first.count(",") else ","
    return pd.read_csv(path, sep=sep, decimal="," if sep == ";" else ".", low_memory=False, usecols=usecols,
                       encoding="utf-8-sig", encoding_errors="replace")


new = read(NEW_CSV, usecols=[ID, "Pseudo_id", "Startmoment_Beeldvorming", "creatinine", "delta_uur_creat"])
old = read(OLD_CSV, usecols=[ID, "creatinine", "delta_uur_creat"])
lab = read(LAB_CSV, usecols=["Pseudo_id", "Bepaling", "MateriaalAfnameDatumTijd", "UitslagNumeriek"])
print("=" * 80)
print("Bepaling names that contain 'kreat' or 'creat' (counts):")
names = lab["Bepaling"].astype(str)
print(names[names.str.contains("kreat|creat", case=False, regex=True)].value_counts().head(10).to_string())

cr = lab[lab["Bepaling"] == "Kreatinine"].copy()
cr["t"] = pd.to_datetime(cr["MateriaalAfnameDatumTijd"], errors="coerce")
cr["v"] = pd.to_numeric(cr["UitslagNumeriek"], errors="coerce")
print(f"\nBepaling == 'Kreatinine': {len(cr)} records; value missing {int(cr['v'].isna().sum())}; time missing {int(cr['t'].isna().sum())}")

m = new.merge(old, on=ID, suffixes=("_new", "_old"))
xn = pd.to_numeric(m["creatinine_new"], errors="coerce")
xo = pd.to_numeric(m["creatinine_old"], errors="coerce")
d = m[xn.notna() & xo.notna() & ~np.isclose(xn, xo, rtol=1e-6, atol=1e-6)].copy()
d["t0"] = pd.to_datetime(d["Startmoment_Beeldvorming"], errors="coerce")
print(f"scans with a different creatinine value: {len(d)}")

crv = cr.dropna(subset=["v"])[["Pseudo_id", "t", "v"]]
j = d[["Pseudo_id", "t0", "creatinine_old"]].reset_index().merge(crv, on="Pseudo_id", how="left")
j["hit"] = np.isclose(pd.to_numeric(j["creatinine_old"], errors="coerce"), j["v"], rtol=1e-6, atol=1e-6)
j["dh"] = (j["t"] - j["t0"]).dt.total_seconds() / 3600
hit = j[j["hit"]].copy()
hit["adh"] = hit["dh"].abs()
best = hit.sort_values("adh").drop_duplicates("index")
print(f"OLD value found among the patient's records in the NEW Labuitslag: {len(best)} of {len(d)} scans")
if len(best):
    print(f"  time distance of that record to the scan (hours): median {best['adh'].median():.1f}, "
          f"within 48 h: {int((best['adh'] <= 48).sum())}, time missing: {int(best['t'].isna().sum())}")
    print(f"  record exactly at the scan time (|diff| < 0.01 h): {int((best['adh'] < 0.01).sum())}")
print("=" * 80)
print("Copy everything above and paste it in the chat (counts only).")
