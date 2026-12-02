"""
Which CRP / troponin / NT-proBNP results exist in Labuitslag and how many cohort scans have one near the scan?
(Spyder, F5, on MyDRE; counts only, no patient data.)
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"C:\Users\Max.Reijers\Desktop")
LAB_CSV = BASE / "Analyse 2-12" / "BloodcountsPE_Labuitslag.csv"
COHORT_CSV = BASE / "Analyse 2-12" / "rebuild_output" / "Cohort_rebuild.csv"
GROUPS = {
    "CRP": r"crp|c-?reactie",
    "Troponin": r"tropon|tnt|tni",
    "NT-proBNP": r"nt-?pro|bnp",
}


def read(path, usecols):
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        first = f.readline()
    sep = ";" if first.count(";") > first.count(",") else ","
    return pd.read_csv(path, sep=sep, decimal="," if sep == ";" else ".", low_memory=False, usecols=usecols,
                       encoding="utf-8-sig", encoding_errors="replace")


lab = read(LAB_CSV, ["Pseudo_id", "Bepaling", "MateriaalAfnameDatumTijd", "UitslagNumeriek", "UitslagEenheid"])
lab["t"] = pd.to_datetime(lab["MateriaalAfnameDatumTijd"], errors="coerce")
lab["v"] = pd.to_numeric(lab["UitslagNumeriek"], errors="coerce")
cohort = read(COHORT_CSV, ["Pseudo_id", "Startmoment_Beeldvorming"])
cohort["t0"] = pd.to_datetime(cohort["Startmoment_Beeldvorming"], errors="coerce")
cohort = cohort.reset_index().rename(columns={"index": "scan"})
n = len(cohort)

print("=" * 90)
print(f"Cohort scans: {n}")
for name, pat in GROUPS.items():
    sel = lab[lab["Bepaling"].astype(str).str.contains(pat, case=False, regex=True)]
    print(f"\n--- {name}: {len(sel)} records, {sel['Pseudo_id'].nunique()} patients")
    tab = (sel.groupby(["Bepaling", sel["UitslagEenheid"].astype(str)]).agg(n=("v", "size"), with_value=("v", "count"))
           .sort_values("n", ascending=False).head(8))
    print(tab.to_string())
    s = sel.dropna(subset=["v", "t"])
    j = cohort[["scan", "Pseudo_id", "t0"]].merge(s[["Pseudo_id", "t", "v"]], on="Pseudo_id", how="inner")
    j["dh"] = (j["t"] - j["t0"]).dt.total_seconds() / 3600
    near = j[j["dh"].abs() <= 48].copy()
    near["adh"] = near["dh"].abs()
    best = near.sort_values("adh").drop_duplicates("scan")
    before24 = j[(j["dh"] <= 0) & (j["dh"] >= -24)].drop_duplicates("scan")
    print(f"  scans with a value within 48 h (either side): {best['scan'].nunique()} ({100 * best['scan'].nunique() / n:.1f}%)"
          f"   within 24 h before the scan: {before24['scan'].nunique()} ({100 * before24['scan'].nunique() / n:.1f}%)")
    if len(best):
        print(f"  median hours from the scan (nearest value): {best['adh'].median():.1f}")
print("=" * 90)
print("Copy everything above and paste it in the chat (counts only).")
