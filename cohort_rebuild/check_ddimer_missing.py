"""
Why do ~40% of the scans have no D-dimer?  (Spyder, F5, on MyDRE; counts only.)  Run build_cohort.py + make_model_input.py first.

Checks: (1) all Bepaling names that look like a D-dimer, with units; (2) results that have no numeric value (e.g. '< 0.27'
stored as text); (3) per scan: any D-dimer record within +/-48 h, with a numeric value / only text;
(4) availability and PE prevalence with and without a D-dimer, by hospital, calendar year and patient class.
"""
import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import pe_pipeline as pp  # noqa: E402

BASE = Path(r"C:\Users\Max.Reijers\Desktop\Analyse 2-12")
LAB_CSV = BASE / "BloodcountsPE_Labuitslag.csv"
CSV = BASE / "rebuild_output" / "Cohort_rebuild_for_models.csv"
OUTCOME_CORRECTION = Path(r"C:\Users\Max.Reijers\Desktop\df_met_script8000.xlsx")

with open(LAB_CSV, "r", encoding="utf-8-sig", errors="replace") as f:
    first = f.readline()
sep = ";" if first.count(";") > first.count(",") else ","
header = [c.strip().strip('"') for c in first.rstrip("\r\n").split(sep)]
use = [c for c in ["Pseudo_id", "Bepaling", "MateriaalAfnameDatumTijd", "UitslagNumeriek", "UitslagTekst",
                   "UitslagEenheid", "AanvragendeZiekenhuisLocatie"] if c in header]
lab = pd.read_csv(LAB_CSV, sep=sep, decimal="," if sep == ";" else ".", usecols=use, low_memory=False,
                  encoding="utf-8-sig", encoding_errors="replace")
names = lab["Bepaling"].astype(str)
dd = lab[names.str.contains(r"dimer|d-dim", case=False, regex=True)].copy()
dd["t"] = pd.to_datetime(dd["MateriaalAfnameDatumTijd"], errors="coerce")
dd["v"] = pd.to_numeric(dd["UitslagNumeriek"], errors="coerce")
dd["txt"] = dd["UitslagTekst"].astype(str) if "UitslagTekst" in dd.columns else ""

print("=" * 100)
print("(1) Bepaling names that look like a D-dimer, with unit (top 8):")
print(dd.groupby(["Bepaling", dd["UitslagEenheid"].astype(str)]).agg(records=("v", "size"), with_numeric=("v", "count"))
      .sort_values("records", ascending=False).head(8).to_string())
no_num = dd[dd["v"].isna()]
lt = no_num["txt"].str.strip().str.match(r"^[<>]")
print(f"\n(2) D-dimer records without a numeric value: {len(no_num)} of {len(dd)} ({100 * len(no_num) / max(len(dd), 1):.1f}%); "
      f"of those the text starts with < or >: {int(lt.sum())}")

args = argparse.Namespace(input_csv=CSV, outcome_correction=OUTCOME_CORRECTION, models=[1],
                          require_ddimer=False, fake_dates_for_testing=False)
with redirect_stdout(io.StringIO()):
    df, y, features, _ = pp.load_and_prepare(args)
yv = np.asarray(y).astype(bool)
n = len(df)
scans = pd.DataFrame({"scan": np.arange(n), "Pseudo_id": df["Pseudo_id"].astype(str).to_numpy(),
                      "t0": pd.to_datetime(df["Startmoment_Beeldvorming"], errors="coerce").to_numpy()})
dd["Pseudo_id"] = dd["Pseudo_id"].astype(str)
j = scans.merge(dd[["Pseudo_id", "t", "v", "txt"]], on="Pseudo_id", how="inner")
j["dh"] = ((j["t"] - j["t0"]).dt.total_seconds() / 3600).abs()
near = j[j["dh"] <= 48]
any_rec = set(near["scan"])
num_rec = set(near.loc[near["v"].notna(), "scan"])
txt_only = any_rec - num_rec
print(f"\n(3) Scans (pipeline selection, n = {n}):")
print(f"   with a D-dimer record within 48 h: {len(any_rec)} ({100 * len(any_rec) / n:.1f}%)")
print(f"   of which with a numeric value: {len(num_rec)} ({100 * len(num_rec) / n:.1f}%)")
print(f"   of which ONLY text (no numeric value): {len(txt_only)} ({100 * len(txt_only) / n:.1f}%)")
has = pd.to_numeric(df["d_dimeer48H"], errors="coerce").notna().to_numpy()
print(f"   cohort column d_dimeer48H filled: {int(has.sum())} ({100 * has.mean():.1f}%)")

print("\n(4) D-dimer available (cohort column) and PE prevalence:")
print(f"   with D-dimer: PE {100 * yv[has].mean():.1f}% (n={int(has.sum())});  without: PE {100 * yv[~has].mean():.1f}% (n={int((~has).sum())})")
for col, label in [(pp.HOSPITAL_COL, "hospital"), ("calendar_year", "calendar year"), (pp.CLASS_COL, "patient class")]:
    if col in df.columns:
        g = pd.DataFrame({"g": df[col].astype(str), "has": has, "pe": yv}).groupby("g").agg(
            scans=("has", "size"), pct_with_ddimer=("has", lambda s: round(100 * s.mean(), 1)),
            PE_pct_with=("pe", lambda s: np.nan), )
        g["PE_pct_with"] = [round(100 * yv[(df[col].astype(str) == k).to_numpy() & has].mean(), 1) if ((df[col].astype(str) == k).to_numpy() & has).any() else np.nan for k in g.index]
        g["PE_pct_without"] = [round(100 * yv[(df[col].astype(str) == k).to_numpy() & ~has].mean(), 1) if ((df[col].astype(str) == k).to_numpy() & ~has).any() else np.nan for k in g.index]
        print(f"\n   by {label}:")
        print(g.to_string())
print("=" * 100)
print("Copy everything above and paste it in the chat (counts only).")
