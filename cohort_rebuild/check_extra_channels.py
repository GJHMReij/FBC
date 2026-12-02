"""
How many scans have the extra Sysmex channels (RET, PLT-F, WPC) and do their parameters (IPF, HFR, RET-He, ...) carry signal?
(Spyder, F5, on MyDRE; counts and AUCs only.)  Run build_cohort.py and make_model_input.py first.

Part 1: which measurement panels (Discrete) the linked FBC samples have.
Part 2: for every numeric column of the extra channels: availability (non-missing and > 0) and univariable AUC
        in training and test among the scans that have it (direction fixed on training), pipeline split.
"""
import argparse
import io
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import pe_pipeline as pp                              # noqa: E402
from univariable_auc import uni_auc                   # noqa: E402

CSV = Path(r"C:\Users\Max.Reijers\Desktop\Analyse 2-12\rebuild_output\Cohort_rebuild_for_models.csv")
OUTCOME_CORRECTION = Path(r"C:\Users\Max.Reijers\Desktop\df_met_script8000.xlsx")
PATTERN = r"^(IPF|RET|HFR|MFR|LFR|IRF|FRC|HYPO_He|HYPER_He|Delta_He|RBC_He|NRBC|LFR|MFR)|PLT_F|WPC|_He"
MIN_N = 200

args = argparse.Namespace(input_csv=CSV, outcome_correction=OUTCOME_CORRECTION, models=[1],
                          require_ddimer=False, fake_dates_for_testing=False)
with redirect_stdout(io.StringIO()):
    df, y, features, _ = pp.load_and_prepare(args)
    patients = pp.patient_ids(df)
    is_test, _, _, _ = pp.temporal_split(df["scan_date"], patients, 0.2)
is_test = np.asarray(is_test, dtype=bool)
yv = np.asarray(y).astype(bool)
n = len(df)

print("=" * 100)
print(f"Scans (pipeline selection): {n}")
d = df["Discrete"].astype(str)
for name, key in [("RET", "RET"), ("PLT-F", "PLT-F"), ("WPC", "WPC"), ("DIFF", "DIFF")]:
    m = d.str.contains(key, regex=False)
    print(f"  panel contains {name:<6}: {int(m.sum()):>5} scans ({100 * m.mean():.1f}%)   PE with / without: "
          f"{100 * yv[m.to_numpy()].mean():.1f}% / {100 * yv[~m.to_numpy()].mean():.1f}%")
print("  most common panels:")
print(d.value_counts().head(6).to_string())

cols = [c for c in df.columns if re.search(PATTERN, c) and c not in ("Discrete",)]
rows = []
for c in cols:
    x = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
    x = np.where(x > 0, x, np.nan)                       # zero = not measured
    ok = ~np.isnan(x)
    if ok.sum() < MIN_N:
        continue
    tr, te = ok & ~is_test, ok & is_test
    a_tr, _ = uni_auc(yv[tr], x[tr])
    if np.isnan(a_tr):
        continue
    sign = 1.0 if a_tr >= 0.5 else -1.0
    a_te, _ = uni_auc(yv[te], sign * x[te])
    rows.append({"column": c, "available_%": round(100 * ok.mean(), 1), "n_train": int(tr.sum()), "n_test": int(te.sum()),
                 "AUC_train": round(max(a_tr, 1 - a_tr), 3), "AUC_test": round(a_te, 3),
                 "direction": "higher=PE" if sign > 0 else "lower=PE"})
res = pd.DataFrame(rows).sort_values("AUC_train", ascending=False)
pd.set_option("display.width", 250)
print(f"\nExtra-channel columns found: {len(cols)}; with at least {MIN_N} scans: {len(res)}  (top 15 by training AUC)")
print(res.head(15).to_string(index=False))
print("=" * 100)
print("Copy everything above and paste it in the chat (counts and AUCs only).")
