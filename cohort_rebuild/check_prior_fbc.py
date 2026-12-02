"""
Does the CHANGE of a blood count relative to the patient's own earlier values carry more signal than the absolute value?
(Spyder, F5, on MyDRE; counts / AUCs only.)  Run build_cohort.py and make_model_input.py first.

Earlier FBC samples come from the ExtraCheck file (same patients). Only samples BEFORE the sample at the scan:
between MIN_DAYS and MAX_DAYS days before the scan time; baseline = median of those samples.
Same selection and temporal split as the model pipeline; direction of each AUC fixed on the training set.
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
import pe_pipeline as pp                              # noqa: E402
from univariable_auc import uni_auc                   # noqa: E402

BASE = Path(r"C:\Users\Max.Reijers\Desktop\Analyse 2-12")
LABS_CSV = BASE / "BloodcountsPE_LabFullBloodCount_ExtraCheck.csv"
CSV = BASE / "rebuild_output" / "Cohort_rebuild_for_models.csv"
OUTCOME_CORRECTION = Path(r"C:\Users\Max.Reijers\Desktop\df_met_script8000.xlsx")
MIN_DAYS, MAX_DAYS = 7, 365
VARS = ["WBC", "PLT", "PLT_I", "WBC_N", "LY_COUNT", "MO_COUNT"]          # those that exist are used

args = argparse.Namespace(input_csv=CSV, outcome_correction=OUTCOME_CORRECTION, models=[1],
                          require_ddimer=False, fake_dates_for_testing=False)
with redirect_stdout(io.StringIO()):
    df, y, features, _ = pp.load_and_prepare(args)
    patients = pp.patient_ids(df)
    is_test, _, _, _ = pp.temporal_split(df["scan_date"], patients, 0.2)
is_test = np.asarray(is_test, dtype=bool)
yv = np.asarray(y).astype(bool)
vars_ = [v for v in VARS if v in df.columns]

with open(LABS_CSV, "r", encoding="utf-8-sig", errors="replace") as f:
    first = f.readline()
sep = ";" if first.count(";") > first.count(",") else ","
header = [c.strip().strip('"') for c in first.rstrip("\r\n").split(sep)]
use = [c for c in ["Pseudo_id", "OnderzoeksDatum", "OnderzoeksTijd", "MonsterId"] + vars_ if c in header]
labs = pd.read_csv(LABS_CSV, sep=sep, decimal="," if sep == ";" else ".", usecols=use, low_memory=False,
                   encoding="utf-8-sig", encoding_errors="replace")
labs["t"] = pd.to_datetime(labs["OnderzoeksDatum"].astype(str) + " " + labs["OnderzoeksTijd"].astype(str), errors="coerce")
for v in vars_:
    labs[v] = pd.to_numeric(labs[v], errors="coerce").where(lambda s: s > 0)     # zero = not measured

scans = pd.DataFrame({"scan": np.arange(len(df)), "Pseudo_id": df["Pseudo_id"].astype(str).to_numpy(),
                      "t0": pd.to_datetime(df["Startmoment_Beeldvorming"], errors="coerce").to_numpy()})
labs["Pseudo_id"] = labs["Pseudo_id"].astype(str)
j = scans.merge(labs[["Pseudo_id", "t"] + vars_], on="Pseudo_id", how="inner")
j["days_before"] = (j["t0"] - j["t"]).dt.total_seconds() / 86400
prior = j[(j["days_before"] >= MIN_DAYS) & (j["days_before"] <= MAX_DAYS)]
n_prior = prior.groupby("scan").size().reindex(range(len(df)), fill_value=0).to_numpy()

print("=" * 100)
print(f"Scans (pipeline selection): {len(df)}   PE {100 * yv.mean():.1f}%   ExtraCheck samples: {len(labs)}")
print(f"Earlier samples {MIN_DAYS}-{MAX_DAYS} days before the scan:")
for k in (1, 2, 3):
    m = n_prior >= k
    print(f"  at least {k}: {int(m.sum())} scans ({100 * m.mean():.1f}%)   PE with / without: "
          f"{100 * yv[m].mean():.1f}% / {100 * yv[~m].mean():.1f}%")
print(f"  median number of earlier samples among scans with any: {np.median(n_prior[n_prior > 0]):.0f}" if (n_prior > 0).any() else "  none")

rows = []
base = prior.groupby("scan")[vars_].median()
for v in vars_:
    now = pd.to_numeric(df[v], errors="coerce").to_numpy(dtype=float)
    b = base[v].reindex(range(len(df))).to_numpy(dtype=float)
    delta = now - b
    rel = (now / b - 1) * 100
    ok = ~np.isnan(delta)
    row = {"variable": v, "scans_with_baseline": int(ok.sum())}
    for name, x in [("absolute", now), ("delta", delta), ("relative_%", rel)]:
        tr, te = ok & ~is_test, ok & is_test
        a_tr, _ = uni_auc(yv[tr], x[tr])
        if np.isnan(a_tr):
            row[name] = "n/a"
            continue
        sign = 1.0 if a_tr >= 0.5 else -1.0
        a_te, _ = uni_auc(yv[te], sign * x[te])
        row[name] = f"{max(a_tr, 1 - a_tr):.3f} / {a_te:.3f}"
    rows.append(row)
print("\nUnivariable AUC (training / test) in the scans that have a baseline; absolute = current value in the same scans")
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
print("=" * 100)
print("Copy everything above and paste it in the chat (counts and AUCs only).")
