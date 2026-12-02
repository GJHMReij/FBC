"""
Do CRP, hs-troponin T and NT-proBNP carry signal for PE, and do they add anything beyond D-dimer?
(Spyder, F5, on MyDRE; counts / AUCs only, no patient data.)  Run build_cohort.py and make_model_input.py first.

Per lab: availability, PE prevalence among scans WITH vs WITHOUT the lab (selection!), univariable AUC in training and
test (direction fixed on the training set), and for comparison the D-dimer AUC in the SAME scans.
Same selection and temporal split as the model pipeline.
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
from pe_model2_cbc_diff_rf import D_DIMER_VALUE_COL   # noqa: E402

CSV = Path(r"C:\Users\Max.Reijers\Desktop\Analyse 2-12\rebuild_output\Cohort_rebuild_for_models.csv")
OUTCOME_CORRECTION = Path(r"C:\Users\Max.Reijers\Desktop\df_met_script8000.xlsx")
LABS = ["CRP", "troponine_hs", "ntprobnp"]

args = argparse.Namespace(input_csv=CSV, outcome_correction=OUTCOME_CORRECTION, models=[1],
                          require_ddimer=False, fake_dates_for_testing=False)
with redirect_stdout(io.StringIO()):
    df, y, features, _ = pp.load_and_prepare(args)
    patients = pp.patient_ids(df)
    is_test, _, _, _ = pp.temporal_split(df["scan_date"], patients, 0.2)
is_test = np.asarray(is_test, dtype=bool)
yv = np.asarray(y).astype(bool)
dd = pd.to_numeric(df[D_DIMER_VALUE_COL], errors="coerce").to_numpy(dtype=float)


def auc_pair(x, mask):
    """training AUC (direction fixed), test AUC in that direction, for the scans in mask"""
    tr, te = mask & ~is_test, mask & is_test
    a_tr, _ = uni_auc(yv[tr], x[tr])
    if np.isnan(a_tr):
        return np.nan, np.nan, int(tr.sum()), int(te.sum())
    sign = 1.0 if a_tr >= 0.5 else -1.0
    a_te, _ = uni_auc(yv[te], sign * x[te])
    return max(a_tr, 1 - a_tr), a_te, int(tr.sum()), int(te.sum())


print("=" * 100)
print(f"Scans (pipeline selection): {len(df)}   PE {100 * yv.mean():.1f}%   train {int((~is_test).sum())}   test {int(is_test.sum())}")
rows = []
for lab in LABS:
    if lab not in df.columns:
        print(f"{lab}: column not in the cohort (rebuild first)")
        continue
    x = pd.to_numeric(df[lab], errors="coerce").to_numpy(dtype=float)
    has = ~np.isnan(x)
    a_tr, a_te, n_tr, n_te = auc_pair(x, has)
    both = has & ~np.isnan(dd)
    d_tr, d_te, _, _ = auc_pair(dd, both)
    l_tr, l_te, nb_tr, nb_te = auc_pair(x, both)
    # is the fact that the lab was measured informative?
    m_tr, m_te, _, _ = auc_pair(has.astype(float), np.ones(len(df), bool))
    rows.append({"lab": lab, "available_%": round(100 * has.mean(), 1), "PE_%_with": round(100 * yv[has].mean(), 1),
                 "PE_%_without": round(100 * yv[~has].mean(), 1), "n_train": n_tr, "n_test": n_te,
                 "AUC_train": round(a_tr, 3), "AUC_test": round(a_te, 3),
                 "both_with_Ddimer_n": int(both.sum()), "lab_AUC_test_there": round(l_te, 3),
                 "Ddimer_AUC_train_there": round(d_tr, 3), "Ddimer_AUC_test_there": round(d_te, 3),
                 "measured_indicator_AUC_test": round(m_te, 3)})
res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(res.T.to_string(header=False))
print("=" * 100)
print("lab_AUC_test_there / Ddimer_AUC_test_there: AUC in the scans that have BOTH the lab and a D-dimer.")
print("measured_indicator_AUC_test: how well 'was the lab measured at all' predicts PE (selection effect).")
print("Copy everything above and paste it in the chat (aggregates only).")
