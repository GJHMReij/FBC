"""
Does the choice of FBC sample change the univariable AUC?  (Spyder, F5, on MyDRE; takes ~10-20 minutes)

For each variant (window 6/12/24/48 h x sample 'both' sides or only 'before' the scan) the cohort is rebuilt
(build_cohort.py), run through the model pipeline's selection and temporal split, and the univariable AUC of every
CBC/DIFF variable is computed (raw values, direction fixed on the TRAINING set).
Printed per variant: number of scans, PE %, best TRAINING AUC, the TEST AUC of that same variable, and the mean
training / test AUC of the 10 best variables. Choose the rule on the TRAINING columns; look at test once.
Output: results_rebuild/sweep/fbc_sweep_summary.csv (aggregates, no patient data).
"""
import io
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
import pe_pipeline as pp                              # noqa: E402
from univariable_auc import uni_auc                   # noqa: E402
from pe_model1_cbc_rf import AGE_COL, CREATININE_COL  # noqa: E402

OUTCOME_CORRECTION = r"C:\Users\Max.Reijers\Desktop\df_met_script8000.xlsx"
OUT = REPO / "results_rebuild" / "sweep"
OUT.mkdir(parents=True, exist_ok=True)
MODE = "panel"      # "window" = window 6/12/24/48 h x side (8 variants); "panel" = panel ranking 'complete' versus 'diff' at 48 h, both sides
if MODE == "window":
    VARIANTS = [(w, side, "complete") for w in (6, 12, 24, 48) for side in ("both", "before")]
else:
    VARIANTS = [(48, "both", "complete"), (48, "both", "diff")]
DROP = ["script8000", "Script_PE", "LE_definitief", "Handmatig", "Fouten_script_825", "Chronisch"]
PRELOAD_KEYS = ["Order", "Labs", "Labuitslag", "MedDiag", "Probleem", "Patient", "Labeled", "Deduce_ids"]

summary, preload, ids = [], None, {}
for window, side, panel in VARIANTS:
    tag = f"w{window}_{side}_{panel}"
    print(f"[{tag}] building ...", flush=True)
    folder = OUT / tag
    folder.mkdir(parents=True, exist_ok=True)
    init = {"OVERRIDE": {"FBC_WINDOW_H": window, "FBC_SIDE": side, "PANEL_RANK": panel, "OUT_DIR": folder}}
    if preload is not None:
        init["_PRELOAD"] = preload
    with redirect_stdout(io.StringIO()):
        g = runpy.run_path(str(HERE / "build_cohort.py"), init_globals=init)
    if preload is None:
        preload = {k: g[k] for k in PRELOAD_KEYS}
    coh_all = g["cohort"]
    ids[tag] = coh_all.set_index("BeeldvormingsonderzoekOrderId")["MonsterId"]
    cohort = g["cohort"].drop(columns=[c for c in DROP if c in g["cohort"].columns])
    csv = folder / "Cohort_for_models.csv"
    cohort.to_csv(csv, index=False)

    args = argparse.Namespace(input_csv=csv, outcome_correction=Path(OUTCOME_CORRECTION), models=[1],
                              require_ddimer=False, fake_dates_for_testing=False)
    with redirect_stdout(io.StringIO()):
        df, y, features, _ = pp.load_and_prepare(args)
        patients = pp.patient_ids(df)
        is_test, _, _, _ = pp.temporal_split(df["scan_date"], patients, 0.2)
    is_test = np.asarray(is_test, dtype=bool)
    yv = np.asarray(y).astype(bool)
    cbc = [f for f in features[1] if f not in ("sex_enc", AGE_COL, CREATININE_COL)]
    feats = cbc + [f for f in features[2] if f not in features[1]]
    rows = []
    for f in feats:
        if f not in df.columns:
            continue
        x = pd.to_numeric(df[f], errors="coerce").to_numpy(dtype=float)
        a_tr, _ = uni_auc(yv[~is_test], x[~is_test])
        if np.isnan(a_tr):
            continue
        sign = 1.0 if a_tr >= 0.5 else -1.0
        a_te, _ = uni_auc(yv[is_test], sign * x[is_test])
        rows.append((f, max(a_tr, 1 - a_tr), a_te))
    r = pd.DataFrame(rows, columns=["feature", "auc_train", "auc_test"]).sort_values("auc_train", ascending=False)
    top = r.head(10)
    summary.append({"variant": tag, "window_h": window, "side": side, "panel": panel,
                    "median_abs_h": round(float(coh_all["abs_delta_uur"].median()), 1),
                    "pct_DIFF": round(100 * coh_all["Discrete"].astype(str).str.contains("DIFF").mean(), 1), "scans": len(df), "PE_%": round(100 * yv.mean(), 1),
                    "train_n": int((~is_test).sum()), "test_n": int(is_test.sum()),
                    "best_train_auc": round(r["auc_train"].iloc[0], 3), "best_feature": r["feature"].iloc[0],
                    "its_test_auc": round(r["auc_test"].iloc[0], 3),
                    "top10_mean_train": round(top["auc_train"].mean(), 3), "top10_mean_test": round(top["auc_test"].mean(), 3),
                    "n_test_ge_0.55": int((r["auc_test"] >= 0.55).sum())})
    print(f"[{tag}] scans {len(df)}, best train AUC {summary[-1]['best_train_auc']} ({summary[-1]['best_feature']}), "
          f"top10 train/test {summary[-1]['top10_mean_train']}/{summary[-1]['top10_mean_test']}", flush=True)

res = pd.DataFrame(summary)
res.to_csv(OUT / f"fbc_sweep_summary_{MODE}.csv", index=False)
pd.set_option("display.width", 250)
print("\n" + "=" * 100)
print(res.drop(columns=["variant"]).to_string(index=False))
print("=" * 100)
if MODE == "panel" and len(ids) == 2:
    a, b = list(ids.values())
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")
    print(f"Same FBC sample with 'complete' and 'diff': {int((j['a'] == j['b']).sum())} of {len(j)} scans ({100 * (j['a'] == j['b']).mean():.1f}%)")
print("Choose the rule on the TRAINING columns (best_train_auc, top10_mean_train) and look at the test columns once.")
print(f"Saved: {OUT / ('fbc_sweep_summary_' + MODE + '.csv')}   Copy the table above and paste it in the chat.")
