"""
All numbers for the flowchart of the REBUILT cohort in one block (Spyder, F5, on MyDRE; counts only).

Part 1: the build steps (from Cohort_rebuild_flow_counts.csv written by build_cohort.py).
Part 2: the pipeline selection (outcome, outpatients, D-dimer, date, sex/age) for Models 1/2 (all scans) and
        Models 3/4 (scans with a D-dimer), plus training / test with PE counts.
Every exclusion is shown as 'previous step minus this step'. Saved as results_rebuild/flowchart_rebuild_numbers.json.
"""
import argparse
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import pe_pipeline as pp  # noqa: E402

BASE = Path(r"C:\Users\Max.Reijers\Desktop\Analyse 2-12\rebuild_output")
FLOW_CSV = BASE / "Cohort_rebuild_flow_counts.csv"
CSV = BASE / "Cohort_rebuild_for_models.csv"
OUTCOME_CORRECTION = Path(r"C:\Users\Max.Reijers\Desktop\df_met_script8000.xlsx")
OUT = REPO / "results_rebuild"
OUT.mkdir(parents=True, exist_ok=True)
result = {}


def show(label, n, prev=None):
    exc = "" if prev is None else f"   excluded {prev - n}"
    print(f"  {label:<78}{n:>7}{exc}")


print("=" * 110)
print("PART 1: BUILD (orders -> cohort)")
flow = pd.read_csv(FLOW_CSV)
prev = None
rows = []
for step, n_scans, n_pat in flow[["step", "n_scans", "n_patients"]].itertuples(index=False):
    show(f"{step}   [patients {n_pat}]", int(n_scans), prev)
    rows.append({"step": step, "scans": int(n_scans), "patients": int(n_pat)})
    prev = int(n_scans) if "FINAL" not in step else prev
result["build"] = rows


def pipeline(models, require_ddimer):
    args = argparse.Namespace(input_csv=CSV, outcome_correction=OUTCOME_CORRECTION, models=models,
                              require_ddimer=require_ddimer, fake_dates_for_testing=False)
    with redirect_stdout(io.StringIO()):
        df, y, _, _ = pp.load_and_prepare(args)
        patients = pp.patient_ids(df)
        is_test, _, n_both, _ = pp.temporal_split(df["scan_date"], patients, 0.2)
    return df, np.asarray(y).astype(bool), patients, np.asarray(is_test, dtype=bool), df.attrs["selection"]


for title, models, req in [("MODELS 1 AND 2: all scans", [1], False), ("MODELS 3 AND 4: scans with a D-dimer", [3], True)]:
    df, y, patients, is_test, sel = pipeline(models, req)
    print("=" * 110)
    print(f"PART 2: PIPELINE SELECTION - {title}")
    n = sel["n_read"]
    show("scans in the cohort file", n)
    steps = [("after the outcome correction (no match or not assessable removed)", sel["n_after_outcome_correction"]),
             ("after removing scans without a Ja/Nee outcome", sel["n_after_outcome"])]
    cur = sel["n_after_outcome"] - sel.get("n_outpatient", 0)
    steps.append(("after excluding outpatient scans", cur))
    if require_ddimer:
        cur -= sel.get("n_no_ddimer", 0)
        steps.append(("after excluding scans without a D-dimer", cur))
    cur -= sel.get("n_bad_date", 0)
    steps.append(("after excluding scans without a valid date", cur))
    cur -= sel.get("n_bad_sex_age", 0)
    steps.append(("after excluding missing/unknown sex or age = FINAL", cur))
    prev = n
    for label, v in steps:
        show(label, v, prev)
        prev = v
    assert cur == sel["n_final"] == len(df), f"inconsistent counts: {cur} {sel['n_final']} {len(df)}"
    tr, te = ~is_test, is_test
    print(f"  patients: {patients.nunique()}   PE: {int(y.sum())} ({100 * y.mean():.1f}%)")
    print(f"  training {int(tr.sum())} scans, {int(y[tr].sum())} PE ({100 * y[tr].mean():.1f}%)    "
          f"test {int(te.sum())} scans, {int(y[te].sum())} PE ({100 * y[te].mean():.1f}%)")
    result[title] = {"selection": {k: int(v) for k, v in sel.items()}, "steps": [(l, int(v)) for l, v in steps],
                     "patients": int(patients.nunique()), "pe": int(y.sum()),
                     "train": [int(tr.sum()), int(y[tr].sum())], "test": [int(te.sum()), int(y[te].sum())]}
print("=" * 110)
with open(OUT / "flowchart_rebuild_numbers.json", "w") as f:
    json.dump(result, f, indent=1)
print(f"Saved {OUT / 'flowchart_rebuild_numbers.json'}")
print("Copy everything above and paste it in the chat (counts only).")
