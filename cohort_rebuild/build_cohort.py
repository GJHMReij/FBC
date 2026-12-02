"""
Rebuild the PE-FBC cohort from the raw RDP CSV files, entirely in Python (Spyder, F5). Run on MyDRE.

Same logic and column names as Analyse_PE_FBC_rebuild.R / Analyse_PE_FBC_april.R, so the model scripts can use the
output (--input-csv Cohort_rebuild.csv). Separate from the main analysis: nothing in the model scripts is changed.

Input folder (dialog opens): BloodcountsPE_*.csv, LABELEN CT_thorax_contrast_met_verslag.xlsx, df_met_script8000.xlsx
Output (folder rebuild_output inside the input folder):
  Cohort_rebuild.csv               patient data - stays on MyDRE
  Cohort_rebuild_flow_counts.csv   counts per step (aggregates only)
After running, `cohort` (and `flow`) appear in the Variable Explorer. The printed output is counts only.
"""
import re
import tkinter as tk
from tkinter import filedialog
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------- SETTINGS -----------------------------------
IN_DIR = r"C:\Users\Max.Reijers\Desktop\Analyse 2-12"   # None = a folder dialog opens
OUT_DIR = None           # None = <IN_DIR>/rebuild_output
FBC_WINDOW_H = 48        # FBC sample within this many hours of the scan
DDIMER_WINDOW_H = 48     # D-dimer within this many hours (original R script: 50)
CREAT_WINDOW_H = 48
PE_WINDOW_DAYS = 90      # I26 diagnosis within +/- this many days of the scan
MIN_GAP_DAYS = 30        # minimum days between scans of the same patient
PANEL_RANK = "complete"  # best FBC panel per scan: "complete" = most complete panel first (original: with RET/PLT-F/WPC before CBC+DIFF); "diff" = any panel with a differential first, then CBC only (RET/PLT-F/WPC are not used by the models)
TIE_BREAK = "nearest"   # best FBC panel per scan; ties: "nearest" = closest in time (deterministic), "file_order" = first row in the file (original script)
GAP_MODE = "previous"    # "previous" = gap to the previous scan in the series (original script)
                         # "kept"     = gap to the last scan that was KEPT (strictly "at least 1 month apart")
SCAN_TYPES = ["CTA LONGEMBOLIE", "CT THORAX MET CONTRAST"]
ASSAY_SWITCH = pd.Timestamp("2020-03-03")   # VUmc Tinaquant before, Innovance after (AMC always Innovance)
RANK_DISCRETE = ["CBC+DIFF+RET+PLT-F+WPC", "CBC+DIFF+RET+PLT-F", "CBC+DIFF+RET+WPC", "CBC+DIFF+PLT-F+WPC",
                 "CBC+DIFF+RET", "CBC+DIFF+PLT-F", "CBC+DIFF+WPC", "CBC+DIFF", "CBC+RET+PLT-F", "CBC+RET",
                 "CBC+PLT-F", "CBC", "FREE SELECT+PLT-F", "FREE SELECT+WPC", "FREE SELECT"]
FBC_SIDE = "both"        # "both" = FBC before or after the scan; "before" = only samples taken before (or at) the scan
EXTRA_LAB_WINDOW_H = 24  # CRP / troponin / NT-proBNP: nearest result within this many hours ...
EXTRA_LAB_SIDE = "before"  # ... "before" = only BEFORE or at the scan (avoids labs ordered because of the PE diagnosis); "both" = either side
EXTRA_LABS = {           # column name: (Bepaling names, expected unit)
    "CRP": (["CRP", "CRP (CRPR)"], "mg/L"),
    "troponine_hs": (["TroponineT hs", "Troponine T hs"], "ng/L"),   # hs-troponin T only (older non-hs assay in ug/L is not used)
    "ntprobnp": (["NT-proBNP", "NT-Pro BNP (EBNP)"], "ng/L"),
}
# -----------------------------------------------------------------------------
# settings can be overridden by sweep_fbc_window.py (it runs this file with runpy and a dict OVERRIDE)
for _k, _v in globals().get("OVERRIDE", {}).items():
    globals()[_k] = _v

if IN_DIR is None:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    IN_DIR = filedialog.askdirectory(title="Folder with the BloodcountsPE_*.csv files")
    root.destroy()
IN_DIR = Path(IN_DIR)
OUT_DIR = Path(OUT_DIR) if OUT_DIR else IN_DIR / "rebuild_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("Input folder: ", IN_DIR)
print("Output folder:", OUT_DIR)


def find_file(pattern):
    hits = [p for p in IN_DIR.iterdir() if re.search(pattern, p.name, re.I)]
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected exactly one file matching '{pattern}' in {IN_DIR}, found {len(hits)}")
    return hits[0]


def read_auto(pattern):
    f = find_file(pattern)
    for enc in ("utf-8-sig", "latin-1"):      # utf-8-sig removes a BOM at the start of the first column name
        try:
            with open(f, "r", encoding=enc) as fh:
                first = fh.readline()
            sep = ";" if first.count(";") > first.count(",") else ","
            df = pd.read_csv(f, sep=sep, decimal="," if sep == ";" else ".", encoding=enc, low_memory=False)
            df.columns = [str(c).replace("\ufeff", "").strip().strip('"').strip() for c in df.columns]
            if "BeeldvormingsonderzoekOrderId" not in df.columns and "BeeldvormingsonderzoekOrder_PK" in df.columns:
                df = df.rename(columns={"BeeldvormingsonderzoekOrder_PK": "BeeldvormingsonderzoekOrderId"})
                print("  (column BeeldvormingsonderzoekOrder_PK used as BeeldvormingsonderzoekOrderId)")
            print(f"Read {f.name}: {len(df)} rows (sep '{sep}', {enc})")
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot read {f}")


flow = []


def log_n(label, df):
    n_p = df["Pseudo_id"].nunique() if "Pseudo_id" in df.columns else None
    flow.append((label, len(df), n_p))
    print(f"{label:<70} scans = {len(df):>6}   patients = {n_p}")


def dt(series):
    out = pd.to_datetime(series, errors="coerce")
    return out


def nearest(df, keys, absdelta):
    """Per key group, the row with the smallest absolute delta (NaN last); the first row wins ties."""
    return (df.assign(_a=absdelta).sort_values("_a", kind="stable", na_position="last")
              .drop_duplicates(subset=keys, keep="first").drop(columns="_a").sort_index())


# --------------------------------- LOAD -------------------------------------
if "_PRELOAD" in globals():     # tables already loaded by sweep_fbc_window.py
    Order, Labs, Labuitslag, MedDiag, Probleem, Patient, Labeled, Deduce_ids = (
        _PRELOAD[k] for k in ["Order", "Labs", "Labuitslag", "MedDiag", "Probleem", "Patient", "Labeled", "Deduce_ids"])
else:
    Order = read_auto(r"^BloodcountsPE_Beeldvormingsonderzoek.*\.csv$")
    Labs = read_auto(r"^BloodcountsPE_LabFullBloodCount_ExtraCheck\.csv$")
    Labuitslag = read_auto(r"^BloodcountsPE_Labuitslag\.csv$")
    MedDiag = read_auto(r"^BloodcountsPE_MedischeDiagnose\.csv$")
    Probleem = read_auto(r"^BloodcountsPE_Probleemlijst\.csv$")
    Patient = read_auto(r"^BloodcountsPE_Patient_UitgifteSelectie\.csv$")
    Deduce = read_auto(r"^BloodcountsPE_DeDuceNotitie.*\.csv$")
    Labeled = pd.read_excel(find_file(r"^LABELEN.*\.xlsx$"))
    Labeled.columns = [str(c).strip() for c in Labeled.columns]
    if "BeeldvormingsonderzoekOrderId" not in Labeled.columns and "BeeldvormingsonderzoekOrder_PK" in Labeled.columns:
        Labeled = Labeled.rename(columns={"BeeldvormingsonderzoekOrder_PK": "BeeldvormingsonderzoekOrderId"})

    # check all required columns at once (column NAMES only are shown, no patient data)
    REQUIRED = {
        "Order": (Order, ["BeeldvormingsonderzoekOrderId", "Pseudo_id", "Orderopdracht", "Startmoment"]),
        "Labs (ExtraCheck)": (Labs, ["Pseudo_id", "OnderzoeksDatum", "OnderzoeksTijd", "MonsterId", "Discrete"]),
        "Labuitslag": (Labuitslag, ["Pseudo_id", "Bepaling", "MateriaalAfnameDatumTijd", "UitslagNumeriek"]),
        "MedischeDiagnose": (MedDiag, ["Pseudo_id", "DiagnoseCode", "DiagnoseContactDatum"]),
        "Probleemlijst": (Probleem, ["Pseudo_id", "DiagnoseCode", "Constateringsdatum"]),
        "Patient_UitgifteSelectie": (Patient, ["Pseudo_id", "MonsterId", "Geslacht"]),
        "DeDuce": (Deduce, ["BeeldvormingsonderzoekOrderId"]),
        "LABELEN (xlsx)": (Labeled, ["BeeldvormingsonderzoekOrderId"]),
    }
    problems = []
    for name, (frame, cols) in REQUIRED.items():
        miss = [c for c in cols if c not in frame.columns]
        if miss:
            problems.append(f"{name}: missing {miss}\n    columns found (first 60): {list(frame.columns)[:60]}")
    if problems:
        raise KeyError("Required columns missing:\n  " + "\n  ".join(problems))
    Deduce_ids = Deduce[["BeeldvormingsonderzoekOrderId"]]   # report text not kept
    del Deduce

# ------------------------------ COHORT SELECTION -----------------------------
log_n("All imaging orders in the extract", Order)
ct = Order[Order["Orderopdracht"].isin(SCAN_TYPES)].copy()
ct["Startmoment"] = dt(ct["Startmoment"])
log_n("CTPA or CT thorax with contrast", ct)

Labs["lab_dt"] = dt(Labs["OnderzoeksDatum"].astype(str) + " " + Labs["OnderzoeksTijd"].astype(str))
print("FBC rows with an unreadable date/time:", int(Labs["lab_dt"].isna().sum()))

pairs = ct[["BeeldvormingsonderzoekOrderId", "Pseudo_id", "Startmoment"]].merge(
    Labs[["Pseudo_id", "lab_dt"]], on="Pseudo_id")
_gap = pairs["lab_dt"] - pairs["Startmoment"]
pairs = pairs[(_gap.abs() <= pd.Timedelta(hours=FBC_WINDOW_H)) & ((_gap <= pd.Timedelta(0)) if FBC_SIDE == "before" else True)]
ct = ct[ct["BeeldvormingsonderzoekOrderId"].isin(pairs["BeeldvormingsonderzoekOrderId"])]
del pairs
log_n(f"With an FBC sample within {FBC_WINDOW_H} h ({FBC_SIDE})", ct)

ct = ct[ct["BeeldvormingsonderzoekOrderId"].isin(Deduce_ids["BeeldvormingsonderzoekOrderId"])]
log_n("With a DeDuce report", ct)

first_col = Labeled.columns[0]
pe_question_ids = Labeled.loc[Labeled[first_col] == 1, "BeeldvormingsonderzoekOrderId"]
print("Manually labelled CT thorax with PE question:", len(pe_question_ids))
ct = ct[ct["BeeldvormingsonderzoekOrderId"].isin(pe_question_ids) | (ct["Orderopdracht"] == "CTA LONGEMBOLIE")]
log_n("CTPA, or CT thorax with contrast and a PE question", ct)
print(ct["Orderopdracht"].value_counts())

ct = ct.sort_values(["Pseudo_id", "Startmoment"], kind="stable").reset_index(drop=True)
if GAP_MODE == "previous":
    gap = ct.groupby("Pseudo_id")["Startmoment"].diff().dt.total_seconds() / 86400
    keep = gap.isna() | (gap > MIN_GAP_DAYS)
else:
    keep = pd.Series(False, index=ct.index)
    last = {}
    for i, (pid, t) in enumerate(zip(ct["Pseudo_id"], ct["Startmoment"])):
        if pid not in last or (t - last[pid]).total_seconds() / 86400 > MIN_GAP_DAYS:
            keep.iloc[i] = True
            last[pid] = t
ct = ct[keep].reset_index(drop=True)
log_n(f"One scan per patient or > {MIN_GAP_DAYS} days apart (gap mode: {GAP_MODE})", ct)

# ------------------------------ LINK FBC TO SCAN -----------------------------
ct["scan_id"] = np.arange(1, len(ct) + 1)
cohort = Labs.merge(ct, on="Pseudo_id", suffixes=(".x", ".y"))
cohort["delta_uur"] = (cohort["lab_dt"] - cohort["Startmoment"]).dt.total_seconds() / 3600
cohort["abs_delta_uur"] = cohort["delta_uur"].abs()
cohort["rangorde_discrete"] = cohort["Discrete"].map({k: i + 1 for i, k in enumerate(RANK_DISCRETE)})
if PANEL_RANK == "diff":
    _d = cohort["Discrete"].astype(str)
    cohort["rangorde_discrete"] = np.where(cohort["rangorde_discrete"].isna(), np.nan,
                                           np.where(_d.str.contains("DIFF"), 1, np.where(_d.str.startswith("CBC"), 2, 3)))
cohort = cohort[(cohort["abs_delta_uur"] <= FBC_WINDOW_H) & ((cohort["delta_uur"] <= 0) if FBC_SIDE == "before" else True)]
cohort = nearest(cohort, ["MonsterId"], cohort["abs_delta_uur"])            # each FBC to one scan only
order_cols = ["rangorde_discrete", "abs_delta_uur"] if TIE_BREAK == "nearest" else ["rangorde_discrete"]
cohort = (cohort.sort_values(order_cols, kind="stable", na_position="last")   # best FBC per scan (panel rank, then nearest in time)
                .drop_duplicates(subset="scan_id", keep="first").sort_index().reset_index(drop=True))
log_n("Scans with a linked FBC (analysis cohort before outcome)", cohort)

# -------------------------------- OUTCOME (ICD-10 I26) -----------------------
W = pd.Timedelta(days=PE_WINDOW_DAYS)


def pe_source(cohort, tab, date_col, out_col):
    tab = tab[tab["DiagnoseCode"].astype(str).str.match(r"^I26")].copy()
    tab["dx_date"] = dt(tab[date_col])
    keys = cohort[["Pseudo_id", "Startmoment"]].drop_duplicates()
    m = keys.merge(tab[["Pseudo_id", "dx_date"]], on="Pseudo_id", how="left")
    m["hit"] = m["dx_date"].notna() & (m["dx_date"] >= m["Startmoment"] - W) & (m["dx_date"] <= m["Startmoment"] + W)
    flag = m.groupby(["Pseudo_id", "Startmoment"], as_index=False)["hit"].any()
    flag[out_col] = np.where(flag["hit"], "Ja", "Nee")
    return cohort.merge(flag.drop(columns="hit"), on=["Pseudo_id", "Startmoment"], how="left")


cohort = pe_source(cohort, Probleem, "Constateringsdatum", "PE_Probleemlijst")
cohort = pe_source(cohort, MedDiag, "DiagnoseContactDatum", "PE_Medische_diagnose")
cohort["PE_according_to_all_sources"] = np.where(
    (cohort["PE_Probleemlijst"] == "Ja") | (cohort["PE_Medische_diagnose"] == "Ja"), "Ja", "Nee")
front = ["PE_according_to_all_sources", "PE_Medische_diagnose", "PE_Probleemlijst"]
cohort = cohort[front + [c for c in cohort.columns if c not in front]]
print("\nPE per source (ICD-10, aggregates):")
print(pd.crosstab(cohort["PE_Probleemlijst"], cohort["PE_Medische_diagnose"], dropna=False))

so = Order[["BeeldvormingsonderzoekOrderId", "Startmoment"]].drop_duplicates("BeeldvormingsonderzoekOrderId")
so = so.rename(columns={"Startmoment": "Startmoment_Beeldvorming"})
so["Startmoment_Beeldvorming"] = dt(so["Startmoment_Beeldvorming"])
cohort = cohort.merge(so, on="BeeldvormingsonderzoekOrderId", how="left")

# --------------------------------- D-DIMER -----------------------------------
dd = Labuitslag[Labuitslag["Bepaling"] == "D-dimeren"].copy()
dd["MateriaalAfnameDatumTijd"] = dt(dd["MateriaalAfnameDatumTijd"])
dd_cols = ["Pseudo_id", "MateriaalAfnameDatumTijd", "UitslagNumeriek"] + (["AanvragendeZiekenhuisLocatie"] if "AanvragendeZiekenhuisLocatie" in dd.columns else [])
dd = dd[dd_cols].rename(columns={"UitslagNumeriek": "D_dimeer_val", "AanvragendeZiekenhuisLocatie": "D_dimeer_locatie"})
dd["D_dimeer_val"] = pd.to_numeric(dd["D_dimeer_val"], errors="coerce")
cohort = cohort.merge(dd, on="Pseudo_id", how="left")
cohort["delta_uur_d_dimer"] = (cohort["MateriaalAfnameDatumTijd"] - cohort["Startmoment_Beeldvorming"]).dt.total_seconds() / 3600
cohort = nearest(cohort, ["Pseudo_id", "Startmoment_Beeldvorming"], cohort["delta_uur_d_dimer"].abs()).reset_index(drop=True)
cohort["d_dimeer48H"] = np.where(cohort["delta_uur_d_dimer"].abs() <= DDIMER_WINDOW_H, cohort["D_dimeer_val"], np.nan)
front = ["d_dimeer48H", "delta_uur_d_dimer"]
cohort = cohort[front + [c for c in cohort.columns if c not in front]]

# ---------------------------------- AGE --------------------------------------
cohort = cohort.drop(columns=[c for c in ["LeefJaarBijBeeldvorming", "LeefMaandBijBeeldvorming", "LeefJaarBijOpname",
                                          "LeefMaandBijOpname", "OpnameMoment", "leeftijd"] if c in cohort.columns])
if {"LeefJaarBijBeeldvorming", "LeefMaandBijBeeldvorming"} <= set(Patient.columns):
    age = Patient[["MonsterId", "LeefJaarBijBeeldvorming", "LeefMaandBijBeeldvorming"]].drop_duplicates("MonsterId")
    cohort = cohort.merge(age, on="MonsterId", how="left")
    cohort["leeftijd"] = cohort["LeefJaarBijBeeldvorming"] + cohort["LeefMaandBijBeeldvorming"] / 12
    print("Age: age at imaging from Patient_UitgifteSelectie")
else:
    # this delivery only has the age at ADMISSION: age at imaging = age at admission + time from admission to scan
    need = ["MonsterId", "LeefJaarBijOpname", "LeefMaandBijOpname", "OpnameMoment"]
    miss = [c for c in need if c not in Patient.columns]
    if miss:
        raise KeyError(f"Patient_UitgifteSelectie: no age columns found (missing {miss}); columns: {list(Patient.columns)}")
    age = Patient[need].drop_duplicates("MonsterId").copy()
    age["OpnameMoment"] = dt(age["OpnameMoment"])
    cohort = cohort.merge(age, on="MonsterId", how="left")
    age_adm = pd.to_numeric(cohort["LeefJaarBijOpname"], errors="coerce") + pd.to_numeric(cohort["LeefMaandBijOpname"], errors="coerce") / 12
    shift_y = (cohort["Startmoment_Beeldvorming"] - cohort["OpnameMoment"]).dt.total_seconds() / (365.25 * 86400)
    cohort["leeftijd"] = age_adm + shift_y.fillna(0)
    print("Age: DERIVED = age at admission + time from admission to scan (this delivery has no age at imaging)")
    print(f"  scans with age: {int(cohort['leeftijd'].notna().sum())} of {len(cohort)}; "
          f"with an admission time (shift applied): {int(shift_y.notna().sum())}; "
          f"median |shift| years = {shift_y.abs().median():.2f}, 95th percentile = {shift_y.abs().quantile(0.95):.2f}")

# fallback for scans whose FBC sample (MonsterId) is not in Patient_UitgifteSelectie: estimate the patient's birth date
# from ALL admission rows of the same patient (admission time - age at admission) and use it for the age at imaging
if "LeefJaarBijOpname" in Patient.columns and "OpnameMoment" in Patient.columns:
    pr = Patient[["Pseudo_id", "LeefJaarBijOpname", "LeefMaandBijOpname", "OpnameMoment"]].copy()
    pr["age_adm"] = pd.to_numeric(pr["LeefJaarBijOpname"], errors="coerce") + pd.to_numeric(pr["LeefMaandBijOpname"], errors="coerce") / 12
    pr["OpnameMoment"] = dt(pr["OpnameMoment"])
    pr = pr.dropna(subset=["age_adm", "OpnameMoment"])
    pr["birth_ns"] = (pr["OpnameMoment"] - pd.to_timedelta(pr["age_adm"] * 365.25, unit="D")).astype("int64")
    birth = pd.to_datetime(pr.groupby("Pseudo_id")["birth_ns"].median()).rename("birth_est")
    miss_before = int(cohort["leeftijd"].isna().sum())
    cohort = cohort.merge(birth, left_on="Pseudo_id", right_index=True, how="left")
    fill = cohort["leeftijd"].isna() & cohort["birth_est"].notna()
    cohort.loc[fill, "leeftijd"] = (cohort.loc[fill, "Startmoment_Beeldvorming"] - cohort.loc[fill, "birth_est"]).dt.total_seconds() / (365.25 * 86400)
    cohort = cohort.drop(columns="birth_est")
    print(f"Age fallback via the patient's other admission rows: {miss_before} missing before, {int(fill.sum())} filled, "
          f"{int(cohort['leeftijd'].isna().sum())} still missing")

# -------------------------------- CREATININE ----------------------------------
cr = Labuitslag[Labuitslag["Bepaling"] == "Kreatinine"][["Pseudo_id", "MateriaalAfnameDatumTijd", "UitslagNumeriek"]].copy()
cr = cr.rename(columns={"UitslagNumeriek": "creatinine"})
cr["creatinine"] = pd.to_numeric(cr["creatinine"], errors="coerce")
cr["MateriaalAfnameDatumTijd"] = dt(cr["MateriaalAfnameDatumTijd"])
cr = cr.dropna(subset=["creatinine", "MateriaalAfnameDatumTijd"])
cc = cohort[["Pseudo_id", "Startmoment_Beeldvorming"]].drop_duplicates().merge(cr, on="Pseudo_id", how="left")
cc["delta_uur_creat"] = (cc["MateriaalAfnameDatumTijd"] - cc["Startmoment_Beeldvorming"]).dt.total_seconds() / 3600
cc = cc[cc["delta_uur_creat"].abs() <= CREAT_WINDOW_H]
cc = nearest(cc, ["Pseudo_id", "Startmoment_Beeldvorming"], cc["delta_uur_creat"].abs())
cohort = cohort.drop(columns=[c for c in ["creatinine", "delta_uur_creat"] if c in cohort.columns])
cohort = cohort.merge(cc[["Pseudo_id", "Startmoment_Beeldvorming", "creatinine", "delta_uur_creat"]],
                      on=["Pseudo_id", "Startmoment_Beeldvorming"], how="left")

# ------------------------- EXTRA LABS (CRP, hs-troponin T, NT-proBNP) -----------------------
bnorm = Labuitslag["Bepaling"].astype(str).str.strip().str.lower()
for col, (names, unit) in EXTRA_LABS.items():
    lab_ = Labuitslag[bnorm.isin([n.lower() for n in names])].copy()
    units = lab_["UitslagEenheid"].astype(str).str.strip()
    print(f"{col}: units in the data (counts): {dict(units.value_counts())}")
    lab_ = lab_[units.str.lower() == unit.lower()].copy()
    lab_["t"] = dt(lab_["MateriaalAfnameDatumTijd"])
    lab_["v"] = pd.to_numeric(lab_["UitslagNumeriek"], errors="coerce")
    lab_ = lab_.dropna(subset=["t", "v"])
    jj = cohort[["Pseudo_id", "Startmoment_Beeldvorming"]].drop_duplicates().merge(lab_[["Pseudo_id", "t", "v"]], on="Pseudo_id", how="left")
    jj["dh"] = (jj["t"] - jj["Startmoment_Beeldvorming"]).dt.total_seconds() / 3600
    ok = jj["dh"].abs() <= EXTRA_LAB_WINDOW_H
    if EXTRA_LAB_SIDE == "before":
        ok = ok & (jj["dh"] <= 0)
    jj = nearest(jj[ok], ["Pseudo_id", "Startmoment_Beeldvorming"], jj.loc[ok, "dh"].abs())
    jj = jj.rename(columns={"v": col, "dh": col + "_delta_uur"})[["Pseudo_id", "Startmoment_Beeldvorming", col, col + "_delta_uur"]]
    cohort = cohort.drop(columns=[c for c in [col, col + "_delta_uur"] if c in cohort.columns]).merge(
        jj, on=["Pseudo_id", "Startmoment_Beeldvorming"], how="left")
    print(f"  {col}: available for {int(cohort[col].notna().sum())} of {len(cohort)} scans ({100 * cohort[col].notna().mean():.1f}%)")

# ----------------------------- D-DIMER ASSAY ----------------------------------
# NaN when the scan has no D-dimer (the original R script labelled those "Siemens Innovance").
# hospital where the D-dimer was requested (from the D-dimer record itself); the original script used the Order table's hospital column
loc_col = "D_dimeer_locatie" if "D_dimeer_locatie" in cohort.columns else ("AanvragendeZiekenhuisLocatie" if "AanvragendeZiekenhuisLocatie" in cohort.columns else None)
if loc_col is None:
    raise KeyError("No hospital column for the D-dimer assay (D_dimeer_locatie / AanvragendeZiekenhuisLocatie)")
print(f"D-dimer assay uses column '{loc_col}'; values (counts):")
print(cohort[loc_col].astype(str).value_counts(dropna=False).to_string())
t_dd = cohort["MateriaalAfnameDatumTijd"]
vumc_old = (cohort[loc_col].astype(str).str.upper().str.strip() == "VUMC") & (t_dd < ASSAY_SWITCH) if loc_col else False
cohort["D_dimer_assay"] = np.where(t_dd.isna(), None, np.where(vumc_old, "VUmc Tinaquant", "Siemens Innovance"))

# ----------------------------------- SEX --------------------------------------
sx = Patient[Patient["Geslacht"].notna() & (Patient["Geslacht"].astype(str).str.strip() != "")]
cnt = sx.groupby(["Pseudo_id", "Geslacht"]).size().reset_index(name="n")
print("Patients with conflicting sex values:", int((cnt.groupby("Pseudo_id").size() > 1).sum()), "(most frequent value is used)")
sex = cnt.sort_values("n", ascending=False, kind="stable").drop_duplicates("Pseudo_id")[["Pseudo_id", "Geslacht"]]
cohort = cohort.drop(columns=[c for c in ["Sex", "Geslacht"] if c in cohort.columns]).merge(sex, on="Pseudo_id", how="left")

# ------------------------ DEFINITIVE OUTCOME (manual + script) ----------------
corr = pd.read_excel(find_file(r"^df_met_script8000.*\.xlsx$"))
corr.columns = [str(c).strip() for c in corr.columns]
keep_cols = [c for c in ["BeeldvormingsonderzoekOrderId", "script8000", "Script_PE", "LE_definitief",
                         "Handmatig", "Fouten_script_825", "Chronisch"] if c in corr.columns]
corr = corr[keep_cols]          # coded columns only, no report text
print("Outcome file: rows =", len(corr), " duplicate order IDs =", int(corr["BeeldvormingsonderzoekOrderId"].duplicated().sum()))
corr = corr.drop_duplicates("BeeldvormingsonderzoekOrderId")
cohort = cohort.merge(corr, on="BeeldvormingsonderzoekOrderId", how="left")
if "LE_definitief" in cohort.columns:
    print("Cohort scans without LE_definitief (no match or empty):", int(cohort["LE_definitief"].isna().sum()))
print("\nValue counts of the outcome columns (aggregates):")
for c in keep_cols[1:]:
    print(f"\n-- {c}")
    print(cohort[c].astype(str).value_counts(dropna=False))
if {"script8000", "LE_definitief"} <= set(cohort.columns):
    print("\nscript8000 (rows) x LE_definitief (columns):")
    print(pd.crosstab(cohort["script8000"].astype(str), cohort["LE_definitief"].astype(str), dropna=False))
if "LE_definitief" in cohort.columns:
    print("\nPE_according_to_all_sources (ICD-10) x LE_definitief:")
    print(pd.crosstab(cohort["PE_according_to_all_sources"], cohort["LE_definitief"].astype(str), dropna=False))

# ----------------------------------- CHECKS -----------------------------------
n = len(cohort)
log_n("FINAL cohort", cohort)
print("\nCHECKS (aggregates only)")
print("Duplicate scans (should be 0):", int(cohort["BeeldvormingsonderzoekOrderId"].duplicated().sum()))
print("Duplicate FBC samples (should be 0):", int(cohort["MonsterId"].duplicated().sum()))
print(f"PE (ICD-10, all sources): {int((cohort['PE_according_to_all_sources'] == 'Ja').sum())} "
      f"({100 * (cohort['PE_according_to_all_sources'] == 'Ja').mean():.1f}%)")
print(f"D-dimer within window: {int(cohort['d_dimeer48H'].notna().sum())} ({100 * cohort['d_dimeer48H'].notna().mean():.1f}%)")
print(f"Creatinine available: {int(cohort['creatinine'].notna().sum())} ({100 * cohort['creatinine'].notna().mean():.1f}%)")
print("Age missing:", int(cohort["leeftijd"].isna().sum()), " Sex missing:", int(cohort["Geslacht"].isna().sum()))
print(cohort["D_dimer_assay"].value_counts(dropna=False))

# ----------------------------------- SAVE -------------------------------------
flow = pd.DataFrame(flow, columns=["step", "n_scans", "n_patients"])
cohort.to_csv(OUT_DIR / "Cohort_rebuild.csv", index=False)
flow.to_csv(OUT_DIR / "Cohort_rebuild_flow_counts.csv", index=False)
print(f"\nSaved Cohort_rebuild.csv (patient data, stays on MyDRE) and Cohort_rebuild_flow_counts.csv in {OUT_DIR}")
print("Variables in the Variable Explorer: cohort, flow. Copy the counts above and paste them in the chat.")
