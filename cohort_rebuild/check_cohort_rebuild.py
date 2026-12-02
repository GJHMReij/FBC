"""
Check the rebuilt cohort in Spyder (F5). Run on MyDRE.

After running, these variables appear in the Variable Explorer (double-click to open as a table):
  new       the rebuilt cohort (Cohort_rebuild.csv)
  old       the cohort the models currently use (CohortMLgeslacht.csv), if found
  summary   one row per check (counts only)
  columns   column-by-column comparison of new and old (present, missing %, dtype)

The printed output contains counts and percentages only; copy-paste that block into the chat.
"""
import tkinter as tk
from tkinter import filedialog
from pathlib import Path

import numpy as np
import pandas as pd

NEW_CSV = r"C:\Users\Max.Reijers\Desktop\Analyse 2-12\rebuild_output\Cohort_rebuild.csv"   # None = a file dialog opens
VERBOSE = False  # False = short output (about 25 lines); True = everything
OLD_CSV = r"C:\Users\Max.Reijers\Desktop\CohortMLgeslacht.csv"   # None = a file dialog opens (Cancel = skip the comparison)
ID = "BeeldvormingsonderzoekOrderId"
PE = "PE_according_to_all_sources"


def pick(title):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    p = filedialog.askopenfilename(title=title, filetypes=[("CSV", "*.csv"), ("All", "*.*")])
    root.destroy()
    return Path(p) if p else None


def read(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        first = f.readline()
    sep = ";" if first.count(";") > first.count(",") else ","
    return pd.read_csv(path, sep=sep, low_memory=False)


new_path = Path(NEW_CSV) if NEW_CSV else pick("Select the REBUILT cohort (Cohort_rebuild.csv)")
new = read(new_path)
old_path = Path(OLD_CSV) if OLD_CSV else pick("Select the OLD cohort (CohortMLgeslacht.csv) - Cancel to skip")
old = read(old_path) if old_path else None

rows = []


KEY = False


def add(label, value, key=False):
    rows.append((label, value))
    if VERBOSE or key or KEY:
        print(f"{label:<62}{value}")


def pct(x, n):
    return f"{int(x)} ({100 * x / n:.1f}%)" if n else "n/a"


n = len(new)
print("=" * 90)
add("NEW cohort: scans", n, key=True)
if ID in new.columns:
    add("  unique scan IDs", new[ID].nunique())
    add("  duplicate scan IDs (should be 0)", int(new[ID].duplicated().sum()))
if "MonsterId" in new.columns:
    add("  duplicate FBC samples (should be 0)", int(new["MonsterId"].duplicated().sum()))
if "Pseudo_id" in new.columns:
    add("  patients", new["Pseudo_id"].nunique())
for c in ["PE_Probleemlijst", "PE_Medische_diagnose", PE, "script8000", "LE_definitief", "Handmatig"]:
    if c in new.columns:
        add(f"  {c}", dict(new[c].astype(str).value_counts(dropna=False)))
for c, lab in [("d_dimeer48H", "D-dimer within window"), ("creatinine", "creatinine"),
               ("leeftijd", "age"), ("Geslacht", "sex")]:
    if c in new.columns:
        add(f"  {lab} available", pct(new[c].notna().sum(), n))
for c in ["Geslacht", "Patientklasse", "Ziekenhuislocatie"]:
    if c in new.columns:
        add(f"  {c} (pipeline expects Man/Vrouw for sex)" if c == "Geslacht" else f"  {c}",
            dict(new[c].astype(str).value_counts(dropna=False)), key=True)
if "D_dimer_assay" in new.columns:
    add("  D-dimer assay", dict(new["D_dimer_assay"].astype(str).value_counts(dropna=False)), key=True)
if "Startmoment_Beeldvorming" in new.columns:
    d = pd.to_datetime(new["Startmoment_Beeldvorming"], errors="coerce")
    add("  scan period", f"{d.min():%Y-%m-%d} to {d.max():%Y-%m-%d}")

if VERBOSE and "script8000" in new.columns and "LE_definitief" in new.columns:
    print("\nscript8000 (rows) x LE_definitief (columns):")
    print(pd.crosstab(new["script8000"].astype(str), new["LE_definitief"].astype(str), dropna=False))

cols = pd.DataFrame({"in_new": pd.Series(True, index=new.columns)})
cols["new_missing_%"] = (100 * new.isna().mean()).round(1)
cols["new_dtype"] = new.dtypes.astype(str)
KEY = True
if old is not None:
    print("=" * 90)
    add("OLD cohort: scans", len(old))
    if ID in old.columns and ID in new.columns:
        a, b = set(new[ID].dropna()), set(old[ID].dropna())
        add("  scan IDs in both", len(a & b))
        add("  only in NEW", len(a - b))
        add("  only in OLD", len(b - a))
        both = new[[ID, PE]].merge(old[[ID, PE]], on=ID, suffixes=("_new", "_old")) if PE in old.columns and PE in new.columns else None
        if both is not None:
            bn, bo = both[PE + "_new"].astype(str), both[PE + "_old"].astype(str)
            add("  PE (ICD-10) new/old: ja/ja, ja/nee, nee/ja, nee/nee",
                f"{int(((bn == 'Ja') & (bo == 'Ja')).sum())} / {int(((bn == 'Ja') & (bo == 'Nee')).sum())} / "
                f"{int(((bn == 'Nee') & (bo == 'Ja')).sum())} / {int(((bn == 'Nee') & (bo == 'Nee')).sum())}")
        for c in ["d_dimeer48H", "creatinine", "leeftijd"]:
            if c in old.columns and c in new.columns:
                m = new[[ID, c]].merge(old[[ID, c]], on=ID, suffixes=("_new", "_old"))
                x = pd.to_numeric(m[c + "_new"], errors="coerce")
                y = pd.to_numeric(m[c + "_old"], errors="coerce")
                both = x.notna() & y.notna()
                diff = both & ~np.isclose(x, y, rtol=1e-6, atol=1e-6)
                add(f"  {c}: both missing / only NEW missing / only OLD missing",
                    f"{int((x.isna() & y.isna()).sum())} / {int((x.isna() & y.notna()).sum())} / {int((x.notna() & y.isna()).sum())}")
                add(f"  {c}: both present, equal / different", f"{int((both & ~diff).sum())} / {int(diff.sum())}")
                if diff.any():
                    d = (x - y)[diff]
                    add(f"  {c}: difference when different: median |diff| / 95th percentile",
                        f"{d.abs().median():.3f} / {d.abs().quantile(0.95):.3f}")
        # is the scan time identical in the two deliveries?
        if "Startmoment_Beeldvorming" in new.columns and "Startmoment_Beeldvorming" in old.columns:
            t = new[[ID, "Startmoment_Beeldvorming"]].merge(old[[ID, "Startmoment_Beeldvorming"]], on=ID, suffixes=("_new", "_old"))
            tn = pd.to_datetime(t["Startmoment_Beeldvorming_new"], errors="coerce")
            to = pd.to_datetime(t["Startmoment_Beeldvorming_old"], errors="coerce")
            dh = (tn - to).dt.total_seconds() / 3600
            add("  scan time: identical / differs (scans in both)", f"{int((dh.abs() < 1e-6).sum())} / {int((dh.abs() >= 1e-6).sum())}")
            if (dh.abs() >= 1e-6).any():
                d = dh[dh.abs() >= 1e-6]
                add("  scan time when different (hours new - old): median / min / max", f"{d.median():.1f} / {d.min():.1f} / {d.max():.1f}")
        if "MonsterId" in old.columns and "MonsterId" in new.columns:
            mm = new[[ID, "MonsterId"]].merge(old[[ID, "MonsterId"]], on=ID, suffixes=("_new", "_old"))
            same = (mm["MonsterId_new"].astype(str) == mm["MonsterId_old"].astype(str))
            add("  same FBC sample (MonsterId) linked to the scan", pct(same.sum(), len(mm)))
        # why does the linked FBC sample differ? (scans in both, different MonsterId)
        need = ["MonsterId", "Discrete", "abs_delta_uur"]
        if all(c in new.columns and c in old.columns for c in need):
            f = new[[ID] + need].merge(old[[ID] + need], on=ID, suffixes=("_new", "_old"))
            f = f[f["MonsterId_new"].astype(str) != f["MonsterId_old"].astype(str)]
            an = pd.to_numeric(f["abs_delta_uur_new"], errors="coerce")
            ao = pd.to_numeric(f["abs_delta_uur_old"], errors="coerce")
            add("  different FBC sample: scans", len(f))
            add("    same Discrete panel in new and old", int((f["Discrete_new"].astype(str) == f["Discrete_old"].astype(str)).sum()))
            add("    NEW sample closer in time / OLD closer / equal",
                f"{int((an < ao - 1e-9).sum())} / {int((ao < an - 1e-9).sum())} / {int(((an - ao).abs() <= 1e-9).sum())}")
            add("    median hours from the scan: NEW / OLD", f"{an.median():.1f} / {ao.median():.1f}")
        # why does creatinine differ? (both present, different value)
        if all(c in new.columns and c in old.columns for c in ["creatinine", "delta_uur_creat"]):
            g = new[[ID, "creatinine", "delta_uur_creat"]].merge(old[[ID, "creatinine", "delta_uur_creat"]], on=ID, suffixes=("_new", "_old"))
            x = pd.to_numeric(g["creatinine_new"], errors="coerce"); y = pd.to_numeric(g["creatinine_old"], errors="coerce")
            g = g[x.notna() & y.notna() & ~np.isclose(x, y, rtol=1e-6, atol=1e-6)]
            dn = pd.to_numeric(g["delta_uur_creat_new"], errors="coerce").abs()
            do = pd.to_numeric(g["delta_uur_creat_old"], errors="coerce").abs()
            add("  creatinine differs: scans", len(g))
            add("    NEW sample closer in time / OLD closer / equal",
                f"{int((dn < do - 1e-9).sum())} / {int((do < dn - 1e-9).sum())} / {int(((dn - do).abs() <= 1e-9).sum())}")
            add("    median hours from the scan: NEW / OLD", f"{dn.median():.1f} / {do.median():.1f}")
    cols["in_old"] = pd.Series(cols.index.isin(old.columns), index=cols.index)
    only_old = [c for c in old.columns if c not in new.columns]
    add("  columns only in OLD (n)", len(only_old))
    cols = pd.concat([cols, pd.DataFrame({"in_new": False, "in_old": True}, index=only_old)])
columns = cols
summary = pd.DataFrame(rows, columns=["check", "value"])
print("=" * 90)
print("Variables for the Variable Explorer: new, old, summary, columns. Set VERBOSE = True for all details.")
print("Copy everything above and paste it in the chat (counts only).")
