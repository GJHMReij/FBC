"""
Which key links a CT scan (Order table) to its DeDuce report and to the outcome file?  (Spyder, F5, on MyDRE)

The Order table has no order ID, the DeDuce table has BeeldvormingsonderzoekOrder_PK, the outcome file has
BeeldvormingsonderzoekOrderId. This script tests candidate keys and prints COUNTS ONLY (no patient data).
Copy the printed block and paste it in the chat.
"""
import re
from pathlib import Path

import pandas as pd

IN_DIR = Path(r"C:\Users\Max.Reijers\Desktop\Analyse 2-12")
SCAN_TYPES = ["CTA LONGEMBOLIE", "CT THORAX MET CONTRAST"]


def find_file(pattern):
    hits = [p for p in IN_DIR.iterdir() if re.search(pattern, p.name, re.I)]
    if len(hits) != 1:
        raise FileNotFoundError(f"{pattern}: found {len(hits)} in {IN_DIR}")
    return hits[0]


def read(pattern, usecols=None):
    f = find_file(pattern)
    with open(f, "r", encoding="utf-8-sig", errors="replace") as fh:
        first = fh.readline()
    sep = ";" if first.count(";") > first.count(",") else ","
    df = pd.read_csv(f, sep=sep, dtype=str, low_memory=False, encoding="utf-8-sig", encoding_errors="replace",
                     usecols=usecols)
    df.columns = [c.strip() for c in df.columns]
    return df


def norm(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


order = read(r"^BloodcountsPE_Beeldvormingsonderzoek.*\.csv$")
dd = read(r"^BloodcountsPE_DeDuceNotitie.*\.csv$",
          usecols=lambda c: c.strip() != "PatientNotitie")     # report text is not needed here
ct = order[order["Orderopdracht"].isin(SCAN_TYPES)].copy()
print("=" * 90)
print(f"Order rows: {len(order)}   CTPA / CT thorax contrast: {len(ct)}   patients: {ct['Pseudo_id'].nunique()}")
print("Order rows per PatientContactID (CT scans): unique IDs =", ct["PatientContactID"].nunique(),
      " rows with a repeated PatientContactID =", int(ct["PatientContactID"].duplicated(keep=False).sum()))
print(f"DeDuce rows: {len(dd)}   unique PK: {dd['BeeldvormingsonderzoekOrder_PK'].nunique()}   "
      f"unique NotitieContactId: {dd['NotitieContactId'].nunique()}   patients: {dd['Pseudo_id'].nunique()}")

ct["k_pid"] = norm(ct["Pseudo_id"])
ct["k_ctc"] = norm(ct["PatientContactID"])
dd["k_pid"] = norm(dd["Pseudo_id"])

print("\nLINK A: scan (Pseudo_id + PatientContactID)  ==  report (Pseudo_id + NotitieContactId / LaatsteversieNotitieContactId)")
for col in ["NotitieContactId", "LaatsteversieNotitieContactId"]:
    keys = set(zip(dd["k_pid"], norm(dd[col])))
    hit = [(a, b) in keys for a, b in zip(ct["k_pid"], ct["k_ctc"])]
    print(f"  via {col:<32} scans with a report: {sum(hit)} of {len(ct)} ({100 * sum(hit) / max(len(ct), 1):.1f}%)")
ids_ct = set(ct["k_ctc"])
for col in ["NotitieContactId", "LaatsteversieNotitieContactId"]:
    print(f"  ContactID overlap alone, {col}: {len(ids_ct & set(norm(dd[col])))} of {len(ids_ct)} scan contacts")

print("\nLINK B: scan date  ==  report date key (LaatstGewijzigd_Datum_BKey), same patient")
st = pd.to_datetime(ct["Startmoment"], errors="coerce")
ct["k_date"] = st.dt.strftime("%Y%m%d")
dd["k_date"] = norm(dd["LaatstGewijzigd_Datum_BKey"])
print("  example of the BKey format (one value):", dd["k_date"].dropna().iloc[0] if dd["k_date"].notna().any() else "n/a")
keys = set(zip(dd["k_pid"], dd["k_date"]))
hit = [(a, b) in keys for a, b in zip(ct["k_pid"], ct["k_date"])]
print(f"  scans with a report on the same date: {sum(hit)} of {len(ct)} ({100 * sum(hit) / max(len(ct), 1):.1f}%)")

print("\nOUTCOME FILE: BeeldvormingsonderzoekOrderId  vs  DeDuce BeeldvormingsonderzoekOrder_PK")
xl = pd.read_excel(find_file(r"^df_met_script8000.*\.xlsx$"), dtype=str)
xl.columns = [str(c).strip() for c in xl.columns]
a = set(norm(xl["BeeldvormingsonderzoekOrderId"]))
b = set(norm(dd["BeeldvormingsonderzoekOrder_PK"]))
print(f"  outcome file rows: {len(xl)}, unique order IDs: {len(a)}")
print(f"  IDs in both: {len(a & b)}   only in outcome file: {len(a - b)}   only in DeDuce: {len(b - a)}")
lab = pd.read_excel(find_file(r"^LABELEN.*\.xlsx$"), dtype=str)
lab.columns = [str(c).strip() for c in lab.columns]
print("  LABELEN columns:", list(lab.columns)[:12])
if "BeeldvormingsonderzoekOrderId" in lab.columns:
    c = set(norm(lab["BeeldvormingsonderzoekOrderId"]))
    print(f"  LABELEN order IDs: {len(c)}   of which in DeDuce PK: {len(c & b)}")
print("=" * 90)
print("Copy everything above and paste it in the chat (counts only).")
