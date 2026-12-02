"""
Make the rebuilt cohort usable by the model scripts (Spyder, F5, on MyDRE).

Cohort_rebuild.csv contains the outcome columns of df_met_script8000.xlsx (script8000, LE_definitief, ...).
The model pipeline joins that same xlsx itself, so those columns would clash with the join.
This writes Cohort_rebuild_for_models.csv WITHOUT the outcome columns (same folder). Cohort_rebuild.csv is not changed.
Prints counts only.
"""
from pathlib import Path

import pandas as pd

SRC = Path(r"C:\Users\Max.Reijers\Desktop\Analyse 2-12\rebuild_output\Cohort_rebuild.csv")
DST = SRC.with_name("Cohort_rebuild_for_models.csv")
DROP = ["script8000", "Script_PE", "LE_definitief", "Handmatig", "Fouten_script_825", "Chronisch"]

df = pd.read_csv(SRC, low_memory=False)
dropped = [c for c in DROP if c in df.columns]
df = df.drop(columns=dropped)
df.to_csv(DST, index=False)
print(f"Read {SRC.name}: {len(df)} scans; dropped columns: {dropped}")
print("Sex values (pipeline expects Man / Vrouw):", dict(df["Geslacht"].astype(str).value_counts(dropna=False)))
print(f"Written: {DST}")
