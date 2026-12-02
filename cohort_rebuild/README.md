# Cohort rebuild (separate attempt)

Rebuilds the PE-FBC cohort from the raw RDP CSV files. Separate from the main analysis:
nothing in this folder changes the PE model scripts, results or figures.

Run on MyDRE (RStudio): open `Analyse_PE_FBC_rebuild.R`, select all, run. A dialog asks for the folder
with the `BloodcountsPE_*.csv` files (`Analyse 2-12`). Also put `LABELEN CT_thorax_contrast_met_verslag.xlsx`
and `df_met_script8000.xlsx` in that folder.

Output (in `rebuild_output`, inside the input folder):
- `Cohort_rebuild.csv`  (patient data, stays on MyDRE)
- `Cohort_rebuild_flow_counts.csv`  (counts per step, aggregates only)

Settings at the top of the script: FBC / D-dimer / creatinine windows (48 h), minimum gap between scans
(30 days, GAP_MODE), PE window (90 days).
The definitive outcome columns from `df_met_script8000.xlsx` (`script8000`, `LE_definitief`, ...) are joined next to each other;
the cross-tab is printed. Not pushed to GitHub (in .gitignore).
