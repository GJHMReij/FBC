"""
Univariable AUC (c-statistic) of every CBC/DIFF variable on the REBUILT cohort (Spyder, F5, on MyDRE).
Run make_model_input.py first. Raw values, no imputation: takes about a minute. Results: results_rebuild
(univariable_auc.csv + report); nothing from the earlier runs is overwritten.
"""
import subprocess
import sys
from datetime import datetime

FOLDER = r"C:\Users\Max.Reijers\Documents\FBC_pe_models"
INPUT_CSV = r"C:\Users\Max.Reijers\Desktop\Analyse 2-12\rebuild_output\Cohort_rebuild_for_models.csv"
OUTCOME_CORRECTION = r"C:\Users\Max.Reijers\Desktop\df_met_script8000.xlsx"
OUT_DIR = FOLDER + "\\results_rebuild"

subprocess.run(["git", "pull"], cwd=FOLDER)
cmd = [sys.executable, "-u", "univariable_auc.py", "--models", "1",
       "--input-csv", INPUT_CSV, "--outcome-correction", OUTCOME_CORRECTION,
       "--outcome-in-train-imputation", "--tuning-sets", "3", "--out-dir", OUT_DIR]
log = open(f"{FOLDER}\\univariable_rebuild_log_{datetime.now():%Y%m%d_%H%M%S}.txt", "a", encoding="utf-8")
p = subprocess.Popen(cmd, cwd=FOLDER, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="")
    log.write(line)
    log.flush()
p.wait()
