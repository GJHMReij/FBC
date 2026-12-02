# ============================================================================
# PE-FBC cohort REBUILD (test) -- run in OneView (RDP reachable), NOT on MyDRE.
#
# Same logic and column names as Analyse_PE_FBC_april.R, so the output can be
# used by the Python ML scripts unchanged. Differences:
#   * all choices (windows, gap) are settings at the top
#   * count after every step (for the flowchart), saved as aggregates
#   * checks: duplicate scans, patients with conflicting sex, D-dimer assay for scans without D-dimer
#   * faster FBC <= 48 h filter (join instead of rowwise)
#   * writes to OUT_DIR (NOT OneDrive) as Cohort_rebuild.csv; the original Cohort.csv is not touched
#
# Contains no patient data, but it does contain the server name: do NOT push to GitHub.
# ============================================================================

library(dplyr)
library(readxl)

# ------------------------------- SETTINGS -----------------------------------
IN_DIR  <- NULL   # NULL = a file dialog opens: pick any file in the folder with the BloodcountsPE_*.csv files
OUT_DIR <- NULL   # NULL = subfolder "rebuild_output" inside IN_DIR
SQL_SERVER <- "<fill in only for the SQL route>"   # not needed on MyDRE
READ_DEDUCE_FROM_SQL <- FALSE   # TRUE = query BloodcountsPE_DeDuceNotitieBeeldvorming again (needs server)
FBC_WINDOW_H     <- 48          # FBC sample within this many hours of the scan
DDIMER_WINDOW_H  <- 48          # D-dimer within this many hours (original script: 50)
CREAT_WINDOW_H   <- 48
PE_WINDOW_DAYS   <- 90          # I26 diagnosis within +/- this many days of the scan
MIN_GAP_DAYS     <- 30          # minimum days between scans of the same patient
GAP_MODE         <- "previous"  # "previous" = gap to the previous scan in the series (original script)
                                # "kept"     = gap to the last scan that was KEPT (strictly "at least 1 month apart")
SCAN_TYPES       <- c("CTA LONGEMBOLIE", "CT THORAX MET CONTRAST")
TZ <- "UTC"
# -----------------------------------------------------------------------------

if (is.null(IN_DIR)) IN_DIR <- dirname(file.choose())
if (is.null(OUT_DIR)) OUT_DIR <- file.path(IN_DIR, "rebuild_output")
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)
setwd(IN_DIR)
cat("Input folder:", IN_DIR, "\nOutput folder:", OUT_DIR, "\n")

# find a file by pattern; read a CSV with automatic delimiter detection (; or ,)
find_file <- function(pattern) {
  f <- list.files(pattern = pattern, ignore.case = TRUE)
  if (length(f) != 1) stop("Expected exactly one file matching '", pattern, "', found: ", length(f))
  f
}
read_auto <- function(pattern) {
  f <- find_file(pattern)
  first <- readLines(f, n = 1, warn = FALSE, encoding = "UTF-8")
  sep <- if (lengths(regmatches(first, gregexpr(";", first))) > lengths(regmatches(first, gregexpr(",", first)))) ";" else ","
  cat("Reading", f, "(sep '", sep, "')\n", sep = "")
  read.csv(f, sep = sep, stringsAsFactors = FALSE, quote = "\"", encoding = "UTF-8", check.names = FALSE)
}

flow <- data.frame(step = character(), n_scans = integer(), n_patients = integer(), stringsAsFactors = FALSE)
log_n <- function(label, df) {
  n_p <- if ("Pseudo_id" %in% names(df)) dplyr::n_distinct(df$Pseudo_id) else NA_integer_
  flow[nrow(flow) + 1, ] <<- list(label, nrow(df), n_p)
  cat(sprintf("%-70s scans = %6d   patients = %6s\n", label, nrow(df), n_p))
}
days_to_secs <- function(d) d * 24 * 3600

# --------------------------------- LOAD -------------------------------------
if (READ_DEDUCE_FROM_SQL) {
  library(DBI); library(odbc)   # only needed for the SQL route (OneView)
  con <- dbConnect(odbc(), Driver = "SQL Server",
                   Server = SQL_SERVER, Database = "Uitgifte",
                   Trusted_connection = "yes", timeout = 60, Port = 1433)
  q <- "SELECT BeeldvormingsonderzoekOrderId, Pseudo_id, NotitieContactId,
               OrderOpdrachtOmschrijving, PatientNotitieId, LaatstGewijzigd_Datum_BKey,
               LaatsteversieNotitieContactId, UitgifteDT, PatientNotitie
        FROM BloodcountsPE.BloodcountsPE_DeDuceNotitieBeeldvorming"
  d <- dbGetQuery(con, q)
  write.csv(d, "BloodcountsPE_DeDuceNotitieBeeldvorming.csv", row.names = FALSE, quote = TRUE, fileEncoding = "UTF-8")
  dbDisconnect(con)
}
Order      <- read_auto("^BloodcountsPE_Beeldvormingsonderzoek.*\\.csv$")
Labs_raw   <- read_auto("^BloodcountsPE_LabFullBloodCount_ExtraCheck\\.csv$")
Labuitslag <- read_auto("^BloodcountsPE_Labuitslag\\.csv$")
MedDiag    <- read_auto("^BloodcountsPE_MedischeDiagnose\\.csv$")
Probleem   <- read_auto("^BloodcountsPE_Probleemlijst\\.csv$")
Patient    <- read_auto("^BloodcountsPE_Patient_UitgifteSelectie\\.csv$")
Deduce     <- read_auto("^BloodcountsPE_DeDuceNotitie.*\\.csv$")

# ------------------------------ COHORT SELECTION -----------------------------
log_n("All imaging orders in the extract", Order)
CT_scans <- Order[Order$Orderopdracht %in% SCAN_TYPES, ]
log_n("CTPA or CT thorax with contrast", CT_scans)

labs <- Labs_raw %>% mutate(lab_dt = as.POSIXct(paste(OnderzoeksDatum, OnderzoeksTijd), tz = TZ))
CT_scans <- CT_scans %>% mutate(Startmoment = as.POSIXct(as.character(Startmoment), tz = TZ))

has_fbc <- CT_scans %>%
  select(BeeldvormingsonderzoekOrderId, Pseudo_id, Startmoment) %>%
  inner_join(labs %>% select(Pseudo_id, lab_dt), by = "Pseudo_id", relationship = "many-to-many") %>%
  filter(abs(as.numeric(difftime(lab_dt, Startmoment, units = "hours"))) <= FBC_WINDOW_H) %>%
  distinct(BeeldvormingsonderzoekOrderId)
CT_scans_met_FBC <- CT_scans %>% filter(BeeldvormingsonderzoekOrderId %in% has_fbc$BeeldvormingsonderzoekOrderId)
log_n(sprintf("With an FBC sample within %d h", FBC_WINDOW_H), CT_scans_met_FBC)

CT_scans_met_FBC <- CT_scans_met_FBC %>%
  filter(BeeldvormingsonderzoekOrderId %in% Deduce$BeeldvormingsonderzoekOrderId)
log_n("With a DeDuce report", CT_scans_met_FBC)

CT_met_verslag <- CT_scans_met_FBC %>%
  left_join(Deduce %>% select(BeeldvormingsonderzoekOrderId, PatientNotitie) %>%
              distinct(BeeldvormingsonderzoekOrderId, .keep_all = TRUE),
            by = "BeeldvormingsonderzoekOrderId") %>%
  select(PatientNotitie, everything())

labeled <- read_excel(find_file("^LABELEN.*\\.xlsx$"))
CT_contrast_PE_vraag <- labeled %>% filter(.[[1]] == 1)
cat("Manually labelled CT thorax with PE question:", nrow(CT_contrast_PE_vraag), "\n")
CT_PE <- CT_met_verslag %>%
  filter(BeeldvormingsonderzoekOrderId %in% CT_contrast_PE_vraag$BeeldvormingsonderzoekOrderId |
           Orderopdracht == "CTA LONGEMBOLIE")
log_n("CTPA, or CT thorax with contrast and a PE question", CT_PE)
print(table(CT_PE$Orderopdracht))

# one scan per patient, or at least MIN_GAP_DAYS between scans
CT_sorted <- CT_PE %>% arrange(Pseudo_id, Startmoment)
if (GAP_MODE == "previous") {
  CT_gap <- CT_sorted %>%
    group_by(Pseudo_id) %>%
    mutate(gap = c(Inf, diff(as.numeric(Startmoment)) / 86400)) %>%
    filter(row_number() == 1 | gap > MIN_GAP_DAYS) %>%
    ungroup()
} else {
  keep_flag <- function(t) {
    keep <- logical(length(t)); last <- NA_real_
    for (i in seq_along(t)) {
      if (is.na(last) || (as.numeric(t[i]) - last) / 86400 > MIN_GAP_DAYS) { keep[i] <- TRUE; last <- as.numeric(t[i]) }
    }
    keep
  }
  CT_gap <- CT_sorted %>% group_by(Pseudo_id) %>% filter(keep_flag(Startmoment)) %>% ungroup()
}
log_n(sprintf("One scan per patient or > %d days apart (gap mode: %s)", MIN_GAP_DAYS, GAP_MODE), CT_gap)

# ------------------------------ LINK FBC TO SCAN -----------------------------
ct <- CT_gap %>% mutate(scan_id = row_number())

rank_discrete <- c("CBC+DIFF+RET+PLT-F+WPC", "CBC+DIFF+RET+PLT-F", "CBC+DIFF+RET+WPC", "CBC+DIFF+PLT-F+WPC",
                   "CBC+DIFF+RET", "CBC+DIFF+PLT-F", "CBC+DIFF+WPC", "CBC+DIFF", "CBC+RET+PLT-F", "CBC+RET",
                   "CBC+PLT-F", "CBC", "FREE SELECT+PLT-F", "FREE SELECT+WPC", "FREE SELECT")

Cohort <- labs %>%
  inner_join(ct, by = "Pseudo_id", relationship = "many-to-many") %>%
  mutate(delta_uur = as.numeric(difftime(lab_dt, Startmoment, units = "hours")),
         abs_delta_uur = abs(delta_uur),
         rangorde_discrete = match(Discrete, rank_discrete)) %>%
  filter(abs_delta_uur <= FBC_WINDOW_H) %>%
  group_by(MonsterId) %>% slice_min(abs_delta_uur, with_ties = FALSE) %>%      # each FBC to one scan only
  group_by(scan_id) %>% slice_min(rangorde_discrete, with_ties = FALSE) %>%    # best FBC per scan
  ungroup()
log_n("Scans with a linked FBC (analysis cohort before outcome)", Cohort)

# -------------------------------- OUTCOME (ICD-10 I26) -----------------------
pe_source <- function(cohort, tab, date_col, out_col) {
  w <- days_to_secs(PE_WINDOW_DAYS)
  tab <- tab %>% filter(grepl("^I26", DiagnoseCode)) %>%
    mutate(dx_date = as.POSIXct(.data[[date_col]], tz = TZ)) %>% select(Pseudo_id, dx_date)
  flag <- cohort %>% select(Pseudo_id, Startmoment) %>% distinct() %>%
    left_join(tab, by = "Pseudo_id", relationship = "many-to-many") %>%
    mutate(hit = !is.na(dx_date) & dx_date >= Startmoment - w & dx_date <= Startmoment + w) %>%
    group_by(Pseudo_id, Startmoment) %>% summarise(hit = any(hit), .groups = "drop") %>%
    mutate(!!out_col := ifelse(hit, "Ja", "Nee")) %>% select(-hit)
  right_join(flag, cohort, by = c("Pseudo_id", "Startmoment"))
}
Cohort <- pe_source(Cohort, Probleem, "Constateringsdatum", "PE_Probleemlijst")
Cohort <- pe_source(Cohort, MedDiag, "DiagnoseContactDatum", "PE_Medische_diagnose")
Cohort <- Cohort %>%
  mutate(PE_according_to_all_sources = ifelse(PE_Probleemlijst == "Ja" | PE_Medische_diagnose == "Ja", "Ja", "Nee")) %>%
  select(PE_according_to_all_sources, PE_Medische_diagnose, PE_Probleemlijst, everything())
cat("\nPE per source (aggregates):\n")
print(table(Probleemlijst = Cohort$PE_Probleemlijst, Medische_diagnose = Cohort$PE_Medische_diagnose, useNA = "ifany"))

# scan start column (as in the original script)
Cohort <- Cohort %>%
  left_join(Order %>% select(BeeldvormingsonderzoekOrderId, Startmoment) %>%
              rename(Startmoment_Beeldvorming = Startmoment) %>%
              distinct(BeeldvormingsonderzoekOrderId, .keep_all = TRUE),
            by = "BeeldvormingsonderzoekOrderId")

# --------------------------------- D-DIMER -----------------------------------
D_dimer <- Labuitslag[Labuitslag$Bepaling == "D-dimeren", ] %>%
  mutate(MateriaalAfnameDatumTijd = as.POSIXct(MateriaalAfnameDatumTijd, tz = TZ))
Cohort <- Cohort %>%
  left_join(D_dimer %>% select(Pseudo_id, MateriaalAfnameDatumTijd, UitslagNumeriek) %>%
              rename(D_dimeer_val = UitslagNumeriek),
            by = "Pseudo_id", relationship = "many-to-many") %>%
  mutate(delta_uur_d_dimer = as.numeric(difftime(MateriaalAfnameDatumTijd, Startmoment_Beeldvorming, units = "hours"))) %>%
  group_by(Pseudo_id, Startmoment_Beeldvorming) %>%
  slice_min(abs(delta_uur_d_dimer), with_ties = FALSE) %>%
  ungroup() %>%
  mutate(d_dimeer48H = ifelse(abs(delta_uur_d_dimer) <= DDIMER_WINDOW_H, D_dimeer_val, NA_real_)) %>%
  select(d_dimeer48H, delta_uur_d_dimer, everything())

# ---------------------------------- AGE --------------------------------------
Cohort <- Cohort %>%
  select(-any_of(c("LeefJaarBijBeeldvorming", "LeefMaandBijBeeldvorming", "leeftijd"))) %>%
  left_join(Patient %>% select(MonsterId, LeefJaarBijBeeldvorming, LeefMaandBijBeeldvorming) %>%
              distinct(MonsterId, .keep_all = TRUE), by = "MonsterId") %>%
  mutate(leeftijd = LeefJaarBijBeeldvorming + LeefMaandBijBeeldvorming / 12)

# -------------------------------- CREATININE ----------------------------------
creat <- Labuitslag %>% filter(Bepaling == "Kreatinine") %>%
  select(Pseudo_id, MateriaalAfnameDatumTijd, creatinine = UitslagNumeriek) %>%
  filter(!is.na(creatinine), !is.na(MateriaalAfnameDatumTijd)) %>%
  mutate(MateriaalAfnameDatumTijd = as.POSIXct(MateriaalAfnameDatumTijd, tz = TZ))
creat_cohort <- Cohort %>% select(Pseudo_id, Startmoment_Beeldvorming) %>%
  left_join(creat, by = "Pseudo_id", relationship = "many-to-many") %>%
  mutate(delta_uur_creat = as.numeric(difftime(MateriaalAfnameDatumTijd, Startmoment_Beeldvorming, units = "hours"))) %>%
  filter(abs(delta_uur_creat) <= CREAT_WINDOW_H) %>%
  group_by(Pseudo_id, Startmoment_Beeldvorming) %>%
  slice_min(abs(delta_uur_creat), with_ties = FALSE) %>% ungroup()
Cohort <- Cohort %>%
  select(-any_of(c("creatinine", "delta_uur_creat"))) %>%
  left_join(creat_cohort %>% select(Pseudo_id, Startmoment_Beeldvorming, creatinine, delta_uur_creat),
            by = c("Pseudo_id", "Startmoment_Beeldvorming"))

# ----------------------------- D-DIMER ASSAY ----------------------------------
# VUmc Tinaquant until 2020-03-03, Siemens Innovance afterwards (and always at AMC).
# NA when the scan has no D-dimer (the original script labelled those "Siemens Innovance").
Cohort <- Cohort %>%
  mutate(D_dimer_assay = case_when(
    is.na(MateriaalAfnameDatumTijd) ~ NA_character_,
    AanvragendeZiekenhuisLocatie == "VUMC" & MateriaalAfnameDatumTijd < as.POSIXct("2020-03-03", tz = TZ) ~ "VUmc Tinaquant",
    TRUE ~ "Siemens Innovance"))

# ----------------------------------- SEX --------------------------------------
sex_rows <- Patient %>% filter(!is.na(Geslacht), Geslacht != "") %>% count(Pseudo_id, Geslacht)
n_conflict <- sex_rows %>% count(Pseudo_id) %>% filter(n > 1) %>% nrow()
cat("Patients with conflicting sex values:", n_conflict, "(most frequent value is used)\n")
sex_per_patient <- sex_rows %>% group_by(Pseudo_id) %>% slice_max(n, with_ties = FALSE) %>% ungroup() %>%
  select(Pseudo_id, Geslacht)
Cohort <- Cohort %>% select(-any_of(c("Sex", "Geslacht"))) %>% left_join(sex_per_patient, by = "Pseudo_id")

# ------------------------ DEFINITIVE OUTCOME (manual + script) ----------------
# df_met_script8000.xlsx: coded columns only are joined (no report text). Link on BeeldvormingsonderzoekOrderId.
corr_files <- list.files(pattern = "^df_met_script8000.*\\.xlsx$", ignore.case = TRUE)
if (length(corr_files) == 1) {
  keep_cols <- c("BeeldvormingsonderzoekOrderId", "script8000", "Script_PE", "LE_definitief",
                 "Handmatig", "Fouten_script_825", "Chronisch")
  corr <- read_excel(corr_files)
  names(corr) <- trimws(names(corr))
  keep_cols <- intersect(keep_cols, names(corr))
  corr <- corr %>% select(all_of(keep_cols))
  cat("Outcome file: rows =", nrow(corr), " duplicate order IDs =",
      sum(duplicated(corr$BeeldvormingsonderzoekOrderId)), "\n")
  corr <- corr %>% distinct(BeeldvormingsonderzoekOrderId, .keep_all = TRUE)
  Cohort <- Cohort %>% left_join(corr, by = "BeeldvormingsonderzoekOrderId")
  if ("LE_definitief" %in% names(Cohort))
    cat("Cohort scans without LE_definitief (no match or empty):", sum(is.na(Cohort$LE_definitief)), "\n")
  cat("\nValue counts of the outcome columns (aggregates):\n")
  for (cn in setdiff(keep_cols, "BeeldvormingsonderzoekOrderId")) {
    cat("\n--", cn, "\n"); print(table(Cohort[[cn]], useNA = "ifany"))
  }
  if (all(c("script8000", "LE_definitief") %in% names(Cohort))) {
    cat("\nscript8000 (rows) x LE_definitief (columns):\n")
    print(table(script8000 = Cohort$script8000, LE_definitief = Cohort$LE_definitief, useNA = "ifany"))
  }
  if (all(c("PE_according_to_all_sources", "LE_definitief") %in% names(Cohort))) {
    cat("\nPE_according_to_all_sources (ICD-10) x LE_definitief:\n")
    print(table(ICD10 = Cohort$PE_according_to_all_sources, LE_definitief = Cohort$LE_definitief, useNA = "ifany"))
  }
} else {
  warning("df_met_script8000.xlsx not found (or more than one): definitive outcome NOT added")
}

# ----------------------------------- CHECKS -----------------------------------
log_n("FINAL cohort", Cohort)
cat("\nCHECKS (aggregates only)\n")
cat("Duplicate scans (should be 0):", sum(duplicated(Cohort$BeeldvormingsonderzoekOrderId)), "\n")
cat("Duplicate FBC samples (should be 0):", sum(duplicated(Cohort$MonsterId)), "\n")
cat("PE (all sources) n (%):", sum(Cohort$PE_according_to_all_sources == "Ja", na.rm = TRUE),
    sprintf("(%.1f%%)", 100 * mean(Cohort$PE_according_to_all_sources == "Ja", na.rm = TRUE)), "\n")
cat("D-dimer within window n (%):", sum(!is.na(Cohort$d_dimeer48H)),
    sprintf("(%.1f%%)", 100 * mean(!is.na(Cohort$d_dimeer48H))), "\n")
cat("Creatinine available n (%):", sum(!is.na(Cohort$creatinine)),
    sprintf("(%.1f%%)", 100 * mean(!is.na(Cohort$creatinine))), "\n")
cat("Age missing:", sum(is.na(Cohort$leeftijd)), " Sex missing:", sum(is.na(Cohort$Geslacht)), "\n")
print(table(D_dimer_assay = Cohort$D_dimer_assay, useNA = "ifany"))

# ----------------------------------- SAVE -------------------------------------
write.csv(Cohort, file.path(OUT_DIR, "Cohort_rebuild.csv"), row.names = FALSE)
write.csv(flow, file.path(OUT_DIR, "Cohort_rebuild_flow_counts.csv"), row.names = FALSE)   # aggregates only
cat("\nSaved Cohort_rebuild.csv (patient data: import to MyDRE via the official route) and",
    "Cohort_rebuild_flow_counts.csv (aggregates only) in", OUT_DIR, "\n")
