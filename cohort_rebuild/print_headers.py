"""
Print the column names of every BloodcountsPE_*.csv file (names only, no patient data) -- Spyder, F5, on MyDRE.
Also shows whether the header has fewer fields than the first data row (then pandas hides the first column
as an unnamed index): only the NUMBER of fields is compared, no values are printed.
Copy the printed block and paste it in the chat.
"""
import glob
import os

IN_DIR = r"C:\Users\Max.Reijers\Desktop\Analyse 2-12"
MAX_COLS = 60     # the ExtraCheck file has thousands of Sysmex columns; only the first ones are listed


def split(line, sep):
    return [c.strip().strip('"') for c in line.rstrip("\r\n").split(sep)]


for f in sorted(glob.glob(os.path.join(IN_DIR, "*.csv"))):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            with open(f, "r", encoding=enc) as fh:
                head = fh.readline()
                first = fh.readline()
            break
        except UnicodeDecodeError:
            continue
    sep = ";" if head.count(";") > head.count(",") else ","
    cols = split(head, sep)
    n_data = len(first.rstrip("\r\n").split(sep)) if first.strip() else 0
    print("=" * 100)
    print(os.path.basename(f))
    print(f"  separator '{sep}', header fields = {len(cols)}, fields in first data row = {n_data}"
          + ("   <-- DATA ROW HAS MORE FIELDS THAN THE HEADER (first column probably has no name)" if n_data > len(cols) else ""))
    print(f"  first header field: {cols[0]!r}" if cols else "  (empty file)")
    print(f"  columns{' (first %d)' % MAX_COLS if len(cols) > MAX_COLS else ''}: {cols[:MAX_COLS]}")
print("=" * 100)
print("Copy everything above and paste it in the chat.")
