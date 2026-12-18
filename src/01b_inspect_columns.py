import glob
import pandas as pd

# 1. Inspect OneStop IA columns (read just 5 rows so it's instant)
ia_path = "data/onestop/precomputed_reading_measures/ia_Paragraph.csv"
ia_df = pd.read_csv(ia_path, nrows=5)
print("=== ONESTOP ia_Paragraph.csv COLUMNS ===")
print(list(ia_df.columns))

# 2. Find all mouse-tracking reading measure files in MoTR
print("\n=== MoTR DATA FILES ===")
motr_files = glob.glob("data/motr/**/*.*", recursive=True)
candidates = [f for f in motr_files if f.endswith((".csv", ".tsv")) and "raw" not in f.lower()]
for f in candidates[:25]:
    print(" -", f)