import os
import glob
import pandas as pd
import pymovements as pm

def inspect_onestop():
    print("=" * 60)
    print("1. DOWNLOADING & LOADING ONESTOP (Eye-Tracking)")
    print("=" * 60)
    os.makedirs("data/onestop", exist_ok=True)
    
    # Downloads the OneStop dataset via pymovements
    dataset = pm.Dataset("OneStop", path="data/onestop")
    dataset.download()
    
    # Inspect downloaded files
    files = glob.glob("data/onestop/**/*.*", recursive=True)
    print(f"Total files in data/onestop: {len(files)}")
    for f in files[:10]:
        print("  -", f)

def inspect_motr():
    print("\n" + "=" * 60)
    print("2. INSPECTING MoTR (Mouse-Tracking)")
    print("=" * 60)
    motr_files = glob.glob("data/motr/**/*.*", recursive=True)
    data_files = [f for f in motr_files if f.endswith((".csv", ".tsv"))]
    print(f"Found {len(data_files)} CSV/TSV files in data/motr.")
    for f in data_files[:15]:
        print("  -", f)

    # Preview Provo eye-tracking / stats if present
    for target in ["provo_items.tsv", "provo_stats.tsv", "provo_eyetracking.tsv"]:
        matches = [f for f in data_files if os.path.basename(f) == target]
        if matches:
            df = pd.read_csv(matches[0], sep="\t")
            print(f"\nPreview of {target} {df.shape}:")
            print("Columns:", list(df.columns))
            print(df.head(2))

if __name__ == "__main__":
    inspect_motr()
    inspect_onestop()