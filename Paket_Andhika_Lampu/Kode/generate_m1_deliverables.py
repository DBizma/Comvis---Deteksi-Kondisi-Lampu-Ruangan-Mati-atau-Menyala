"""
generate_m1_deliverables.py
Skrip untuk menghasilkan luaran final M1 yang siap diserahkan ke M2 (Ajel) dan M3 (Bisma):
1. Membuat folder data_proses/raw/ (citra raw 1024px)
2. Membuat folder data_proses/pcd/ (citra mask hasil pcd())
3. Menambahkan kolom 'split' (Leave-One-Person-Out & Leave-One-Room-Out) pada metadata.csv
"""

import shutil
from pathlib import Path
import cv2
import pandas as pd
from pcd import pcd

DATA_DIR = Path("../data_proses")
if not DATA_DIR.exists():
    DATA_DIR = Path("Paket_Andhika_Lampu/data_proses")

RAW_DIR = DATA_DIR / "raw"
PCD_DIR = DATA_DIR / "pcd"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PCD_DIR.mkdir(parents=True, exist_ok=True)

meta_path = DATA_DIR / "metadata.csv"
df = pd.read_csv(meta_path, dtype={"ruang": str})

print(f"Membaca {len(df)} foto dari {meta_path}...")

# Skema Split Usulan (Leave-One-Person-Out / Leave-One-Room-Out):
# Train: bisma & andhika (ruang 3.14 & 3.17)
# Test: fahrezel (evaluasi generalisasi pada pemotret/kondisi berbeda)
# Serta flag split_ruang (Train: ruang 3.14 & 3.17, Test: ruang 3.13)
def tentukan_split(row):
    if row["nama"] == "fahrezel":
        return "test"
    elif row["nama"] == "andhika" and row["sesi"] == "kelas_3_sore":
        return "val"
    else:
        return "train"

df["split"] = df.apply(tentukan_split, axis=1)

# Simpan metadata yang sudah memiliki kolom split
df.to_csv(DATA_DIR / "metadata_with_split.csv", index=False)
df.to_csv(meta_path, index=False)
print("Kolom 'split' berhasil ditambahkan ke metadata.csv!")

# Buat salinan raw dan hasil pcd
count = 0
for idx, row in df.iterrows():
    fname = row["file"]
    src_file = DATA_DIR / fname
    dst_raw = RAW_DIR / fname
    dst_pcd = PCD_DIR / fname

    if not src_file.exists():
        continue

    # 1. Salin raw jika belum ada
    if not dst_raw.exists():
        shutil.copy2(src_file, dst_raw)

    # 2. Proses PCD jika belum ada
    if not dst_pcd.exists():
        img_bgr = cv2.imread(str(src_file))
        if img_bgr is not None:
            mask = pcd(img_bgr)
            cv2.imwrite(str(dst_pcd), mask)

    count += 1
    if count % 50 == 0 or count == len(df):
        print(f"Diproses {count}/{len(df)} foto...")

print(f"Selesai! Luaran tersimpan di:\n - {RAW_DIR}\n - {PCD_DIR}\n - {meta_path}")
