# Deteksi Kondisi Lampu Ruangan: Mati atau Menyala

Project akhir Pengolahan Citra Digital dan Visi Komputer, Kelompok 9, FILKOM Universitas Brawijaya.

Dari satu foto ruang kelas, program menentukan apakah lampu utama di plafon **mati** atau **menyala**. Tantangannya, foto terang belum tentu lampunya menyala: saat tirai dibuka siang hari, ruangan dengan lampu mati bisa lebih terang dari ruangan sore dengan lampu menyala.

Anggota:

- Bisma Adika Kusuma Putra: DL dan demo (M3)
- Andika Saktidana Hernadi: data dan PCD (M1)
- M. Fahrezel Ravie Iskandar: fitur dan ML (M2)

## Hasil di data uji (130 foto)

Data uji diambil oleh anggota dan HP yang berbeda dari data latih (iPhone 15, ruang 3.12 dan 3.14).

| Eksperimen | Metode | Akurasi | F1 |
|---|---|---|---|
| A | PCD + 9 fitur + EXIF (ISO, shutter) + Weighted KNN | 0,915 | 0,915 |
| B | Foto asli + ResNet50 (fine-tune, rata-rata 5 model) | 0,954 | 0,953 |
| C | Foto + mask PCD (4 kanal) + ResNet50 | 0,938 | 0,938 |
| Demo | Voting A, B, C (bila foto punya EXIF) | 0,946 | |

Uji McNemar: A vs B p = 0,23, A vs C p = 0,55, B vs C p = 0,50, jadi selisihnya belum nyata secara statistik.

## Struktur folder

| Folder | Isi |
|---|---|
| `Kode/` | PCD (`pcd.py`, `pcd_v2.py`), preprocessing, EDA, eksperimen A (`eksperimen_a.py`, `eksperimen_fitur_exif.py`, `tuning_alternatif_m2.py`), dan tes. Panduan: [Kode/README.md](Kode/README.md) (M1), [Kode/README_M2.md](Kode/README_M2.md) (M2) |
| `Kode/dl/` | Eksperimen B dan C, perbandingan backbone, analisis A/B/C, McNemar. Panduan: [Kode/dl/README.md](Kode/dl/README.md) |
| `Kode/uji_copot_pcd/` | Uji copot langkah PCD (ablasi) pada eksperimen A: ROI, morfologi, saring blob dibuang satu per satu |
| `Demo/` | Aplikasi web Gradio untuk mencoba foto sendiri. Panduan: [Demo/README.md](Demo/README.md) |
| `data_proses/` | Foto 1024 px (`raw/`), mask PCD (`pcd/`), metadata dan split |
| `Data/` | Catatan dataset dan foto contoh |
| `hasil_m2*/` | Hasil eksperimen A (baseline, EXIF, tuning, fine-tune) |
| `hasil_m3/` | Hasil eksperimen B dan C (Progress 2 dan 3) |
| `hasil_final/` | Hasil uji copot langkah PCD |

Definisi kelas dan rencana awal ada di [PRD.md](PRD.md).

## Cara menjalankan

Semua perintah dijalankan dari root repo.

```
# Eksperimen A
pip install -r Kode/requirements_tuning.txt
python Kode/eksperimen_fitur_exif.py
python Kode/tuning_alternatif_m2.py

# Eksperimen B dan C
pip install -r Kode/dl/requirements.txt
python Kode/dl/p3_dl.py mnv2
python Kode/dl/bandingkan.py resnet50 B     # B final
python Kode/dl/bandingkan.py resnet50 C4    # C final
python Kode/dl/analisis.py

# Uji copot langkah PCD
python Kode/uji_copot_pcd/ablasi_pcd_a.py

# Demo
cd Demo
pip install -r requirements.txt
python latih_resnet_demo.py
python latih_resnet_C4_demo.py
python app.py
```

Demo dibuka di http://127.0.0.1:7860. File model ResNet50 (`Demo/models/fitur_resnet50_*.keras`) terlalu besar untuk GitHub, jadi dibuat ulang dengan dua skrip `latih_resnet_*` di atas.

## Dataset

Dataset primer (422 foto asli, foto 1024 px, mask, metadata, dokumentasi) dibagikan terpisah lewat Google Drive. Link ada di laporan. Data GPS pada EXIF foto sudah dihapus.

Pembagian data: latih 240 foto (Bisma dan Andika), validasi 40 foto (Andika, ruang 4.13), uji 130 foto (Fahrezel). 12 foto pengecoh tidak dipakai.
