# Kode Eksperimen B dan C (Deep Learning, M3)

Eksperimen B (foto asli ke CNN) dan C (hasil PCD ke CNN), serta perbandingan A/B/C.
Data dan PCD memakai `../../data_proses/` dan `../pcd.py`, `../pcd_v2.py` (M1). Pembagian sama dengan Eksperimen A:
latih 240 foto (pengecoh tidak dipakai), validasi 40 foto (Andhika sore), uji 130 foto (semua foto Fahrezel).

## Isi folder

| File | Fungsi |
| --- | --- |
| `eksperimen_bc.py` | Progress 2: B dan C (C1 potongan plafon, C2 mask, C3 [V, mask, V plafon]) dengan MobileNetV2, mode beku dan fine-tune, 5 seed |
| `evaluasi_pcd_f1.py` | Akurasi dan F1 varian PCD dengan ambang dari data latih |
| `p3_dl.py` | Progress 3: B dan C3 final, `python p3_dl.py mnv2` atau `effb0`, 5 seed |
| `p3_dl_V.py` | Ablasi input V saja (tanpa warna, tanpa mask) |
| `a_final.py` | Reproduksi model A (WeightedKNN PCD9 + EXIF hasil tuning M2) dan simpan untuk demo. Butuh `tuning_alternatif_m2.py` dan `hasil_m2_*` dari branch `fahrezel/eksperimen-ml` |
| `analisis.py` | Tabel utama, akurasi per kondisi, McNemar, overlap salah, voting |
| `fig_final.py` | Gambar contoh berhasil/gagal (CAM) dan confusion matrix, ditulis ke `./fig` |
| `p3_dl_warna.py` | C berwarna (23 Nov): B, C3, CS (diredupkan di luar mask), C4 (RGB + mask 4 kanal) dengan MobileNetV2 |
| `bandingkan.py`, `antre.sh` | Perbandingan backbone (ResNet50, MobileNetV2, DenseNet121, ConvNeXt-Tiny, EfficientNetB0) untuk B dan C4, head-only vs fine-tune |
| `rekap.py` | Rekap hasil backbone ke `rekap.csv` + McNemar vs A |
| `Analisis_M3_Progress3.ipynb` | Notebook analisis akhir Progress 3 (tabel A/B/C, backbone, ablasi, per kondisi, McNemar, CAM) |

Hasil: `../../hasil_m3/progress2/` dan `../../hasil_m3/progress3/` (termasuk `banding_backbone/` dan `C_berwarna/`). Demo: `../../Demo/` (model demo dilatih dengan `latih_resnet_demo.py` dan `latih_resnet_C4_demo.py`).

## Cara menjalankan

Dari root repo:

```
pip install -r Paket_Andhika_Lampu/Kode/dl/requirements.txt
python Paket_Andhika_Lampu/Kode/dl/p3_dl.py mnv2
python Paket_Andhika_Lampu/Kode/dl/a_final.py
python Paket_Andhika_Lampu/Kode/dl/analisis.py
```

Bobot ImageNet diunduh otomatis oleh Keras. Hasil fine-tune bisa sedikit berbeda antar komputer.

## Ringkasan hasil (130 foto uji, Akurasi)

A 0,915; B MobileNetV2 0,87 ± 0,03 (rata-rata 5 model 0,89); C3 0,84 ± 0,02 (rata-rata 5 model 0,85).
