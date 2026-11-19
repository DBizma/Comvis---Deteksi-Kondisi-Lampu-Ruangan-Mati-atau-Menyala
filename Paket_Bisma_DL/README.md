# Paket Bisma: Eksperimen B dan C (Deep Learning)

Penanggung jawab: Bisma (M3, DL & Integrasi). Status: **hasil awal untuk Progress 2**, belum tuning. Target utama DL ada di Progress 3.

## Isi folder

| File | Fungsi |
| --- | --- |
| `Kode/eksperimen_bc.py` | Melatih dan menguji Eksperimen B (foto asli ke CNN) dan C (hasil PCD ke CNN) dengan MobileNetV2 |
| `Kode/evaluasi_pcd_f1.py` | Menghitung ulang Akurasi dan F1 varian PCD (`pcd.py`, `pcd_v2.py`) dengan ambang dari data latih |
| `hasil/hasil_BC.csv` | Ringkasan Akurasi dan F1 tiap input dan mode |
| `hasil/prediksi_test_BC.csv` | Tebakan tiap model untuk 130 foto uji |
| `hasil/hasil_pcd_f1.csv` | Akurasi dan F1 varian PCD |

## Data dan pembagian

Memakai `Paket_Andhika_Lampu/data_proses/raw/` dan `metadata.csv` dari repo ini. Pembagian sama dengan Eksperimen A:
latih 240 foto (12 foto pengecoh tidak dipakai), validasi 40 foto (Andhika sore), uji 130 foto (semua foto Fahrezel).

## Model

- MobileNetV2 pretrained ImageNet (Keras), input 224 x 224.
- Cara 1 (beku): MobileNetV2 tidak diubah, fitur keluarannya diklasifikasi dengan regresi logistik (C dipilih dari validasi).
- Cara 2 (fine-tune): 8 epoch melatih lapisan akhir (lr 1e-3), lalu 8 epoch melatih ulang 30 lapisan teratas (lr 1e-5, BatchNorm tetap beku). Augmentasi flip horizontal dan zoom 10%, kecerahan tidak diubah. Diulang 5 seed, dilaporkan rata-rata.

## Input

- **B**: foto asli (resize saja).
- **C1**: potongan 30% atas (plafon).
- **C2**: mask hasil `pcd()` (3 kanal sama).
- **C3**: 3 kanal [V seluruh foto, mask `pcd()`, V hanya di 30% atas].

## Hasil (130 foto uji, Akurasi / F1)

| Input | Cara 1 (beku) | Cara 2 (fine-tune, rata-rata 5 seed) |
| --- | --- | --- |
| B: foto asli | 0,83 / 0,84 | 0,87 / 0,87 (±0,03) |
| C1: potongan plafon | 0,76 / 0,80 | 0,77 / 0,80 (±0,04) |
| C2: mask PCD | 0,79 / 0,81 | 0,80 / 0,82 (±0,01) |
| C3: V + mask | 0,78 / 0,79 | 0,84 / 0,83 (±0,01) |

Kesimpulan sementara: B terbaik. Input PCD belum membantu CNN. Input Eksperimen C yang dipakai: **C3** (terbaik di antara opsi C dan paling stabil antar seed).

## Cara menjalankan

Dari root repo:

```
pip install -r Paket_Bisma_DL/requirements.txt
python Paket_Bisma_DL/Kode/eksperimen_bc.py     # sekitar 1-1,5 jam di CPU 4 core
python Paket_Bisma_DL/Kode/evaluasi_pcd_f1.py
```

Bobot ImageNet diunduh otomatis oleh Keras saat pertama kali dijalankan. Hasil fine-tune bisa sedikit berbeda antar komputer.

## Progress 3
- `Progress3/`: Eksperimen B dan C final (MobileNetV2 dan EfficientNetB0, 5 seed), ablasi input V saja, perbandingan A/B/C (McNemar, per kondisi, voting), gambar CAM. `a_final.py` butuh `tuning_alternatif_m2.py` dan `hasil_m2_alternatif/` dari branch `fahrezel/eksperimen-ml`.
- `Demo/`: aplikasi web Gradio (`python app.py`) untuk uji foto baru dengan model A, B, C.
- `PPT_Progress3/`: deck, naskah, glosarium, dan penjelasan alur Progress 3.

Ringkasan hasil (130 foto uji): A 0,915; B 0,87 ± 0,03 (rata-rata 5 model 0,89); C 0,84 ± 0,02 (rata-rata 5 model 0,85).
