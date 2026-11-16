# M2: fitur dan machine learning

Bagian ini berisi Eksperimen A untuk klasifikasi lampu mati (`0`) dan menyala
(`1`). Input berasal dari foto dan pipeline PCD M1. Rencana proyek lengkap
ada di [PRD](../../PRD.md).

## Menjalankan

Jalankan dari root repo dengan Python 3.13. Hasil tersimpan memakai
scikit-learn 1.7.2 dan Optuna 4.9.0.

```powershell
python -m pip install -r Paket_Andhika_Lampu/Kode/requirements_tuning.txt
python Paket_Andhika_Lampu/Kode/eksperimen_a.py
python Paket_Andhika_Lampu/Kode/eksperimen_fitur_exif.py
python Paket_Andhika_Lampu/Kode/finetune_m2.py
python Paket_Andhika_Lampu/Kode/tuning_alternatif_m2.py
```

Urutan di atas membuat hasil dari baseline sampai tuning. Skrip memakai lokasi
relatif terhadap file kode, sehingga bisa dipanggil dari direktori lain.
`tuning_alternatif_m2.py --trials 40` mengatur jumlah percobaan per metode.

Pelatihan ulang menimpa hasil pada folder eksperimen masing-masing. Simpan
anotasi manual sebelum mengulang baseline, karena `analisis_error.csv` juga
dibuat ulang. Model `.joblib` tetap ada secara lokal, tetapi tidak masuk Git.

## Isi kode

| File | Kegunaan |
|---|---|
| `fitur_m2.py` | Menghitung 16 fitur mask: luas, bentuk, dan posisi bercak |
| `eksperimen_a.py` | Baseline SVM, Random Forest, dan KNN |
| `eksperimen_a_m2.ipynb` | Membaca hasil baseline dan contoh kesalahan |
| `eksperimen_fitur_exif.py` | Membandingkan fitur mask, PCD9, dan EXIF |
| `finetune_m2.py` | Pencarian parameter dan ambang keputusan |
| `tuning_alternatif_m2.py` | Optuna TPE, pembobotan/seleksi fitur, boosting, dan voting |
| `m2_common.py` | Metrik, evaluasi antar ruang, pemeriksaan sumber, dan laporan |
| `laporan/` | Teks laporan yang dipakai skrip |
| `prediksi_m2.py` | Prediksi foto baru dengan model baseline |

PCD9 berasal dari `pcd_v2.hitung_fitur_pcd_v2()`: rasio terang pada beberapa
ambang, bentuk blob, persentil kecerahan, serta warna LAB. EXIF2 memakai log2
ISO dan log2 exposure time dalam detik. EXIF5 menambahkan aperture, focal length
ekuivalen 35 mm, dan kompensasi exposure. Nama orang, kamera, waktu, dan GPS
tidak menjadi fitur model.

## Pembagian dan evaluasi

Dari 422 foto, eksperimen memakai 410 setelah mengecualikan 12 pengecoh:
train 240, validasi 40, dan test 130. Foto close-up tetap ikut pelatihan final
dan test. Untuk tuning LORO, kami memakai 200 foto kelas train di tiga ruang;
close-up tidak punya nomor ruang.

Baseline awal memilih parameter lewat 40 foto validasi. Eksperimen EXIF dan
tuning memilih rata-rata F1 LORO tertinggi, lalu accuracy jika seri. Imputer,
scaler, dan seleksi fitur belajar dari train tiap fold. Label positif = menyala.
Karena protokolnya berbeda, perbandingan antar putaran perlu menyebut cara
pemilihan modelnya.

## Hasil tersimpan

| Putaran | Laporan |
|---|---|
| Baseline | [hasil_m2](../hasil_m2/LAPORAN_M2.md) |
| Fitur PCD dan EXIF | [hasil_m2_exif](../hasil_m2_exif/LAPORAN_FITUR_EXIF.md) |
| Tuning parameter | [hasil_m2_finetune](../hasil_m2_finetune/LAPORAN_FINETUNING.md) |
| Tuning alternatif | [hasil_m2_alternatif](../hasil_m2_alternatif/LAPORAN_ALTERNATIF.md) |

WeightedKNN pada putaran alternatif mencatat accuracy 0,9154 dan F1 0,9147 pada
130 foto test. Model memakai RobustScaler, 31 tetangga, jarak Euclidean, dan
bobot blok EXIF sekitar 3,91 setelah scaling. Angka tersebut masih eksploratif:
kami sudah melihat test selama pengembangan, kamera terkait dengan pemotret,
dan ruang 3.14 muncul di train/test. Konfirmasi pada foto baru masih diperlukan.

## Prediksi dan pengujian

```powershell
python Paket_Andhika_Lampu/Kode/prediksi_m2.py "C:/foto/ruangan.jpg"
python -m pytest Paket_Andhika_Lampu/Kode -q
```

Perintah prediksi memakai model baseline pilihan validasi. Model alternatif
menyimpan pipeline lengkap dan daftar kolom di dalam bundle `.joblib`; gunakan
fitur yang sesuai. Varian tuning dengan ambang tambahan perlu
`finetune_m2.predict_bundle()`. Buka hanya model dari sumber yang dipercaya.

Notebook membaca hasil tersimpan saat Run All. Ubah `JALANKAN_ULANG` menjadi
`True` untuk melatih ulang baseline. Untuk foto HEIC baru, pasang `pillow-heif`.
