# Perbandingan fitur citra dan EXIF

Kami membandingkan enam kelompok fitur pada SVM, Random Forest, dan KNN:

| Kelompok | Isi |
|---|---|
| Mask16 | Fitur mask dari eksperimen M2 awal |
| PCD9 | Sembilan fitur M1, termasuk rasio multi-ambang, persentil V, dan warna LAB |
| EXIF2 | log2 ISO dan log2 exposure time dalam detik |
| EXIF5 | EXIF2 ditambah aperture, focal length ekuivalen 35 mm, dan bias exposure |
| PCD9_EXIF2 | PCD9 + EXIF2 |
| PCD9_EXIF5 | PCD9 + EXIF5 |

## Pemilihan model

Kami memilih parameter melalui leave-one-room-out (LORO) pada 200 foto kelas
train di tiga ruang. Urutan penilaian: rata-rata F1 antar ruang, accuracy, lalu
urutan kandidat jika masih seri. Setelah itu kami melatih model pada 240 foto
train, termasuk close-up. Validasi 40 foto dan test 130 foto hanya untuk evaluasi.

Cara ini berbeda dari baseline awal yang memilih parameter melalui 40 foto
validasi. Karena itu kami melatih ulang Mask16 sebagai pembanding pada protokol
yang sama. Scaler dan pengisian metadata kosong belajar dari train tiap fold.
Satu foto test tanpa EXIF tetap ikut evaluasi.

Pilihan keseluruhan berdasarkan CV: **PCD9_EXIF2 / KNN**.

## Hasil

| feature_set | model | cv_f1 | accuracy_val | accuracy | precision | recall | f1 | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mask16 | SVM | 0.9097 | 1.0000 | 0.7692 | 0.7108 | 0.9077 | 0.7973 | 24 | 6 |
| Mask16 | RandomForest | 0.9137 | 1.0000 | 0.7692 | 0.7215 | 0.8769 | 0.7917 | 22 | 8 |
| Mask16 | KNN | 0.9089 | 1.0000 | 0.7615 | 0.7125 | 0.8769 | 0.7862 | 23 | 8 |
| PCD9 | SVM | 0.9418 | 1.0000 | 0.8462 | 0.8358 | 0.8615 | 0.8485 | 11 | 9 |
| PCD9 | RandomForest | 0.9118 | 1.0000 | 0.8077 | 0.7703 | 0.8769 | 0.8201 | 17 | 8 |
| PCD9 | KNN | 0.9448 | 1.0000 | 0.8538 | 0.8382 | 0.8769 | 0.8571 | 11 | 8 |
| EXIF2 | SVM | 0.8082 | 0.5750 | 0.7615 | 0.6771 | 1.0000 | 0.8075 | 31 | 0 |
| EXIF2 | RandomForest | 0.8144 | 0.4500 | 0.7308 | 0.6705 | 0.9077 | 0.7712 | 29 | 6 |
| EXIF2 | KNN | 0.8181 | 0.4500 | 0.6846 | 0.6395 | 0.8462 | 0.7285 | 31 | 10 |
| EXIF5 | SVM | 0.8526 | 0.5000 | 0.4923 | 0.0000 | 0.0000 | 0.0000 | 1 | 65 |
| EXIF5 | RandomForest | 0.8166 | 0.5000 | 0.4923 | 0.0000 | 0.0000 | 0.0000 | 1 | 65 |
| EXIF5 | KNN | 0.7930 | 0.5000 | 0.4923 | 0.0000 | 0.0000 | 0.0000 | 1 | 65 |
| PCD9_EXIF2 | SVM | 0.9315 | 1.0000 | 0.8615 | 0.8615 | 0.8615 | 0.8615 | 9 | 9 |
| PCD9_EXIF2 | RandomForest | 0.9118 | 1.0000 | 0.8385 | 0.8143 | 0.8769 | 0.8444 | 13 | 8 |
| PCD9_EXIF2 | KNN | 0.9611 | 1.0000 | 0.8615 | 0.8406 | 0.8923 | 0.8657 | 11 | 7 |
| PCD9_EXIF5 | SVM | 0.9344 | 1.0000 | 0.8538 | 0.8594 | 0.8462 | 0.8527 | 9 | 10 |
| PCD9_EXIF5 | RandomForest | 0.9118 | 1.0000 | 0.8231 | 0.7917 | 0.8769 | 0.8321 | 15 | 8 |
| PCD9_EXIF5 | KNN | 0.9572 | 1.0000 | 0.8692 | 0.9138 | 0.8154 | 0.8618 | 5 | 12 |

Pilihan model per kelompok fitur:

- Mask16: RandomForest
- PCD9: KNN
- EXIF2: KNN
- EXIF5: SVM
- PCD9_EXIF2: KNN
- PCD9_EXIF5: KNN

![Perbandingan fitur](perbandingan_fitur.png)

## Batasan

Kami sudah melihat test pada pengembangan sebelumnya, jadi hasil ini masih
eksploratif. Kamera dan pemotret saling terkait, sementara ruang 3.14 muncul
di train dan test. Metadata dapat menjadi petunjuk perangkat; perbaikan di sini
belum membuktikan kinerja pada kamera lain. PCD9 memakai pengaturan bawaan M1.

Model yang menggunakan EXIF memerlukan metadata saat prediksi. ISO dan shutter
speed menggambarkan pengaturan kamera untuk seluruh adegan, bukan pengukuran
langsung kondisi lampu plafon.
