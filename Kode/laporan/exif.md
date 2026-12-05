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

Pilihan keseluruhan berdasarkan CV: **$selected**.

## Hasil

$results

Pilihan model per kelompok fitur:

$selections

![Perbandingan fitur](perbandingan_fitur.png)

## Batasan

Kami sudah melihat test pada pengembangan sebelumnya, jadi hasil ini masih
eksploratif. Kamera dan pemotret saling terkait, sementara ruang 3.14 muncul
di train dan test. Metadata dapat menjadi petunjuk perangkat; perbaikan di sini
belum membuktikan kinerja pada kamera lain. PCD9 memakai pengaturan bawaan M1.

Model yang menggunakan EXIF memerlukan metadata saat prediksi. ISO dan shutter
speed menggambarkan pengaturan kamera untuk seluruh adegan, bukan pengukuran
langsung kondisi lampu plafon.
