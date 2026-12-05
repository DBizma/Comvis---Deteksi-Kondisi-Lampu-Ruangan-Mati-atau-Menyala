# Fine-tuning PCD9 + ISO/shutter

Kami mempertahankan fitur dan pembagian data dari eksperimen EXIF, lalu
memperluas pencarian parameter: $candidate_counts.

KNN mencoba scaler, jumlah tetangga, bobot, dan jenis jarak. SVM mencoba kernel,
C, gamma, scaler, dan class weight. Random Forest mencoba kedalaman, ukuran
daun, jumlah fitur per pemisahan, dan class weight dengan 200 pohon.

Kami memilih parameter melalui LORO pada foto kelas train. Setelah itu kami
menguji ambang keputusan dari prediksi out-of-fold train. Close-up ikut
pelatihan final, tetapi tidak ikut LORO karena nomor ruangnya tidak tersedia.

Pilihan berdasarkan CV: **$selected**.

## Sebelum tuning

$baseline

## Sesudah tuning

$results

## Parameter

$parameters

## Perubahan prediksi

$comparison

## Batasan

Pencarian memakai tiga ruang dan skor CV yang sama secara berulang. Kami tidak
menggunakan nested CV, sehingga skor pilihan cenderung optimistis. Test juga
sudah dianalisis pada putaran sebelumnya. Konfirmasi hasil pada foto baru.

Model lama tetap tersimpan. Varian `parameter_ambang` perlu
`finetune_m2.predict_bundle()` agar prediksi memakai ambang yang tersimpan.
