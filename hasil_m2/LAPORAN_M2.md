# Eksperimen A: baseline M2

Kami menghitung 16 fitur dari mask PCD: luas, bentuk, dan posisi bercak terang.
Label positif adalah lampu menyala. Rasio luas memakai ukuran ROI sebagai pembagi;
luas blob absolut hanya tersimpan sebagai informasi tambahan.

Pembagian foto: {'train': 240, 'val': 40, 'test': 130}. Kami mengecualikan 12 foto pengecoh.
Foto close-up tetap ikut eksperimen.

SVM dan KNN memakai StandardScaler yang belajar dari train. Random Forest
menggunakan fitur tanpa scaling. Kami memilih parameter berdasarkan F1 validasi,
lalu accuracy jika seri. Model pilihan validasi: **SVM**.

## Hasil

| model | split | n | accuracy | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- |
| SVM | train | 240 | 0.9167 | 1.0000 | 0.8333 | 0.9091 |
| SVM | val | 40 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SVM | test | 130 | 0.7692 | 0.7215 | 0.8769 | 0.7917 |
| RandomForest | train | 240 | 0.9292 | 0.9905 | 0.8667 | 0.9244 |
| RandomForest | val | 40 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| RandomForest | test | 130 | 0.7692 | 0.7215 | 0.8769 | 0.7917 |
| KNN | train | 240 | 0.9208 | 0.9903 | 0.8500 | 0.9148 |
| KNN | val | 40 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| KNN | test | 130 | 0.8154 | 0.7733 | 0.8923 | 0.8286 |

![Confusion matrix](confusion_matrix.png)

## Kesalahan

- SVM: 30 salah (22 FP, 8 FN).
- RandomForest: 30 salah (22 FP, 8 FN).
- KNN: 24 salah (17 FP, 7 FN).

Lihat `analisis_error.csv` untuk seluruh kesalahan dan `evaluasi_per_kondisi.csv`
untuk hasil per tirai, waktu, ruang, serta kategori foto.
[Catatan visual](TINJAUAN_VISUAL.md) membahas delapan contoh dari eksperimen awal;
catatan tersebut tidak diperbarui saat pelatihan diulang.

## Batasan

Validasi hanya mencakup 40 foto dari satu sesi/ruang. Ruang 3.14 muncul di train
dan test, dan pengembangan PCD sebelumnya sudah melibatkan test ini. Gunakan
angka di atas sebagai hasil eksplorasi. Foto tanpa lampu di dalam frame juga
tidak menyediakan bukti langsung kondisi lampu.
