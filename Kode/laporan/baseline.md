# Eksperimen A: baseline M2

Kami menghitung 16 fitur dari mask PCD: luas, bentuk, dan posisi bercak terang.
Label positif adalah lampu menyala. Rasio luas memakai ukuran ROI sebagai pembagi;
luas blob absolut hanya tersimpan sebagai informasi tambahan.

Pembagian foto: $split_counts. Kami mengecualikan $excluded foto pengecoh.
Foto close-up tetap ikut eksperimen.

SVM dan KNN memakai StandardScaler yang belajar dari train. Random Forest
menggunakan fitur tanpa scaling. Kami memilih parameter berdasarkan F1 validasi,
lalu accuracy jika seri. Model pilihan validasi: **$selected**.

## Hasil

$results

![Confusion matrix](confusion_matrix.png)

## Kesalahan

$errors

Lihat `analisis_error.csv` untuk seluruh kesalahan dan `evaluasi_per_kondisi.csv`
untuk hasil per tirai, waktu, ruang, serta kategori foto.
[Catatan visual](TINJAUAN_VISUAL.md) membahas delapan contoh dari eksperimen awal;
catatan tersebut tidak diperbarui saat pelatihan diulang.

## Batasan

Validasi hanya mencakup 40 foto dari satu sesi/ruang. Ruang 3.14 muncul di train
dan test, dan pengembangan PCD sebelumnya sudah melibatkan test ini. Gunakan
angka di atas sebagai hasil eksplorasi. Foto tanpa lampu di dalam frame juga
tidak menyediakan bukti langsung kondisi lampu.
