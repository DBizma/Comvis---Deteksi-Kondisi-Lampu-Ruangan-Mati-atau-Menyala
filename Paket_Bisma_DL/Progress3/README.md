# Kode Progress 3 (M3: Eksperimen B, C, perbandingan)

- p3_dl.py: latih Eksperimen B (foto asli) dan C (C3 = [V, mask PCD, V plafon]) dengan MobileNetV2 (`python p3_dl.py mnv2`) atau EfficientNetB0 (`effb0`), 5 seed.
- p3_dl_V.py: ablasi input V saja (tanpa warna, tanpa mask).
- a_final.py: reproduksi model A hasil tuning Ajel (WeightedKNN PCD9 + EXIF), simpan model untuk demo.
- analisis.py: tabel utama, akurasi per kondisi, McNemar, overlap salah, voting.
- fig_final.py: gambar contoh berhasil/gagal (CAM) dan confusion matrix.
- hasil/: semua CSV hasil. gambar/: gambar untuk PPT.

p3_dl.py dan a_final.py memakai path relatif ke repo. analisis.py, fig_final.py, build_p3.py masih memakai path folder kerja sendiri, sesuaikan bila dijalankan ulang. Data: Paket_Andhika_Lampu/data_proses (repo kelompok).
