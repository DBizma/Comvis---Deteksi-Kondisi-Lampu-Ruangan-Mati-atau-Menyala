# PRD – Deteksi Kondisi Lampu Ruangan: Mati atau Menyala

## 1. Masalah

Lampu kelas sering dibiarkan menyala saat ruangan kosong, terutama siang hari ketika cahaya matahari sudah cukup. Pengecekan manual tidak praktis untuk banyak ruangan. Sistem yang bisa menilai dari satu foto apakah lampu ruangan mati atau menyala adalah langkah awal menuju pemantauan otomatis (misalnya dari CCTV) dan penghematan listrik kampus.

Tantangannya bukan sekadar "foto terang = lampu nyala". Saat tirai dibuka siang hari, ruangan dengan lampu mati bisa lebih terang daripada ruangan malam dengan lampu menyala. Pantulan di kaca/papan tulis dan lampu koridor juga bisa menipu.

## 2. Tujuan

1. Mengklasifikasikan foto ruang kelas di FILKOM UB menjadi **mati** atau **menyala**.
2. Membandingkan 3 pendekatan (Eksperimen A, B, C) dan menjelaskan secara kritis pengaruh PCD terhadap hasil.
3. Menyediakan demo sederhana (notebook/aplikasi) untuk menguji foto baru.

Di luar cakupan: menghitung jumlah lampu, mendeteksi lampu rusak, video real-time.

## 3. Definisi kelas

| Kelas | Arti |
| --- | --- |
| menyala (1) | minimal satu lampu utama plafon di ruangan itu terlihat menyala |
| mati (0) | semua lampu utama plafon mati, meski ruangan terang oleh matahari atau sumber lain |

Cove light/lampu dekoratif, lampu ruang sebelah (lewat kaca), dan lampu koridor tidak dihitung.

## 4. Data

- **Sumber:** data primer, difoto sendiri di Gedung F FILKOM UB pada jam kerja (24 Okt, 29 Okt, 4–5 Nov 2026). Ruang per sesi dicatat di `ruang.csv`: 3.14 (Bisma pagi dan sore, Ajel siang), 3.17 (Andhika pagi dan siang), 3.12 (Ajel pagi dan sore), 3.15 (Bisma siang), 4.13 (Andhika sore).
- **Skenario per sesi (40 foto):** tirai buka/tutup × lampu mati/menyala × 5 titik × 2 foto. Tiap orang 3 sesi (pagi, siang, sore) + 10 close-up lampu (pagi).
- **Target:** 130 foto per orang, ±390–410 total. Status 5 Nov: semua sesi sudah difoto; sisa beres-beres folder (foto sore baru Andhika belum dipilah, 10 foto siang Ajel salah folder).
- **Kamera:** Galaxy S23 Ultra (JPG 4000×2252), Galaxy A17 (HEIC), iPhone 15 (HEIC, ada GPS → wajib dibuang).
- **Privasi:** tidak ada wajah sebagai objek; EXIF/GPS dibuang saat preprocessing.
- **Bukti akuisisi:** foto dokumentasi bersama 24 Okt + foto mentah asli di Drive.
- **Lokasi:** Drive `Comvis Proyek/Data Primer/<Nama>-Foto/kelas_<N>_<waktu>/<buka|tutup>_<mati|menyala>/`.

## 5. Pipeline

```
Data Primer UB → Preprocessing dasar → PCD → Ekstraksi fitur → ML klasik
                                          └──────────────→ Deep Learning → Evaluasi → Perbandingan → Demo
```

| Tahap | Isi | Penanggung jawab utama |
| --- | --- | --- |
| Preprocessing dasar | HEIC→JPG, exif_transpose, resize sisi panjang 1024 px, buang EXIF, rename, metadata (`preprocess.py`) | M1 |
| PCD | ruang warna HSV/LAB, gamma, CLAHE, Gaussian/median, threshold (tetap/Otsu), morfologi, connected components, ROI plafon | M1 |
| Fitur | statistik kecerahan V/L, rasio piksel sangat terang (seluruh/atas), jumlah dan luas blob terang, histogram V, tekstur bila perlu | M2 |
| ML klasik | min. 2 metode: SVM, Random Forest, KNN | M2 |
| Deep Learning | CNN transfer learning (mis. MobileNetV2) pada citra raw dan citra PCD | M3 |
| Demo | notebook/web sederhana: unggah foto → label + mask lampu | M3 |

## 6. Eksperimen wajib

| Kode | Masukan | Model |
| --- | --- | --- |
| A | citra PCD → fitur handcrafted | SVM, RF (dan/atau KNN) |
| B | citra raw (hanya resize) | CNN |
| C | citra PCD | CNN yang sama dengan B |

Perbandingan B vs C menunjukkan dampak PCD pada DL; A vs C membandingkan ML klasik dengan DL pada masukan yang sama.

## 7. Evaluasi

- **Metrik:** Accuracy dan F1 (kelas positif = menyala), plus confusion matrix.
- **Pembagian data:** per orang/ruang (leave-one-person-out atau leave-one-room-out), bukan acak per foto, supaya foto dari titik yang hampir sama tidak bocor ke train dan test.
- **Analisis:** hasil per kondisi (tirai buka vs tutup, pagi/siang/sore), contoh foto yang gagal dan penyebabnya, ablation tahap PCD.
- **Baseline awal (Progress 1):** satu fitur `rasio_terang_atas` dengan ambang, 36 foto sampel: Acc 0,78, F1 0,79. Kesalahan terbanyak pada tirai buka + lampu mati.

Penilaian dosen menekankan penjelasan kenapa metode berhasil/gagal, bukan angka tertinggi.

## 8. Pembagian peran

| Peran | Tanggung jawab | Mahasiswa |
| --- | --- | --- |
| M1 – Data & PCD | skenario akuisisi, pelabelan, EDA, preprocessing, pipeline PCD terbaik | Andhika |
| M2 – Fitur & ML | fitur handcrafted, normalisasi/seleksi, ≥2 ML klasik, evaluasi Eksperimen A | Fahrezel (Ajel) |
| M3 – DL & CV | Eksperimen B dan C, inferensi, integrasi demo | Bisma |

Akuisisi data tetap dikerjakan bertiga. Semua anggota wajib memahami seluruh pipeline.

## 9. Timeline dan luaran

| Tahap | Tanggal | Target |
| --- | --- | --- |
| Progress 1 | 11–12 Nov 2026 | proposal, contoh data, rencana pipeline dan evaluasi (±20%) |
| Progress 2 | 18–19 Nov 2026 | dataset berlabel, statistik, EDA, perbandingan PCD, fitur, ≥2 ML + metrik awal (±55%) |
| Progress 3 | 25–26 Nov 2026 | dataset final, PCD tetap, Raw+DL dan PCD+DL berjalan, tabel perbandingan, demo awal (±80–85%) |
| Final | 2–3 Des 2026 | live demo, laporan LaTeX, PPT, repo GitHub, dataset publik + dokumentasi |

## 10. Risiko

| Risiko | Penanganan |
| --- | --- |
| Cahaya matahari membuat foto lampu mati terlihat terang | fitur berbasis blob sangat terang di ROI plafon, bukan kecerahan global; analisis terpisah per tirai |
| Hanya sedikit ruang (3.12, 3.14, 3.15, 3.17, 4.13) | split per ruang/orang, sebutkan keterbatasan generalisasi di laporan |
| Kamera dan resolusi berbeda | resize seragam; kamera bisa dipakai sebagai faktor analisis |
| Foto salah folder / duplikat | `preprocess.py` lewati duplikat (md5); cek "10 foto per folder" sebelum lanjut |
| Data pribadi (GPS) | EXIF dibuang sebelum dataset publik |
