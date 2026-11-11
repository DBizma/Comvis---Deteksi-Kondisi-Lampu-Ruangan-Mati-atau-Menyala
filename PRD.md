# PRD – Deteksi Kondisi Lampu Ruangan: Mati atau Menyala

---

## 1. Masalah

Lampu kelas sering dibiarkan menyala saat ruangan kosong, terutama siang hari ketika cahaya matahari sudah cukup. Pengecekan manual tidak praktis untuk banyak ruangan. Sistem yang bisa menilai dari satu foto apakah lampu ruangan mati atau menyala adalah langkah awal menuju pemantauan otomatis (misalnya dari CCTV) dan penghematan listrik kampus.

Tantangannya bukan sekadar *"foto terang = lampu nyala"*. Saat tirai dibuka siang hari, ruangan dengan lampu mati bisa lebih terang daripada ruangan malam dengan lampu menyala. Pantulan di kaca/papan tulis dan lampu koridor juga bisa menipu.

---

## 2. Tujuan

1. **Klasifikasi:** Mengklasifikasikan foto ruang kelas di FILKOM UB menjadi kondisi **mati** atau **menyala**.
2. **Komparasi Metode:** Membandingkan 3 pendekatan (Eksperimen A, B, C) dan menjelaskan secara kritis pengaruh Pengolahan Citra Digital (PCD) terhadap hasil.
3. **Prototipe/Demo:** Menyediakan demo sederhana (notebook/aplikasi) untuk menguji foto baru.

> [!NOTE]
> **Di luar cakupan:** Menghitung jumlah lampu, mendeteksi lampu rusak, dan pemrosesan video real-time.

---

## 3. Definisi Kelas

| Kelas | Label | Keterangan / Arti |
|---|:---:|---|
| **Menyala** | `1` | Minimal satu lampu utama plafon di ruangan tersebut terlihat menyala. |
| **Mati** | `0` | Semua lampu utama plafon mati, meskipun ruangan terlihat terang oleh matahari atau sumber cahaya lain. |

> [!IMPORTANT]
> *Cove light*/lampu dekoratif, lampu ruang sebelah (yang terlihat lewat kaca), dan lampu koridor **tidak dihitung**.

---

## 4. Data

- **Sumber:** Data primer, difoto langsung di Gedung F FILKOM UB pada jam kerja (24 Okt, 29 Okt, 4–5 Nov 2026).
  - Ruang per sesi (lihat `ruang.csv`): `3.14` (Bisma pagi dan sore, Ajel siang), `3.17` (Andhika pagi dan siang), `3.12` (Ajel pagi dan sore), `3.15` (Bisma siang), `4.13` (Andhika sore).
  - Ruang siang/sore: Masih dicatat di `ruang.csv`.
- **Skenario per Sesi (40 foto):**  
  $$\text{Tirai (Buka/Tutup)} \times \text{Lampu (Mati/Menyala)} \times 5\text{ Titik} \times 2\text{ Foto}$$
  Tiap anggota mengambil 3 sesi (pagi, siang, sore) + 10 foto *close-up* lampu (pagi).
- **Target:** 130 foto per orang, total sekitar $\pm 390\text{–}410$ foto.  
  *Status 5 Nov:* Semua sesi sudah difoto; sisa penyortiran folder (foto sore baru Andhika belum dipilah, 10 foto siang Ajel salah folder).
- **Kamera:**
  - Samsung Galaxy S23 Ultra (JPG $4000 \times 2252$)
  - Samsung Galaxy A17 (HEIC)
  - iPhone 15 (HEIC, memuat metadata GPS $\rightarrow$ wajib dibuang)
- **Privasi:** Tidak ada wajah manusia sebagai objek; metadata EXIF/GPS dibersihkan saat preprocessing.
- **Bukti Akuisisi:** Foto dokumentasi bersama tanggal 24 Okt + file foto mentah asli tersimpan di Google Drive.
- **Struktur Lokasi Drive:**  
  `Drive Comvis Proyek/Data Primer/<Nama>-Foto/kelas_<N>_<waktu>/<buka|tutup>_<mati|menyala>/`

---

## 5. Pipeline

```
Data Primer UB ──> Preprocessing Dasar ──┬──> PCD ──> Ekstraksi Fitur ──> ML Klasik
                                         └──> Deep Learning (Raw vs PCD)
```

| Tahap | Isi & Detail Teknis | Penanggung Jawab Utama |
|---|---|:---:|
| **Preprocessing Dasar** | Konversi HEIC $\rightarrow$ JPG, `exif_transpose`, resize sisi terpanjang ke 1024 px, hapus EXIF, penamaan ulang (*rename*), simpan metadata (`preprocess.py`). | **M1** |
| **PCD** | Konversi ruang warna HSV/LAB, koreksi gamma, CLAHE, filter Gaussian/Median, thresholding (ambang tetap / Otsu), operasi morfologi, *connected components*, ROI area plafon. | **M1** |
| **Fitur** | Statistik kecerahan kanal V/L, rasio piksel sangat terang (seluruh citra / area atas), jumlah dan luas blob terang, histogram V, analisis tekstur bila dibutuhkan. | **M2** |
| **ML Klasik** | Minimal 2 metode: Support Vector Machine (SVM), Random Forest (RF), K-Nearest Neighbors (KNN). | **M2** |
| **Deep Learning** | CNN Transfer Learning (misalnya MobileNetV2) dievaluasi pada citra raw dan citra hasil PCD. | **M3** |
| **Demo** | Antarmuka notebook/web sederhana: Pengguna mengunggah foto $\rightarrow$ sistem menampilkan label prediksi + visualisasi mask lampu. | **M3** |

---

## 6. Eksperimen Wajib

| Kode | Masukan Citra | Model |
|:---:|---|---|
| **A** | Citra PCD $\rightarrow$ Fitur Handcrafted | ML Klasik: SVM, RF (dan/atau KNN) |
| **B** | Citra Raw (hanya resize) | CNN (Deep Learning) |
| **C** | Citra PCD | CNN (arsitektur sama persis dengan Eksperimen B) |

### Tujuan Komparasi:
- **B vs C:** Mengukur dampak langsung tahapan PCD terhadap performa Deep Learning.
- **A vs C:** Membandingkan performa antara metode Machine Learning klasik dengan Deep Learning pada masukan hasil PCD yang sama.

---

## 7. Evaluasi

- **Metrik:** Accuracy dan F1-Score (kelas positif = *menyala*), dilengkapi dengan Confusion Matrix.
- **Skema Pembagian Data:** Berdasarkan orang/ruang (*Leave-One-Person-Out* atau *Leave-One-Room-Out*), bukan diacak per foto (*random split*), guna mencegah data leakage dari titik/sudut pemotretan yang hampir identik.
- **Analisis Mendalam:**
  - Hasil evaluasi per kondisi spesifik (tirai buka vs tutup, waktu pagi/siang/sore).
  - Analisis *failure cases* (contoh foto gagal prediksi beserta investigasi penyebabnya).
  - *Ablation study* untuk tahapan-tahapan PCD.
- **Baseline Awal (Progress 1):**  
  Menggunakan satu fitur `rasio_terang_atas` dengan aturan ambang batas (*thresholding*) pada 36 foto sampel:
  - **Accuracy:** $0{,}78$
  - **F1-Score:** $0{,}79$  
  *(Kesalahan prediksi terbanyak terjadi pada skenario tirai buka + lampu mati).*

> [!TIP]
> Penilaian dosen menekankan pemahaman dan penjelasan kritis mengenai alasan metode berhasil atau gagal, bukan sekadar mengejar angka metrik tertinggi.

---

## 8. Pembagian Peran

| Peran | Mahasiswa | Tanggung Jawab Utama |
|---|---|---|
| **M1 – Data & PCD** | **Andhika** | Skenario akuisisi, pelabelan data, Exploratory Data Analysis (EDA), pipeline preprocessing, dan perancangan pipeline PCD terbaik. |
| **M2 – Fitur & ML** | **Fahrezel (Ajel)** | Ekstraksi fitur handcrafted, normalisasi/seleksi fitur, implementasi $\ge 2$ algoritma ML klasik, dan evaluasi Eksperimen A. |
| **M3 – DL & CV** | **Bisma** | Implementasi Eksperimen B dan C, pipeline inferensi, dan integrasi prototipe demo. |

> [!NOTE]
> Akuisisi data di lapangan tetap dikerjakan bersama oleh seluruh anggota tim. Seluruh anggota wajib memahami end-to-end pipeline proyek.

---

## 9. Timeline dan Luaran

| Tahap | Target Tanggal | Target Capaian & Luaran |
|---|:---:|---|
| **Progress 1** | 11–12 Nov 2026 | Dokumen proposal, sampel dataset, perencanaan pipeline PCD, dan skema evaluasi ($\pm 20\%$). |
| **Progress 2** | 18–19 Nov 2026 | Dataset berlabel lengkap, ringkasan statistik & EDA, eksperimen perbandingan PCD, modul fitur, $\ge 2$ model ML beserta metrik evaluasi awal ($\pm 55\%$). |
| **Progress 3** | 25–26 Nov 2026 | Dataset final terverifikasi, pipeline PCD tetap (*locked*), model Raw+DL dan PCD+DL selesai dilatih, tabel komparasi performa, dan demo awal ($\pm 80\text{–}85\%$). |
| **Final** | 2–3 Des 2026 | Live demo sistem, laporan akhir (LaTeX), slide presentasi (PPT), repositori GitHub rapi, serta dataset publik beserta dokumentasinya ($100\%$). |

---

## 10. Manajemen Risiko

| Risiko | Rencana Mitigasi & Penanganan |
|---|---|
| **Cahaya matahari luar membuat foto lampu mati terlihat sangat terang** | Fokus pada fitur berbasis blob terang di Region of Interest (ROI) plafon, bukan kecerahan global. Lakukan analisis terpisah untuk kondisi tirai buka vs tutup. |
| **Keragaman ruangan terbatas (hanya 3.12, 3.14, 3.15, 3.17, 4.13)** | Gunakan skema data split per ruang/orang; cantumkan secara eksplisit keterbatasan generalisasi model pada laporan akhir. |
| **Perbedaan perangkat kamera dan resolusi foto** | Terapkan standarisasi dimensi melalui resize seragam; jadikan jenis kamera sebagai salah satu faktor analisis performa. |
| **Foto salah folder atau terduplikasi** | Validasi duplikasi via hashing MD5 pada `preprocess.py`; jalankan skrip verifikasi konsistensi jumlah foto (mis. cek "10 foto per folder") sebelum pemrosesan data. |
| **Kebocoran data privasi (GPS / metadata kamera)** | Hapus metadata EXIF dan GPS secara otomatis pada tahap preprocessing sebelum dataset dipublikasikan. |
