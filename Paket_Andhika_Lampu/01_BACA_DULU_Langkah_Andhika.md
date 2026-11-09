# Langkah Kerja Andhika – Proyek Deteksi Kondisi Lampu Ruangan

Dibuat 8 November 2026. Kalau ada yang tidak jelas, tanya Bisma (ketua).

## Peranmu

Kamu **Mahasiswa 1 – Data & PCD**, yaitu tahap pertama pipeline:
Data Primer UB → **PCD** → Fitur → ML → DL → Evaluasi → Demo.
Hasil kerja M1 (dataset bersih + preprocessing terpilih) dipakai langsung oleh M2 Fahrezel/Ajel (fitur + ML) dan M3 Bisma (DL + demo).
Di Progress 1 kamu juga presenter **slide 2–5** (Masalah, Objek & Tujuan, Kelas Target, Job Desk) di `Progress1_Lengkap.pptx`.

## Jadwal penting

| Tanggal | Acara | Yang harus siap darimu |
| --- | --- | --- |
| **Selasa 10 Nov** | batas internal | Langkah A1–A4 selesai |
| **11–12 Nov** | Progress 1 (±20%) | Presentasi slide 2–5 |
| **Minggu 15 Nov** | batas internal M1 | `data_proses/` + `metadata.csv` + varian PCD diserahkan ke Ajel (M2) & Bisma (M3) |
| **18–19 Nov** | Progress 2 (±55%) | Statistik dataset, EDA, perbandingan PCD |
| 25–26 Nov | Progress 3 | Pipeline PCD sudah final (dipakai Eksperimen C) |
| 2–3 Des | Final | Dataset publik + dokumentasi |

## A. Sebelum Progress 1 (selesai Selasa 10 Nov)

**A1. Pilah 40 foto sore baru kamu di Drive.**
Folder: Drive `Comvis Proyek/Data Primer/Andika-Foto/kelas_3_sore/`. Ke-40 file `20261105_*.heic` masih di root folder. Pindahkan sesuai jam di nama file:

| Rentang nama file | Pindah ke subfolder |
| --- | --- |
| 20261105_161930 – 162015 | `tutup_mati` |
| 20261105_162047 – 162117 | `buka_mati` |
| 20261105_162138 – 162209 | `buka_menyala` |
| 20261105_162240 – 162305 | `tutup_menyala` |

Cek tiap subfolder isinya tepat 10 foto. Jangan sentuh folder `_arsip_sore_lama_29okt`.
(Pemetaan ini dari urutan waktu pemotretan; buka 1–2 foto per kelompok untuk memastikan.)

**A2. Hapus 100 file asli di root `Andika-Foto/kelas_1_pagi/` (50) dan `Andika-Foto/kelas_2_siang/` (50).**
Isinya sama persis dengan foto di subfolder dan `bebas/closeup_*` (sudah dicek per isi file), jadi root boleh dikosongkan. File itu milik akunmu, jadi hanya kamu yang bisa menghapusnya.

**A3. Catat nomor ruang sesi siang dan sore** kamu ke `Kode/ruang.csv` (kolom `ruang`), lalu kirim ke Bisma. Minta juga Ajel mengisi miliknya. Tambahkan baris sore (contoh: `andhika,kelas_3_sore,3.xx,2026-11-05`).

**A4. Latihan slide 2–5** di `PPT/Progress1_Lengkap.pptx`. Isi NIM-mu di slide judul kalau masih placeholder.

## B. Pekerjaan M1 untuk Progress 2 (target Minggu 15 Nov)

**B1. Siapkan lingkungan.**
`pip install pillow pillow-heif opencv-python numpy pandas matplotlib scikit-learn`

**B2. Dataset lengkap sudah ada di zip ini:** `Data/Data Primer/` (unduhan Drive 8 Nov, 422 foto asli, sudah dirapikan, lihat `Data/CATATAN_DATASET.txt`). Ekstrak ke `Projek Kelompok/Data Primer/`. Jangan ubah isi folder itu (file asli harus tetap utuh sebagai bukti data mentah). Langkah A1–A2 tetap perlu dikerjakan supaya Drive sama rapinya dengan salinan ini.

**B3. Jalankan preprocessing dasar.** Dari folder `Kode/`:
```
python preprocess.py --src "../Data Primer" --dst "../data_proses" --ruang ruang.csv
```
Hasil: `data_proses/*.jpg` (sisi panjang 1024 px, orientasi dibetulkan, EXIF/GPS dibuang), `metadata.csv`, `statistik.csv`.
Periksa output terminal: setiap folder kelas harus "10 foto". Kalau ada tanda `<- bukan 10`, cek foldernya.

**B4. EDA dataset** (notebook baru `eda.ipynb`):
- Tabel jumlah foto per orang × sesi × tirai × label (dari `statistik.csv`). Target: 130 per orang, total ±400.
- Contoh grid foto per kondisi (buka/tutup × mati/menyala × pagi/siang/sore).
- Histogram kecerahan (kanal V HSV dan L LAB) per label dan per tirai.
- Catat foto bermasalah: blur, lampu tidak masuk frame, silau, pantulan.

**B5. Eksplorasi dan perbandingan PCD** (notebook `pcd_eksplorasi.ipynb`). Minimal coba:

| Tahap | Variasi yang dicoba |
| --- | --- |
| Ruang warna | Grayscale, HSV (V), LAB (L) |
| Enhancement | Gamma (0,5 / 1,5), CLAHE pada kanal L |
| Filtering | Gaussian 5×5, Median 5×5 |
| Segmentasi | Threshold tetap (V ≥ 240, S ≤ 60), Otsu, adaptive |
| Morfologi | Opening lalu closing, connected components (jumlah dan luas blob terang) |
| ROI | Setengah atas citra (area plafon) vs citra penuh |

Untuk tiap varian, tunjukkan citra sebelum/sesudah dan apakah blob lampu menyala makin jelas terpisah dari cahaya jendela. Pakai `baseline_pcd.ipynb` sebagai titik awal (fitur terbaik sekarang `rasio_terang_atas`, Acc 0,78 / F1 0,79 di 36 foto sampel; gagal utamanya tirai buka + lampu mati).

**B6. Tetapkan 1 pipeline PCD terbaik** dan tulis alasannya (3–5 kalimat). Simpan sebagai fungsi `pcd(img)` di `Kode/pcd.py` supaya M2 dan M3 bisa memanggil fungsi yang sama.

**B7. Serahkan ke M2 & M3** (paling lambat Minggu 15 Nov):
- `data_proses/raw/` → citra resize saja (untuk Eksperimen B: Raw + DL)
- `data_proses/pcd/` → citra hasil `pcd()` (untuk Eksperimen A dan C)
- `metadata.csv` dengan kolom `file, nama, sesi, ruang, tirai, label`, plus kolom `split` (usulan: pembagian per orang/ruang supaya foto dari ruang yang sama tidak bocor ke train dan test sekaligus)

**B8. Bahan slide Progress 2 bagianmu:** statistik dataset, contoh variasi data, EDA, perbandingan hasil preprocessing, dan masalah yang ditemukan.

## Aturan yang perlu diingat

- Label hanya 2: **mati** (0) dan **menyala** (1). "Lampu ruangan" = lampu utama plafon; cove light/lampu dekoratif, lampu ruang sebelah, dan lampu koridor tidak dihitung.
- Foto pengecoh (milik Bisma) dilabel mati/menyala biasa, bukan kelas ketiga; kemungkinan tidak dipakai (belum final).
- Jangan menghapus atau memindah file dataset orang lain di Drive. Ubah hanya salinan lokal.
- Sebelum dataset dipublikasikan, pastikan EXIF/GPS sudah dibuang (foto iPhone Ajel mengandung GPS). `preprocess.py` sudah membuangnya.
- Semua anggota harus paham seluruh pipeline: dosen bisa menanyai siapa saja tentang bagian apa saja.

## Isi zip ini

| File/folder | Gunanya |
| --- | --- |
| `01_BACA_DULU_Langkah_Andhika.md` | dokumen ini |
| `02_PRD_Deteksi_Lampu.md` | gambaran lengkap proyek |
| `Kode/` | `preprocess.py`, `baseline_pcd.ipynb`, `ruang.csv`, `README.md` |
| `Spreadsheet/` | aturan, job desk, timeline dari dosen (versi terbaru) |
| `PPT/Progress1_Lengkap.pptx` | deck Progress 1 (slide 2–5 bagianmu) |
| `Data/contoh/` | contoh foto per kondisi + 10 foto asli sampel |
| `Data/Data Primer/` | dataset lengkap 3 anggota (422 foto asli + dokumentasi) |
| `Data/CATATAN_DATASET.txt` | jumlah foto per folder dan apa saja yang dirapikan dari unduhan Drive |
