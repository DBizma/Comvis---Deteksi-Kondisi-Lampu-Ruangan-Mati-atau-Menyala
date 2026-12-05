# Kode Progress 1 & 2 – Deteksi Kondisi Lampu Ruangan

Semua perintah dijalankan dari folder `Kode/`.

## Tambahan M2 — Fitur & ML

Eksperimen A (SVM, Random Forest, KNN) tersedia di `eksperimen_a_m2.ipynb`.
Petunjuk menjalankan dan definisi fitur: [README_M2.md](README_M2.md).
Hasil pelatihan dan analisis error tersedia di `../hasil_m2/`.

## Isi folder

| File | Fungsi |
| --- | --- |
| `preprocess.py` | Merapikan foto mentah: HEIC jadi JPG, perbaiki orientasi, buang EXIF/GPS, resize 1024 px, buang duplikat. Menghasilkan `data_proses/*.jpg`, `metadata.csv`, `statistik.csv` |
| `ruang.csv` | Nomor ruang tiap sesi (dibaca `preprocess.py`) |
| `eda.ipynb` | Analisis data: jumlah foto, contoh foto, kecerahan, histogram V dan L, foto bermasalah (`data_proses/foto_bermasalah.csv`), audit data mentah dan EXIF (`data_proses/exif_ringkas.csv`), perbedaan antar orang/kamera, waktu dan split, kandidat lampu tak terlihat (`data_proses/kandidat_lampu_tak_terlihat.csv`, kolom `lampu_terlihat` diisi manual) |
| `baseline_pcd.ipynb` | Patokan: aturan ambang satu fitur (kecerahan, rasio terang, blob). Menghasilkan `data_proses/fitur_baseline.csv` |
| `pcd_eksplorasi.ipynb` | Perbandingan variasi PCD (ruang warna, gamma, CLAHE, Gaussian, Median, Otsu, adaptive, morfologi, ukuran ROI) dengan evaluasi latih, val, uji |
| `pcd.py` | Pipeline PCD terpilih: fungsi `pcd(img_bgr)` (mask lampu) dan `hitung_fitur_pcd(img_bgr)` (fitur ringkas). Dipanggil oleh skrip dan notebook lain, tidak dijalankan langsung |
| `pcd_eksplorasi2.ipynb` | Eksplorasi lanjutan sesuai saran dosen: sapuan threshold HSV dan LAB, brightness dan histogram ROI, gamma (tetap dan adaptif), top-hat, ablation connected components, fitur tambahan dan ML. Putaran 2 dari temuan EDA: ROI per kamera, koreksi eksposur, hysteresis, warna blob. Protokol: seleksi dengan LORO, uji dibekukan, bootstrap berkelompok |
| `pcd_v2.py` | Blok bangunan PCD dan `pcd_v2()` (sama dengan `pcd()` bila opsi mati; opsi `gamma_adaptif`, `aspek_max`, `inti_min`), serta `hitung_fitur_pcd_v2()` (9 fitur untuk Eksperimen A). `pcd.py` tetap pipeline resmi |
| `generate_m1_deliverables.py` | Membuat `data_proses/raw/`, `data_proses/pcd/` (mask PNG), serta kolom `split` dan `file_pcd` di `metadata.csv` |

## Urutan menjalankan

1. Data mentah (unduhan Drive `Comvis Proyek/Data Primer`) ada di `../Data/Data Primer/`. Isinya tidak boleh diubah.
2. Pasang library: `pip install pillow pillow-heif opencv-python numpy pandas matplotlib scikit-learn jupyter nbconvert`
3. Pastikan `ruang.csv` lengkap (tidak ada ruang kosong untuk sesi kelas).
4. Preprocessing:
   `python preprocess.py --src "../Data/Data Primer" --dst "../data_proses" --ruang ruang.csv`
   Setiap folder kelas harus "10 foto"; akhir output harus "Tanpa ruang tercatat: 0".
5. Notebook (buka di VS Code lalu Run All, atau `jupyter nbconvert --to notebook --execute --inplace <nama>.ipynb`):
   `eda.ipynb`, lalu `baseline_pcd.ipynb`, lalu `pcd_eksplorasi.ipynb`.
6. Hasil untuk tim ML/DL:
   `python generate_m1_deliverables.py`
   Hasil: `data_proses/raw/` (citra resize), `data_proses/pcd/` (mask biner **PNG**, nama di kolom `file_pcd`), `metadata.csv` dengan kolom `split` (train/val/test).

Catatan: `preprocess.py` menimpa `metadata.csv`, jadi kolom `split` dan `file_pcd` hilang. Jalankan `generate_m1_deliverables.py` lagi setelahnya.

## Pembagian data (kolom `split`)

- `test`: semua foto Fahrezel (ruang 3.12 dan 3.14)
- `val`: foto sore Andhika (ruang 4.13)
- `train`: sisanya (Bisma dan Andhika pagi/siang, termasuk close-up dan foto pengecoh)

Pembagian ini per **orang**, bukan murni per ruang: ruang 3.14 muncul di train (Bisma) dan test (Fahrezel siang).

## Pemilik

- `preprocess.py`: Bisma
- `baseline_pcd.ipynb`: Fahrezel (peninjau)
- `eda.ipynb`, `pcd_eksplorasi.ipynb`, `pcd.py`, `generate_m1_deliverables.py`: Andhika (M1)
- Repo GitHub: Andhika
