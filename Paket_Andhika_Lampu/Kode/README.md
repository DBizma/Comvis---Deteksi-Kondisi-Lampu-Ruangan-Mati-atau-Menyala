# Kode Progress 1 – Deteksi Kondisi Lampu Ruangan

1. Unduh folder Drive `Comvis Proyek/Data Primer` (klik kanan > Download), ekstrak ke `Projek Kelompok/Data Primer/`.
   File di Drive tidak diubah sama sekali.
2. Pasang library: `pip install pillow pillow-heif opencv-python numpy pandas matplotlib`
3. Lengkapi `ruang.csv` (ruang sesi siang/sore).
4. Jalankan dari folder `Kode/`:
   `python preprocess.py --src "../Data Primer" --dst "../data_proses" --ruang ruang.csv`
   Hasil: `data_proses/*.jpg` (sisi panjang 1024 px, tanpa EXIF), `metadata.csv`, `statistik.csv`.
5. Buka `baseline_pcd.ipynb`, Run All. Hasil fitur tersimpan di `data_proses/fitur_baseline.csv`.

Pemilik: preprocess.py = Bisma, baseline_pcd.ipynb = Fahrezel (peninjau), repo GitHub = Andhika.
