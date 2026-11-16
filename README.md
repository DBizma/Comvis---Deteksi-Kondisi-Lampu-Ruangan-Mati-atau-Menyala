# Deteksi kondisi lampu ruangan

Proyek Computer Vision untuk mengklasifikasikan lampu utama plafon sebagai
mati atau menyala dari satu foto ruangan. Dataset berasal dari ruang kelas
FILKOM UB, dengan variasi waktu pengambilan dan kondisi tirai.

Kami membandingkan fitur PCD + machine learning klasik, citra raw + CNN,
serta citra PCD + CNN. Definisi kelas, pembagian tugas, dan rencana evaluasi
ada di [PRD.md](PRD.md).

- [Data dan pengolahan citra (M1)](Paket_Andhika_Lampu/Kode/README.md)
- [Fitur, pelatihan, dan evaluasi ML (M2)](Paket_Andhika_Lampu/Kode/README_M2.md)

Foto hasil preprocessing dan metadata ada di `Paket_Andhika_Lampu/data_proses/`.
Hasil eksperimen M2 berada di folder `hasil_m2*`. Skrip pelatihan membuat model
secara lokal; `.gitignore` mengecualikan model, cache, konfigurasi pribadi,
dan berkas instruksi agen.
