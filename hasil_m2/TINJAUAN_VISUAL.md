# Tinjauan visual awal — contoh error KNN

Delapan foto berikut diperiksa dari pasangan foto asli/mask pada `error_KNN.png`.
Ini pemeriksaan contoh, bukan pelabelan ulang seluruh dataset. Label sumber tetap
dipertahankan. Penyebab di bawah menjelaskan informasi yang terlihat pada foto
dan mask; mekanisme keputusan model belum diuji melalui ablation.

| Foto | Error | Pengamatan visual |
|---|---|---|
| `fahrezel_closeup_mati_05.jpg` | FP | Armatur lampu terlihat gelap, tetapi mask menyimpan garis putih tipis pada area armatur. Refleksi pada permukaan armatur dapat menyerupai sinyal lampu menyala. |
| `fahrezel_kelas1_pagi_buka_mati_t5_1.jpg` | FP | Mask menangkap bintik/garis terang di armatur kanan atas dan area plafon, meskipun label lampu mati. Bercak putih kecil tidak cukup untuk menyatakan lampu menyala. |
| `fahrezel_kelas1_pagi_buka_mati_t5_2.jpg` | FP | Sudut hampir sama dengan foto sebelumnya; bintik terang di armatur kanan atas masih lolos mask. Dua foto berdekatan bukan dua bukti visual yang independen. |
| `fahrezel_kelas1_pagi_tutup_mati_t1_1.jpg` | FP | Bintik terang pada armatur kanan atas lolos mask. Tirai tutup tetap memungkinkan cahaya luar masuk; sumber pasti refleksi tidak dapat dipastikan hanya dari foto ini. |
| `fahrezel_closeup_menyala_03.jpg` | FN | Lampu menyala terlihat di bagian bawah foto, sementara 30% atas didominasi AC dan plafon. Mask kosong: ROI tetap menghilangkan bukti lampu yang sebenarnya terlihat. |
| `fahrezel_kelas1_pagi_buka_menyala_t2_2.jpg` | FN | Lampu menyala terlihat di bagian tengah foto, di bawah ROI 30% atas. Mask kosong. Batas ROI tidak selalu mengikuti posisi plafon/lampu pada semua sudut kamera. |
| `fahrezel_kelas2_siang_buka_menyala_t3_1.jpg` | FN | Foto memperlihatkan dinding, TV, papan tulis, dan meja; lampu plafon tidak terlihat. Mask kosong. Kondisi lampu tidak dapat dibuktikan langsung dari objek lampu pada foto ini. |
| `fahrezel_kelas2_siang_buka_menyala_t3_2.jpg` | FN | Kasus serupa foto sebelumnya: lampu plafon di luar frame dan mask kosong. Model bergantung pada petunjuk tidak langsung yang juga dapat dipengaruhi cahaya matahari. |

## Implikasi

- FP pada contoh ini menunjukkan armatur lampu mati pun bisa menghasilkan
  bercak putih yang lolos segmentasi. Fitur bentuk membantu mendeskripsikan
  bercak, tetapi tidak menjamin membedakan refleksi dari emisi lampu.
- Dua FN menunjukkan kelemahan ROI tetap, sedangkan dua lainnya menunjukkan
  keterbatasan pengambilan foto. Keduanya memerlukan penanganan yang berbeda.
- Jika dua citra menghasilkan mask kosong yang sama, fitur berbasis mask saja
  tidak bisa membedakan labelnya. Menambah algoritma ML tidak memulihkan
  informasi yang sudah dihilangkan oleh PCD.
- Perbaikan berikutnya perlu dibahas dengan M1: cakupan ROI, fitur tambahan
  dari foto, atau standar foto yang memastikan lampu masuk frame. Itu adalah
  eksperimen lanjutan; angka test yang sekarang tidak lagi menjadi test baru.

## Catatan perbandingan

Di hasil ini KNN mencapai accuracy 0,815/F1 0,829; SVM dan RF mencapai
accuracy 0,769/F1 0,792. Ketiganya belum melampaui hasil aturan satu fitur
PCD M1 yang tersimpan (accuracy 0,838/F1 0,844 pada test yang sama).
Jadi belum ada bukti penambahan ML meningkatkan hasil pipeline ini.

Ketiga model sama-sama mendapat F1 dan accuracy validasi 1,0. Pemilihan
model melalui aturan seri tetap menghasilkan SVM, meskipun KNN tertinggi
di test. Ini menunjukkan validasi satu ruang/sesi terlalu mudah untuk
membedakan kemampuan generalisasi ketiga model.
