# Glosarium dan Pertanyaan Progress 3

Semua istilah yang muncul di slide Progress 3 (utama dan lampiran). Semua anggota wajib paham semuanya.

## Glosarium

| Istilah | Arti singkat |
|---|---|
| PCD | Pengolahan Citra Digital. Mengolah foto dengan aturan tetap (bukan belajar dari data), misalnya ambang, morfologi, ROI. |
| ROI (plafon 30%) | Region of Interest, area yang diperhatikan. Di kami: 30% bagian atas foto, tempat lampu plafon. |
| HSV | Ruang warna Hue (jenis warna), Saturation (kepekatan warna), Value (kecerahan). |
| V (Value) | Kanal kecerahan 0-255. Lampu menyala punya V sangat tinggi. |
| S (Saturation) | Kepekatan warna. Lampu putih punya S rendah. |
| Ambang (threshold) | Batas nilai. Piksel dengan V ≥ 235 dan S ≤ 75 dianggap "terang putih". |
| Morfologi opening | Erosi lalu dilasi. Menghapus bintik putih kecil (noise). |
| Morfologi closing | Dilasi lalu erosi. Menutup lubang kecil dan menyambung bercak lampu yang terpecah. |
| Connected components | Mengelompokkan piksel putih yang bersambung menjadi satu bercak, lalu bercak bisa dihitung atau dibuang menurut luasnya. |
| Mask | Gambar hitam-putih hasil PCD. Putih = kemungkinan lampu. |
| Pipeline | Urutan langkah dari foto sampai hasil. |
| Fitur | Angka ringkas dari foto, misalnya persentase piksel lampu di plafon. |
| Eksperimen A | PCD + fitur buatan tangan + ML klasik (WeightedKNN). |
| Eksperimen B | Foto asli (mentah) langsung ke CNN. |
| Eksperimen C | Foto hasil PCD ke CNN. Input kami: [V, mask PCD, V plafon saja]. |
| KNN / WeightedKNN | K-Nearest Neighbors: tebak kelas dari tetangga terdekat. WeightedKNN = fitur EXIF diberi bobot lebih besar dalam hitungan jarak. |
| EXIF | Data kamera yang tersimpan di file foto, misalnya ISO dan kecepatan rana. |
| ISO | Kepekaan sensor kamera. Ruangan gelap → ISO tinggi. |
| Kecepatan rana (shutter) | Lama sensor menerima cahaya. Ruangan gelap → lebih lama. |
| Median (isi median) | Nilai tengah. Kalau EXIF tidak ada, diisi nilai tengah data latih. |
| ML klasik | Machine learning tanpa jaringan saraf dalam, misalnya KNN, SVM, Random Forest. |
| DL | Deep Learning, jaringan saraf berlapis banyak yang belajar fitur sendiri dari piksel. |
| CNN | Convolutional Neural Network, jenis DL untuk gambar. |
| MobileNetV2 | CNN ringan dari Google, cocok untuk HP dan data kecil. |
| EfficientNetB0 | CNN lain yang lebih baru, dipakai sebagai pembanding. |
| Pretrained / ImageNet | Model sudah dilatih dulu di ImageNet (jutaan foto umum), lalu kita lanjutkan ke data kami (transfer learning). |
| Lapisan (layer) | Satu tahap hitungan di dalam CNN. |
| Lapisan akhir | Lapisan terakhir yang mengubah fitur jadi probabilitas menyala. |
| Fine-tune | Melatih ulang sebagian lapisan pretrained dengan learning rate kecil supaya cocok dengan data kami. |
| Epoch | Satu putaran model melihat semua data latih. |
| Augmentasi (flip, zoom) | Membuat variasi foto saat latih: dibalik kiri-kanan dan diperbesar sedikit, supaya model tidak hafal. |
| Seed | Angka awal acak. Seed beda = urutan acak beda = hasil bisa sedikit beda. |
| ± (simpangan baku) | Seberapa jauh hasil antar seed menyebar dari rata-rata. |
| Rata-rata 5 seed / 5 model | Probabilitas dari 5 model dirata-rata. Dipakai untuk demo. |
| Probabilitas menyala | Angka 0-1 keluaran model. ≥ 0,5 dianggap menyala. |
| Kanal | Lapisan warna di gambar. Foto berwarna punya 3 kanal (R, G, B). CNN kami menerima 3 kanal. |
| RGB | Merah, Hijau, Biru. Format foto berwarna biasa. |
| Data latih / validasi / uji | Latih = untuk belajar. Validasi = untuk memilih setelan. Uji = hanya untuk nilai akhir. |
| Val 4.13 | Akurasi di 40 foto validasi dari ruang 4.13, ruang yang tidak ada di data latih. |
| Akurasi | Persentase foto yang ditebak benar. |
| F1 | Rata-rata harmonis presisi dan recall untuk kelas menyala. Tinggi kalau model jarang salah ke dua arah. |
| Presisi | Dari yang ditebak menyala, berapa yang benar menyala. |
| Recall | Dari yang benar menyala, berapa yang berhasil ditebak menyala. |
| Confusion matrix | Tabel 2×2: label asli vs prediksi, untuk melihat jenis salahnya. |
| Uji McNemar | Uji statistik untuk membandingkan 2 model di data yang sama. Hanya melihat foto yang hasilnya beda antar model. |
| p (p-value) | Peluang beda sebesar itu muncul karena kebetulan. p < 0,05 = beda nyata. |
| Ablasi | Menghapus atau mengganti satu bagian untuk melihat pengaruhnya. Contoh: buang warna, buang mask. |
| Per kondisi | Akurasi dipisah menurut waktu (pagi/siang/sore) dan tirai (buka/tutup). |
| Close-up | Foto dekat lampu. |
| Lampu dekoratif | Lampu tambahan di tepi plafon (cove light). Bukan lampu utama, jadi tidak dihitung "menyala". |
| CAM | Class Activation Map. Peta bagian foto yang paling mendorong keputusan CNN. |
| Peta fitur | Hasil lapisan konvolusi terakhir (7×7×1280 di MobileNetV2). Tiap kotak mewakili satu area foto. |
| Voting / suara terbanyak | Keputusan akhir = pilihan mayoritas dari 3 model. |
| Gradio | Pustaka Python untuk membuat aplikasi web sederhana. |
| Prototype / demo | Versi awal sistem yang bisa dicoba dengan foto baru. |
| Overfitting | Model hafal data latih tapi jelek di data baru. Tanda: akurasi latih ~1,00 tapi uji jauh lebih rendah. |

## Pertanyaan yang mungkin muncul

1. **Kenapa PCD tidak membantu DL, padahal PCD wajib?**
   PCD tetap membantu di A (tanpa PCD, fitur A tidak ada). Di DL, CNN sudah bisa belajar sendiri dari foto berwarna. Input C membuang warna, dan dari ablasi turunnya paling banyak karena warna hilang (0,87 → 0,83), bukan karena mask. Mask hanya menambah 0,01.
2. **Kenapa tidak pakai foto berwarna + mask di C?**
   MobileNetV2 pretrained hanya menerima 3 kanal. Kalau 4 kanal, bobot ImageNet di lapisan pertama tidak bisa dipakai langsung. Ini bisa jadi percobaan untuk final.
3. **Kenapa A lebih tinggi dari B?**
   A memakai EXIF (ISO, shutter) yang sangat terkait kondisi cahaya. Tapi bedanya dengan B tidak nyata secara statistik (McNemar p = 0,61). Tanpa EXIF, A turun ke 0,85.
4. **Kenapa dipakai 5 seed?**
   Data kami kecil, jadi hasil satu kali latih bisa naik turun sampai 0,07. Rata-rata 5 seed lebih jujur.
5. **Kenapa MobileNetV2, bukan YOLO?**
   Tugas kami klasifikasi satu foto (mati/menyala), bukan mencari posisi objek. Tidak ada label kotak lampu. MobileNetV2 ringan dan cocok untuk data kecil.
6. **Kenapa EfficientNetB0 lebih rendah?**
   Dugaan kami: data latih hanya 240 foto dan setup latih disamakan dengan MobileNetV2, jadi belum cocok untuk EfficientNetB0. Akurasi latihnya juga lebih rendah (sekitar 0,94), jadi belum belajar maksimal.
7. **Apa itu CAM dan bagaimana dibaca?**
   Peta bagian foto yang paling dipakai CNN. Terang kehijauan = dipakai, gelap = tidak. Kalau CAM jatuh di lampu plafon, model melihat bukti yang benar.
8. **Apakah model overfitting?**
   Akurasi latih CNN hampir 1,00, uji 0,84-0,89. Ada sedikit overfitting, wajar untuk data kecil. Di ruang 4.13 yang tidak pernah dilatih, akurasinya tetap tinggi (0,97-1,00).
9. **Kenapa foto "plafon tidak terlihat" tetap dilabeli menyala?**
   Labelnya kondisi asli ruangan saat difoto. Tapi dari fotonya memang tidak ada bukti lampu. Ini keterbatasan data. Untuk final bisa dibahas apakah foto seperti ini dikeluarkan atau dijadikan kasus "tidak bisa ditentukan".
10. **Apa maksud "benar karena kebetulan" di contoh jendela silau?**
    A menebak menyala dengan benar, tapi mask-nya mengambil jendela yang silau, bukan lampu. Jadi alasan model salah walau jawabannya benar.
11. **Kenapa siang tirai tutup paling sulit?**
    Di beberapa foto ada lampu dekoratif di tepi plafon yang menyala dan cahaya koridor dari pintu kaca, padahal lampu utama mati. Model melihat cahaya itu sebagai lampu.
12. **Apa itu uji McNemar? Kenapa tidak cukup lihat akurasi?**
    Akurasi 0,915 vs 0,89 hanya beda 3 foto dari 130. McNemar mengecek apakah beda itu cukup besar untuk tidak dianggap kebetulan.
13. **Apa arti Val 4.13 = 1,00?**
    Di 40 foto ruang 4.13 (tidak ada di data latih), semua model benar. Artinya model tidak hanya hafal ruang latih. Tapi 40 foto masih sedikit dan hanya sore.
14. **Bagaimana demo memutuskan kalau ketiga model beda?**
    Suara terbanyak. Kalau 2 dari 3 bilang menyala, hasilnya menyala. Di data uji, cara ini akurasinya 0,92.
15. **Apa yang terjadi kalau foto tidak punya EXIF?**
    Nilai EXIF diisi median data latih. Akurasi A turun ke 0,81. B dan C tidak memakai EXIF, jadi tidak terpengaruh.
16. **Data uji dari satu HP saja, apakah adil?**
    Data uji sengaja dari HP dan orang yang tidak ada di data latih (Fahrezel, iPhone 15), supaya terlihat apakah model bisa dipakai di HP lain.
17. **Apa beda fine-tune dan latih dari nol?**
    Fine-tune melanjutkan model yang sudah pintar mengenali bentuk umum. Latih dari nol butuh data jauh lebih banyak.
18. **Kenapa augmentasi hanya flip dan zoom?**
    Kecerahan tidak diubah karena kecerahan adalah petunjuk utama lampu menyala. Kalau diubah, label bisa jadi tidak sesuai.
19. **Apa yang masih kurang menuju final?**
    Uji foto baru di ruang lain, ablasi PCD di A, live demo dari HP, dan laporan + repo + dataset publik.
20. **Kode dan model disimpan di mana?**
    Kode eksperimen dan demo ada di folder kelompok (Kode\Progress3 dan Demo). Untuk final akan disatukan di repo GitHub kelompok.
