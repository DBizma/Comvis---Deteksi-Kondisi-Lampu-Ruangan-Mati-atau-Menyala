# Naskah Progress 3 (sekitar 5 menit)

Deck: Progress3_Lengkap.pptx. Slide 1-12 utama, slide 13 penutup, sisanya lampiran untuk tanya jawab.
Urutan bicara: Bisma (1-2) → Andika (3) → Bisma (4-5) → Fahrezel (6) → Bisma (7) → Fahrezel (8) → Andika (9-10) → Bisma (11-13).

## Slide 1 – Judul (Bisma, 10 detik)
Assalamualaikum. Kami kelompok 9 dengan topik deteksi kondisi lampu ruangan, mati atau menyala. Sesuai arahan, kami langsung masuk ke isi Progress 3.

## Slide 2 – Target Progress 3 (Bisma, 20 detik)
Ini daftar yang diminta untuk Progress 3. Dataset dan PCD sudah dikunci, Eksperimen B dan C sudah jalan, sudah dibandingkan dengan Eksperimen A, sudah ada analisis error, dan demo awal sudah bisa dijalankan.

## Slide 3 – Dataset dan PCD Final (Andika, 30 detik)
Dataset final kami 422 foto. 12 foto pengecoh tidak dipakai, jadi 410 foto. Pembagiannya tetap: 240 latih, 40 validasi, 130 uji. Validasi diambil dari ruang 4.13 yang tidak ada di data latih, dan data uji semua dari HP Fahrezel.
Pipeline PCD juga sudah dikunci: ambil 30% atas foto, ambil piksel yang sangat terang dan putih pakai HSV, dibersihkan dengan opening dan closing, lalu bercak yang ukurannya tidak masuk akal dibuang. Hasil PCD ini dipakai di Eksperimen A sebagai fitur dan di Eksperimen C sebagai input CNN.

## Slide 4 – Setup Eksperimen B dan C (Bisma, 30 detik)
Untuk B, input-nya foto asli berwarna. Untuk C, input-nya hasil PCD yang ditumpuk jadi 3 kanal: kecerahan V, mask PCD, dan kecerahan bagian plafon saja.
Modelnya MobileNetV2 yang sudah dilatih di ImageNet. Kami latih dua tahap: dulu lapisan akhir saja, lalu 30 lapisan atas ikut dilatih pelan. Semua diulang 5 kali dengan seed berbeda, karena data kami kecil dan hasil bisa berubah antar percobaan. Sebagai pembanding kami juga coba EfficientNetB0.

## Slide 5 – Hasil B dan C (Bisma, 25 detik)
Hasilnya, B dengan MobileNetV2 akurasi 0,87, C 0,84. EfficientNetB0 lebih rendah, sekitar 0,79 sampai 0,80. Jadi pada MobileNetV2, memberi input hasil PCD malah sedikit menurunkan hasil. Untuk demo kami pakai rata-rata dari 5 model, akurasinya B 0,89 dan C 0,85.

## Slide 6 – Perbandingan A, B, C (Fahrezel, 30 detik)
Dibandingkan di 130 foto uji yang sama, A masih tertinggi dengan 0,915, B 0,89, C 0,85. Di ruang validasi 4.13 ketiganya benar semua.
Kami cek juga dengan uji McNemar. A dan B bedanya tidak nyata, jadi bisa dibilang setara. A dibanding C bedanya nyata. B dan C bedanya tidak nyata.

## Slide 7 – Pengaruh PCD pada DL (Bisma, 30 detik)
Kenapa C lebih rendah dari B? Kami coba beberapa input. Saat warna dibuang dan hanya pakai kecerahan V, akurasi langsung turun dari 0,87 ke 0,83. Ditambah mask PCD hanya naik 0,01. Jadi turunnya C lebih karena warna hilang, bukan karena mask-nya salah.
Kalau hanya potongan plafon, hasilnya paling rendah. Artinya CNN juga memakai informasi di luar plafon, seperti dinding, jendela, dan bayangan.

## Slide 8 – Akurasi per Kondisi (Fahrezel, 25 detik)
Kondisi paling sulit adalah siang dengan tirai tutup, terutama C. Di sana ada lampu dekoratif di tepi plafon yang tetap menyala dan cahaya koridor dari pintu kaca, jadi lampu mati dikira menyala. A paling stabil karena juga memakai data EXIF, yaitu ISO dan kecepatan rana.

## Slide 9 – Contoh Berhasil (Andika, 20 detik)
Ini contoh yang benar. Kolom kedua adalah mask PCD, kolom tiga dan empat adalah CAM, yaitu bagian foto yang paling dipakai CNN. Pada foto lampu menyala, CAM jatuh di lampu plafon. Pada foto siang yang terang tapi lampunya mati, ketiga model tetap benar.

## Slide 10 – Contoh Gagal (Andika, 30 detik)
Ini contoh yang salah. Pertama, plafon tidak ikut terfoto, jadi tidak ada bukti lampu dan semua model salah. Kedua, foto buram dengan dinding putih, B tertipu terangnya dinding. Ketiga, jendela silau: A benar, tapi mask-nya ikut mengambil jendela, jadi benarnya kebetulan. Ada 5 foto yang salah di ketiga model.

## Slide 11 – Demo Awal (Bisma, 25 detik)
Demo awal berupa aplikasi web sederhana yang jalan di laptop. Kita unggah satu foto, lalu keluar hasil A, B, C, mask PCD, dan CAM. Keputusan akhirnya diambil dari suara terbanyak tiga model, akurasinya di data uji 0,92. Catatan kami, foto dari WhatsApp biasanya kehilangan EXIF, dan akurasi A turun ke 0,81.

## Slide 12 – Rencana Menuju Final (Bisma, 20 detik)
Untuk final, kami akan uji dengan foto baru di ruang lain, menambah ablasi PCD di A, menyiapkan live demo dari HP, dan menyelesaikan laporan, repo, dan dataset publik.

## Slide 13 – Penutup (Bisma, 5 detik)
Terima kasih, kami siap menerima pertanyaan dan masukan.
