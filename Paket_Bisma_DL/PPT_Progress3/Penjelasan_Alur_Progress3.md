# Penjelasan Alur Progress 3

Dokumen ini untuk memahami isi Progress 3 dari awal sampai akhir, supaya bisa menjawab pertanyaan di bagian mana pun.

## 1. Apa yang dikerjakan di Progress 3
Progress 2 sudah menghasilkan dataset, pipeline PCD, dan Eksperimen A (PCD + fitur + KNN, akurasi 0,915). Progress 3 menuntaskan dua eksperimen DL:
- B: foto asli langsung ke CNN.
- C: foto hasil PCD ke CNN.
Lalu ketiganya dibandingkan di 130 foto uji yang sama, dicari contoh berhasil dan gagal, dan dibuat demo awal.

## 2. Data yang dipakai
- 422 foto, 12 pengecoh tidak dipakai, jadi 410.
- Latih 240 (Bisma, Andika pagi-siang, close-up), validasi 40 (Andika sore, ruang 4.13), uji 130 (semua foto Fahrezel, iPhone 15).
- Pembagian ini sama persis dengan Progress 2 supaya A, B, C bisa dibandingkan adil.

## 3. Cara melatih CNN
1. Foto dikecilkan ke 224×224 (ukuran masukan MobileNetV2).
2. Ambil MobileNetV2 yang sudah dilatih di ImageNet, buang lapisan akhirnya, ganti dengan 1 neuron (probabilitas menyala).
3. Tahap 1: hanya lapisan baru yang dilatih, 8 epoch, learning rate 0,001.
4. Tahap 2: 30 lapisan atas MobileNetV2 ikut dilatih, 8 epoch, learning rate 0,00001 (sangat kecil supaya pengetahuan ImageNet tidak rusak).
5. Saat latih, foto dibalik kiri-kanan dan di-zoom sedikit secara acak (augmentasi).
6. Semua diulang dengan 5 seed. Yang dilaporkan rata-rata dan simpangan bakunya.

Input C dibuat dari 3 gambar hitam-putih yang ditumpuk: kecerahan V seluruh foto, mask PCD, dan V yang hanya bagian plafon (70% bawah dihitamkan). Ini input C3 yang dipilih di Progress 2.

## 4. Hasil dan cara membacanya
- B 0,87 ± 0,03, C 0,84 ± 0,02 (rata-rata per seed). Kalau 5 model dirata-rata: B 0,89, C 0,85.
- A tetap tertinggi (0,915), tapi beda A dengan B tidak nyata (McNemar p = 0,61). A dengan C beda nyata (p = 0,035).
- Jadi kesimpulan sementara: PCD + ML klasik (A) dan foto asli + CNN (B) setara. PCD sebagai input CNN (C) tidak membantu.

## 5. Kenapa C tidak membantu (ablasi)
Kami ganti input satu per satu:
- Foto berwarna: 0,87
- Kecerahan V saja (warna dibuang): 0,83
- V + mask PCD + V plafon (C): 0,84
- Mask saja: 0,80
- Potongan plafon saja: 0,77

Cara menjelaskan: turunnya terbesar terjadi saat warna dibuang. Dugaan kami, warna membantu CNN membedakan cahaya lampu (putih dingin) dengan cahaya matahari (lebih hangat). Mask PCD hanya menambah sedikit. Potongan plafon paling rendah karena CNN juga memakai petunjuk di luar plafon (bayangan, dinding, jendela).
Pada EfficientNetB0 justru C sedikit lebih baik dari B (0,80 vs 0,79), tapi bedanya masih dalam variasi seed.

## 6. Analisis error
- Siang tirai tutup paling sulit untuk C (0,70). Penyebab yang terlihat di foto: lampu dekoratif di tepi plafon menyala dan cahaya koridor masuk lewat pintu kaca, padahal lampu utama mati.
- Plafon tidak terfoto (posisi titik 3 menghadap papan): tidak ada bukti lampu, semua model salah.
- Foto buram dinding putih: B menganggap terang = menyala.
- Jendela silau: mask PCD ikut mengambil jendela. A benar tapi alasannya salah.
- 5 foto salah di ketiga model. Voting 3 model mengurangi salah dari 11 (A) menjadi 10.

## 7. CAM
CAM dihitung dari peta fitur terakhir MobileNetV2 (7×7 kotak) dikali bobot lapisan akhir. Kotak yang nilainya besar = area foto yang mendorong keputusan. Hasilnya diperbesar ke ukuran foto lalu ditempel: terang kehijauan = dipakai, gelap = tidak dipakai. CAM membantu menjelaskan kenapa model salah (misalnya melihat dinding, bukan lampu).

## 8. Demo
- Aplikasi web lokal (Gradio). Jalankan `python app.py`, buka http://127.0.0.1:7860.
- Unggah foto → keluar hasil A, B, C (probabilitas), keputusan voting, mask PCD, dan CAM B dan C.
- A membaca EXIF langsung dari file foto. Foto lewat WhatsApp biasanya tanpa EXIF, dan akurasi A turun ke 0,81. Jadi untuk live demo sebaiknya foto dikirim sebagai file asli (kabel, Drive, atau AirDrop).

## 9. Keterbatasan yang perlu diakui
- Data uji hanya dari satu orang dan satu HP.
- Validasi hanya 40 foto, satu ruang, satu sesi.
- Setelan A dicari setelah melihat hasil uji putaran sebelumnya, jadi 0,915 kemungkinan sedikit optimis.
- Label "menyala" tetap dipakai walau lampunya tidak terlihat di foto.
