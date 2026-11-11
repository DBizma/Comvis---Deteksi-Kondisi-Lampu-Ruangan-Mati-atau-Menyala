# Panduan Presentasi Progress 1 (Slide 2–5)
**Presenter: Mahasiswa 1 – Data & PCD (Andhika)**  
**Proyek:** Deteksi Kondisi Lampu Ruangan: Mati atau Menyala (Kelompok 9)

---

## 📌 Ringkasan Cepat Sebelum Maju
- Kamu membawakan **Slide 2 sampai Slide 5** di file `Progress1_Lengkap.pptx`.
- Durasi ideal bagianmu: **3–4 menit** (padat, percaya diri, sistematis).
- Kunci utama yang dinilai dosen: **Kemampuan argumentasi logis** bahwa proyek ini **bukan sekadar menghitung kecerahan (brightness) rata-rata**, melainkan menyelesaikan masalah ambiguitas visual di dunia nyata.

---

## 🎙️ Naskah Presentasi per Slide

### Slide 2: Latar Belakang & Manfaat Proyek
> *"Selamat pagi/siang Bapak/Ibu dosen dan rekan-rekan sekalian. Saya Andhika, mewakili Kelompok 9, akan memaparkan bagian pertama dari proyek kami.*
>
> *Latar belakang proyek ini berawal dari fenomena umum di kampus, khususnya di Gedung F FILKOM UB: lampu ruang kelas seringkali dibiarkan tetap menyala meski ruangan sudah kosong, terutama di siang hari saat intensitas cahaya matahari dari jendela sebenarnya sudah sangat cukup. Hal ini menyebabkan pemborosan energi listrik secara signifikan.*
>
> *Pengecekan fisik secara manual keliling gedung tentu tidak efisien. Di sisi lain, pemantauan melalui kamera atau CCTV membutuhkan sistem cerdas yang mampu mendeteksi secara otomatis dari satu tangkapan foto apakah lampu utama ruangan dalam kondisi mati atau menyala.*
>
> *Tantangan utamanya: **masalah ini bukan sekadar foto terang berarti lampu menyala**. Saat tirai kelas dibuka di siang hari terik, ruangan dengan lampu mati bisa memiliki rata-rata kecerahan jauh lebih tinggi dibandingkan ruangan di malam hari dengan lampu menyala penuh. Selain itu, pantulan sinar pada kaca, papan tulis, dan cahaya koridor seringkali mengecoh sistem konvensional."*

---

### Slide 3: Objek yang Diamati & Tujuan Proyek
> *"Objek yang kami amati adalah ruang-ruang kelas di lingkungan Universitas Brawijaya, spesifiknya di Gedung F FILKOM UB (seperti ruang 3.12, 3.14, 3.15, 3.17, dan 4.13) yang memiliki variasi pencahayaan alami dan buatan yang dinamis.*
>
> *Tujuan utama proyek ini ada tiga:*
> 1. *Mengklasifikasikan foto ruang kelas secara akurat ke dalam status **mati** atau **menyala**.*
> 2. *Melakukan perbandingan kritis terhadap 3 pendekatan—yaitu Machine Learning klasik dengan fitur handcrafted PCD, Deep Learning langsung dari citra raw, dan Deep Learning dengan citra hasil pra-pemrosesan PCD—guna membuktikan secara empiris kontribusi tahapan PCD terhadap performa model.*
> 3. *Membangun prototipe demo sederhana berbasis notebook atau web untuk menguji foto baru secara interaktif.*
>
> *Perlu kami tegaskan batasan cakupan proyek kami: kami **tidak** menghitung jumlah lampu individu, tidak mendeteksi lampu rusak, dan tidak memproses video real-time. Fokus kami adalah keputusan kondisi lampu ruangan secara utuh."*

---

### Slide 4: Target Kelas & Aturan Pelabelan (Ground Truth)
> *"Kami menetapkan masalah ini sebagai **klasifikasi biner** dengan dua kelas target:*
> - *Kelas **Menyala (Label 1)**: Apabila minimal ada satu lampu utama plafon ruangan yang terlihat memancarkan cahaya.*
> - *Kelas **Mati (Label 0)**: Apabila seluruh lampu utama plafon dalam kondisi padam, meskipun kondisi ruangan secara keseluruhan sangat terang akibat cahaya matahari atau sumber cahaya lain.*
>
> *Kami juga menyusun aturan anotasi yang ketat dan konsisten:*
> - *Sumber cahaya sekunder seperti **cove light / lampu dekoratif plafon**, lampu koridor luar, serta lampu ruang sebelah yang tembus lewat partisi kaca **tidak dihitung** sebagai lampu menyala.*
> - *Hal ini dirancang agar model benar-benar belajar mengenali sumber iluminasi utama ruangan, bukan sekadar mendeteksi adanya pendaran cahaya semata."*

---

### Slide 5: Pembagian Job Desk & Tanggung Jawab Tim
> *"Agar proyek ini selesai tepat waktu dan terarah, kami membagi peran utama ke dalam tiga fokus:*
> 1. *Saya sendiri, **Andhika (Mahasiswa 1)**, bertanggung jawab pada tahap **Data & Pengolahan Citra Digital (PCD)**: mulai dari perancangan skenario akuisisi data primer, validasi pelabelan, pembersihan dataset (resizing, eliminasi EXIF/GPS untuk privasi), EDA citra, hingga eksplorasi teknik PCD (ruang warna HSV/LAB, filtering, thresholding, morfologi, dan segmentasi ROI).*
> 2. *Rekan saya, **Fahrezel / Ajel (Mahasiswa 2)**, bertanggung jawab pada **Ekstraksi Fitur & Machine Learning Klasik**: merancang fitur statistik, rasio piksel terang, dan analisis blob, serta melatih model ML klasik seperti SVM, Random Forest, dan KNN.*
> 3. *Rekan saya, **Bisma (Mahasiswa 3)**, bertanggung jawab pada **Deep Learning & Integrasi Sistem**: mengimplementasikan arsitektur CNN transfer learning untuk menguji hipotesis Eksperimen B dan C, serta mengintegrasikan sistem ke dalam antarmuka demo.*
>
> *Meskipun memiliki pembagian fokus, kami bertiga melakukan akuisisi data bersama-sama di lapangan dan seluruh anggota memahami arsitektur pipeline dari hulu ke hilir.*
>
> *Selanjutnya, penjelasan mengenai rancangan pipeline dan progres akuisisi data awal akan dilanjutkan oleh rekan saya. Terima kasih."*

---

## 🎯 Tanya-Jawab Kritis (Antisipasi Pertanyaan Dosen)

### Q1: *"Kenapa masalah ini tidak diselesaikan dengan menghitung rata-rata nilai kecerahan (mean brightness / grayscale intensity) saja? Kenapa harus repot pakai PCD dan ML?"*
> **Jawaban Andhika:**  
> *"Pertanyaan yang sangat bagus, Bapak/Ibu. Di dunia nyata kampus kita, rata-rata kecerahan global gagal total karena adanya intervensi cahaya matahari. Ketika siang hari tirai dibuka penuh, nilai intensitas rata-rata ruangan dengan lampu mati bisa mencapai >180, sedangkan di sore atau malam hari saat lampu ruangan menyala penuh, intensitas rata-ratanya hanya di kisaran 100–120.  
> Jika hanya mengandalkan threshold kecerahan global, siang hari lampu mati pasti salah terdeteksi sebagai lampu menyala. Oleh karena itu, kami memanfaatkan teknik PCD seperti pemotongan Region of Interest (ROI) plafon, ruang warna HSV untuk memisahkan saturasi dan value, serta thresholding adaptif/morfologi untuk mendeteksi blob sumber cahaya lampu lokal terlepas dari seberapa terang ruangan di bawahnya."*

### Q2: *"Bagaimana kalian menjamin foto dari ponsel yang berbeda tidak merusak akurasi model?"*
> **Jawaban Andhika:**  
> *"Pada tahap preprocessing yang saya rancang di script `preprocess.py`, kami melakukan normalisasi awal yang ketat:  
> 1. Koreksi orientasi gambar (`exif_transpose`) agar sudut pandang seragam.  
> 2. Penyeragaman resolusi dengan melakukan resize sisi terpanjang ke 1024 pixel dengan rasio aspek dipertahankan.  
> 3. Pembersihan metadata EXIF/kamera.  
> Selain itu, perbedaan karakteristik sensor kamera justru kami jadikan variasi data yang memperkaya generalisasi model pada saat pengujian."*

### Q3: *"Bagaimana kalian membagi dataset untuk pelatihan dan pengujian (Train/Test Split)?"*
> **Jawaban Andhika:**  
> *"Kami tidak menggunakan random split per foto. Karena pengambilan data dilakukan dari titik-titik berdekatan dalam satu sesi, random split akan menyebabkan data leakage (foto dari sudut yang hampir sama masuk ke data train dan test, membuat akurasi tampak tinggi semu).  
> Kami menerapkan skema **Leave-One-Person-Out** atau **Leave-One-Room-Out**, di mana model diuji pada ruangan atau sesi fotografer yang sama sekali belum pernah dilihat pada data latih. Ini menguji kemampuan generalisasi sistem secara riil."*

### Q4: *"Kenapa cove light atau lampu koridor diabaikan dalam pelabelan?"*
> **Jawaban Andhika:**  
> *"Tujuan fungsional sistem ini adalah efisiensi energi penerangan ruangan kelas. Cove light atau lampu dekoratif memiliki daya kecil dan seringkali saklarnya terpisah, sedangkan lampu koridor berada di luar yurisdiksi kelas tersebut. Pelabelan difokuskan murni pada lampu utama plafon (fluorescent/LED panel) yang menjadi beban konsumsi listrik utama ruang kelas."*

---

## 📋 Checklist Persiapan Akhir Andhika
- [x] Nomor ruang sesi siang & sore sudah diperbarui di `ruang.csv`.
- [ ] Buka file `PPT/Progress1_Lengkap.pptx`, cek Slide Judul: pastikan Nama dan NIM sudah terisi dengan benar.
- [ ] Baca naskah di atas 2–3 kali sambil melihat slide presentasi agar lancar dan tidak membaca teks slide kata-per-kata.
