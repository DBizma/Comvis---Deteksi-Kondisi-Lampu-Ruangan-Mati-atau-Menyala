# Demo Deteksi Kondisi Lampu Ruangan

Unggah satu foto ruang kelas, aplikasi menampilkan hasil tiga eksperimen:

- A: PCD + fitur + WeightedKNN (pakai EXIF ISO dan shutter dari file foto)
- B: foto asli + ResNet50 (rata-rata 5 model, uji 0,954)
- C: foto RGB + mask PCD (4 kanal, adaptor 1x1 ke 3 kanal) + ResNet50 (rata-rata 5 model, uji 0,938)

Keputusan akhir = suara terbanyak tiga model bila foto punya EXIF (uji 0,946). Bila tanpa EXIF (WhatsApp/internet/screenshot), keputusan = model B saja (uji 0,954), karena A tanpa EXIF turun ke 0,81. Gambar hampir polos ditolak ("foto tidak valid"), dan bila probabilitas B 0,35-0,65 muncul tanda "model ragu". Ditampilkan juga mask PCD dan CAM.

## Cara menjalankan

Pindah folder terminal ke dalam folder demo dan lakukan
cd .\Demo\
Lalu install

```
pip install -r requirements.txt
python app.py
```

Buka http://127.0.0.1:7860 di browser.

Prediksi lewat terminal:

```
python -c "from lampu import Detektor; print(Detektor().prediksi('contoh/fahrezel_kelas3_sore_tutup_menyala_t1_1.jpg')['prob'])"
```

## Isi folder

- app.py: tampilan web (Gradio)
- lampu.py: baca foto, PCD, fitur, prediksi A/B/C, CAM
- PCD memakai `pcd.py` dan `pcd_v2.py` dari `../Kode/` (milik M1), tidak disalin
- models/: model A (joblib) dan 5+5 model ResNet50 (fitur .keras + bobot lapisan akhir .npz). File `fitur_resnet50_*.keras` (95 MB per file) terlalu besar untuk git; buat ulang dengan `python latih_resnet_demo.py` dan `python latih_resnet_C4_demo.py` (sekitar 5 model per eksperimen).
- contoh/: 13 foto uji (data uji Fahrezel, GPS sudah dihapus) untuk dicoba, termasuk satu kasus sulit (zz_kasus_sulit_...)

Catatan: model A dibuat dengan scikit-learn 1.9.1, sebaiknya versi sama. Foto dari WhatsApp biasanya tanpa EXIF, akurasi A turun (0,81 di data uji).
