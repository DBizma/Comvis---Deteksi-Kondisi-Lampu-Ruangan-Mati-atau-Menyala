# Demo Deteksi Kondisi Lampu Ruangan

Unggah satu foto ruang kelas, aplikasi menampilkan hasil tiga eksperimen:

- A: PCD + fitur + WeightedKNN (pakai EXIF ISO dan shutter dari file foto)
- B: foto asli + MobileNetV2 (rata-rata 5 model)
- C: PCD (V + mask) + MobileNetV2 (rata-rata 5 model)

Keputusan akhir = suara terbanyak tiga model. Ditampilkan juga mask PCD dan CAM.

## Cara menjalankan

Pindah folder terminal ke dalam folder demo dan lakukan
cd .\Paket_Andhika_Lampu\Demo\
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
- models/: model A (joblib) dan 5+5 model MobileNetV2 (fitur .keras + bobot lapisan akhir .npz)
- contoh/: 4 foto uji untuk dicoba

Catatan: model A dibuat dengan scikit-learn 1.9.1, sebaiknya versi sama. Foto dari WhatsApp biasanya tanpa EXIF, akurasi A turun (0,81 di data uji).
