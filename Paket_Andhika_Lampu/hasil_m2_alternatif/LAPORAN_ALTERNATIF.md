# Tuning alternatif M2

Kami menggunakan Optuna 4.9.0 dengan sampler TPE, seed 42, dan
200 percobaan berurutan. TPE memakai hasil percobaan sebelumnya untuk
menyarankan parameter berikutnya.
[Dokumentasi Optuna](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html).

Fitur tetap PCD9 + log2 ISO dan log2 exposure time. Kami membandingkan:

- WeightedKNN: bobot blok fitur EXIF terhadap citra, scaler, tetangga, dan jarak.
- SelectedKNN: pendekatan serupa dengan seleksi fitur ANOVA di dalam fold.
- HistBoost: histogram gradient boosting tanpa early stopping internal.
- ExtraTrees: ensemble pohon dengan pemisahan acak.
- SoftVoting: gabungan probabilitas KNN, Logistic Regression, dan ExtraTrees.

Kami memilih parameter dengan LORO pada 200 foto kelas train di tiga ruang,
lalu melatih model pada 240 foto train. Imputer, scaler, dan seleksi fitur
belajar dari train tiap fold. Kami memakai val/test setelah mengunci pilihan.

Pilihan berdasarkan CV: **WeightedKNN**.

## Hasil pada 130 foto test

| method | cv_f1 | accuracy | precision | recall | f1 | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WeightedKNN | 0.9791 | 0.9154 | 0.9219 | 0.9077 | 0.9147 | 5 | 6 |
| SelectedKNN | 0.9791 | 0.8923 | 0.8806 | 0.9077 | 0.8939 | 8 | 6 |
| HistBoost | 0.9613 | 0.8769 | 0.8451 | 0.9231 | 0.8824 | 11 | 5 |
| ExtraTrees | 0.9341 | 0.8385 | 0.7750 | 0.9538 | 0.8552 | 18 | 3 |
| SoftVoting | 0.9611 | 0.8538 | 0.8382 | 0.8769 | 0.8571 | 11 | 8 |

Pembanding KNN sebelum tuning: accuracy 0,8615 dan F1 0,8657.
Putaran grid sebelumnya menghasilkan accuracy 0,8538 dan F1 0,8571.

## Parameter

- WeightedKNN: {"exif_weight": 3.908797862821766, "neighbors": 31, "p": 2, "scaler": "robust", "weights": "uniform"}
- SelectedKNN: {"exif_weight": 3.9558958334540693, "k_features": 10, "neighbors": 7, "p": 2, "scaler": "robust", "weights": "uniform"}
- HistBoost: {"iterations": 200, "l2": 0.06730780896119949, "leaf_nodes": 6, "learning_rate": 0.26995655373034966, "min_leaf": 5}
- ExtraTrees: {"class_weight": null, "depth": null, "max_features": 0.9908208556203622, "min_leaf": 1}
- SoftVoting: {"C": 6.402713516369927, "neighbors": 25, "weight_extra": 0.2022575360777161, "weight_knn": 1.8567838574546647, "weight_lr": 0.20279761766775514}

## Fitur model final

- WeightedKNN: visual__pcd9__rasio_lampu_plafon, visual__pcd9__rasio_v240, visual__pcd9__rasio_v250, visual__pcd9__jumlah_blob, visual__pcd9__luas_blob_terbesar, visual__pcd9__aspek_median, visual__pcd9__v_persentil_995, visual__pcd9__a_terang, visual__pcd9__b_terang, exif__log2_iso, exif__log2_exposure_s
- SelectedKNN: visual__pcd9__rasio_lampu_plafon, visual__pcd9__rasio_v240, visual__pcd9__rasio_v250, visual__pcd9__jumlah_blob, visual__pcd9__luas_blob_terbesar, visual__pcd9__aspek_median, visual__pcd9__v_persentil_995, visual__pcd9__a_terang, visual__pcd9__b_terang, exif__log2_iso

Daftar fitur final dapat berbeda dari hasil seleksi di tiap fold.

## Batasan

Kami sudah menganalisis test pada putaran sebelumnya. Pencarian pada tiga ruang
yang sama juga bisa menyesuaikan model terlalu jauh dengan data tersebut.
Hasil ini belum menjadi evaluasi independen; gunakan foto baru untuk memastikan
kemampuan generalisasinya. Kamera dan pemotret masih saling terkait.

Kami mempertahankan satu foto test tanpa EXIF dengan pengisian median train.
Model dan hasil eksperimen sebelumnya tetap tersimpan.
