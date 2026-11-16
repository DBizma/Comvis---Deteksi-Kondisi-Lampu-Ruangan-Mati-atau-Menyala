# Fine-tuning PCD9 + ISO/shutter

Kami mempertahankan fitur dan pembagian data dari eksperimen EXIF, lalu
memperluas pencarian parameter: {'KNN': 144, 'SVM': 164, 'RandomForest': 82}.

KNN mencoba scaler, jumlah tetangga, bobot, dan jenis jarak. SVM mencoba kernel,
C, gamma, scaler, dan class weight. Random Forest mencoba kedalaman, ukuran
daun, jumlah fitur per pemisahan, dan class weight dengan 200 pohon.

Kami memilih parameter melalui LORO pada foto kelas train. Setelah itu kami
menguji ambang keputusan dari prediksi out-of-fold train. Close-up ikut
pelatihan final, tetapi tidak ikut LORO karena nomor ruangnya tidak tersedia.

Pilihan berdasarkan CV: **KNN_parameter**.

## Sebelum tuning

| model | accuracy | f1 | fp | fn |
| --- | --- | --- | --- | --- |
| SVM | 0.8615 | 0.8615 | 9 | 9 |
| RandomForest | 0.8385 | 0.8444 | 13 | 8 |
| KNN | 0.8615 | 0.8657 | 11 | 7 |

## Sesudah tuning

| run_id | cv_f1 | accuracy | precision | recall | f1 | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KNN_parameter | 0.9703 | 0.8538 | 0.8382 | 0.8769 | 0.8571 | 11 | 8 |
| KNN_parameter_ambang | 0.9703 | 0.8538 | 0.8382 | 0.8769 | 0.8571 | 11 | 8 |
| SVM_parameter | 0.9550 | 0.8462 | 0.8358 | 0.8615 | 0.8485 | 11 | 9 |
| SVM_parameter_ambang | 0.9550 | 0.8462 | 0.8358 | 0.8615 | 0.8485 | 11 | 9 |
| RandomForest_parameter | 0.9422 | 0.8462 | 0.8169 | 0.8923 | 0.8529 | 13 | 7 |
| RandomForest_parameter_ambang | 0.9422 | 0.8462 | 0.8169 | 0.8923 | 0.8529 | 13 | 7 |

## Parameter

- KNN_parameter: threshold=nan; {"model__n_neighbors": 7, "model__p": 1, "model__weights": "uniform", "scaler": "RobustScaler()"}
- KNN_parameter_ambang: threshold=0.5; {"model__n_neighbors": 7, "model__p": 1, "model__weights": "uniform", "scaler": "RobustScaler()"}
- SVM_parameter: threshold=nan; {"model__C": 10, "model__class_weight": null, "model__gamma": 0.001, "model__kernel": "rbf", "scaler": "RobustScaler()"}
- SVM_parameter_ambang: threshold=0.0; {"model__C": 10, "model__class_weight": null, "model__gamma": 0.001, "model__kernel": "rbf", "scaler": "RobustScaler()"}
- RandomForest_parameter: threshold=nan; {"model__class_weight": null, "model__max_depth": 10, "model__max_features": 1.0, "model__min_samples_leaf": 1, "model__min_samples_split": 5}
- RandomForest_parameter_ambang: threshold=0.5; {"model__class_weight": null, "model__max_depth": 10, "model__max_features": 1.0, "model__min_samples_leaf": 1, "model__min_samples_split": 5}

## Perubahan prediksi

KNN sebelumnya: accuracy 0.8615, F1 0.8657. Pilihan tuning: accuracy 0.8538, F1 0.8571. Tuning memperbaiki 1 foto dan membuat 2 kesalahan baru.

## Batasan

Pencarian memakai tiga ruang dan skor CV yang sama secara berulang. Kami tidak
menggunakan nested CV, sehingga skor pilihan cenderung optimistis. Test juga
sudah dianalisis pada putaran sebelumnya. Konfirmasi hasil pada foto baru.

Model lama tetap tersimpan. Varian `parameter_ambang` perlu
`finetune_m2.predict_bundle()` agar prediksi memakai ambang yang tersimpan.
