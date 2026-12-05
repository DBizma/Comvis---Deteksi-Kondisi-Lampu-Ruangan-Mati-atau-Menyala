# Tuning alternatif M2

Kami menggunakan Optuna $version dengan sampler TPE, seed 42, dan
$trials percobaan berurutan. TPE memakai hasil percobaan sebelumnya untuk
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

Pilihan berdasarkan CV: **$selected**.

## Hasil pada 130 foto test

$results

Pembanding KNN sebelum tuning: accuracy 0,8615 dan F1 0,8657.
Putaran grid sebelumnya menghasilkan accuracy 0,8538 dan F1 0,8571.

## Parameter

$parameters

## Fitur model final

$features

Daftar fitur final dapat berbeda dari hasil seleksi di tiap fold.

## Batasan

Kami sudah menganalisis test pada putaran sebelumnya. Pencarian pada tiga ruang
yang sama juga bisa menyesuaikan model terlalu jauh dengan data tersebut.
Hasil ini belum menjadi evaluasi independen; gunakan foto baru untuk memastikan
kemampuan generalisasinya. Kamera dan pemotret masih saling terkait.

Kami mempertahankan satu foto test tanpa EXIF dengan pengisian median train.
Model dan hasil eksperimen sebelumnya tetap tersimpan.
