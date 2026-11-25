# Perbandingan backbone pretrained untuk B dan C4 (23 Nov 2026)

Setup: bobot ImageNet (Keras), augmentasi flip + zoom 10%, tahap 1 head-only (backbone beku, 8 epoch, lr 1e-3), tahap 2 fine-tune 20% lapisan terakhir (BatchNorm beku, 8 epoch, lr 1e-5). 5 seed, latih 240 / val 40 / uji 130 (split sama). C4 = RGB + mask PCD lewat adaptor 1x1 (4 -> 3 kanal, awal = identitas RGB).

## Hasil fine-tune (uji 130)

| Backbone | Input | Per seed Acc | Ensemble Acc / F1 | Salah | McNemar vs A (p) |
|---|---|---|---|---|---|
| **ResNet50** | **B** | **0,935 ± 0,017** | **0,954 / 0,953** | **6** | 0,23 |
| ResNet50 | C4 | 0,932 ± 0,012 | 0,938 / 0,938 | 8 | 0,55 |
| MobileNetV2 | C4 | 0,883 ± 0,024 | 0,900 / 0,899 | 13 | 0,79 |
| MobileNetV2 | B | 0,871 ± 0,025 | 0,892 / 0,889 | 14 | 0,61 |
| DenseNet121 | B | 0,820 ± 0,034 | 0,846 / 0,865 | 20 | 0,11 |
| ConvNeXt-Tiny | B | 0,808 ± 0,045 | 0,846 / 0,859 | 20 | 0,11 |
| DenseNet121 | C4 | 0,820 ± 0,041 | 0,823 / 0,846 | 23 | 0,03 |
| EfficientNetB0 | C4 | 0,800 ± 0,029 | 0,800 / 0,790 | 26 | 0,01 |
| EfficientNetB0 | B | 0,800 ± 0,026 | 0,785 / 0,770 | 28 | 0,003 |

Pembanding: A (WeightedKNN PCD9 + EXIF) 0,915 / 0,915, salah 11.
Head-only (backbone beku) semua hanya 0,73-0,78 -> fine-tune wajib.
ConvNeXt-Tiny ~20 menit/seed di CPU, jadi C4 tidak dijalankan.

## Temuan
- ResNet50 B satu-satunya yang menyalip A (0,954 vs 0,915), tapi belum signifikan (p = 0,23). Salah 6: 4 di titik 3 (plafon tak terfoto, masalah lama), 1 close-up, 1 siang buka mati. Kasus cove light (siang tutup mati) yang dulu jadi kelemahan sekarang 10/10 benar.
- Mask PCD (C4) hanya membantu MobileNetV2 sedikit (+0,01); di ResNet50 dan DenseNet malah turun.
- Voting A + ResNet50 B + MobileNetV2 C4 = 0,962.
- Model besar tidak otomatis lebih baik (ConvNeXt, DenseNet, EfficientNet < MobileNetV2) dengan data latih hanya 240 foto.
