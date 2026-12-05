# Eksperimen C berwarna (23 Nov 2026)

Setup sama persis dengan B/C3 Progress 3: MobileNetV2 ImageNet, 2 tahap (head 8 epoch lr 1e-3, fine-tune 30 layer atas 8 epoch lr 1e-5), 5 seed, latih 240 / val 40 / uji 130. B dan C3 dilatih ulang dan hasilnya identik dengan P3.

| Input | Isi | Uji per-seed | Ensemble 5 seed Acc / F1 | Salah |
|---|---|---|---|---|
| B | RGB asli | 0,871 ± 0,025 | 0,892 / 0,889 | 14 |
| C3 (P3) | [V, mask PCD, V plafon] | 0,840 ± 0,015 | 0,846 / 0,841 | 20 |
| CS | RGB, area di luar mask PCD diredupkan | 0,849 ± 0,010 | 0,862 / 0,859 | 18 |
| **C4** | **RGB + mask PCD sebagai kanal ke-4** | **0,882 ± 0,019** | **0,892 / 0,892** | **14** |
| BT (kontrol) | RGB, lapisan pertama ikut dilatih seperti C4 | 0,869 ± 0,028 | 0,892 / 0,889 | 14 |

C4: lapisan konvolusi pertama MobileNetV2 diperluas ke 4 kanal; bobot kanal mask dimulai dari 0 (jadi awalnya sama dengan B) lalu ikut dilatih.

McNemar (ensemble): C4 vs B 2 lawan 2, p = 1,00; C4 vs C3 15 lawan 9, p = 0,31.

Kesimpulan: dugaan benar, C3 turun karena warna dibuang. Begitu warna dipertahankan (C4), C naik dari 0,85 ke 0,89, setara B. Mask PCD tidak menambah akurasi secara berarti di atas foto asli (+0,01 per seed, ensemble sama), dan meredupkan area non-mask (CS) malah merugikan karena konteks ruangan ikut hilang.
Catatan: akurasi val C4 sedikit lebih rendah (ens 0,95 vs B 1,00).
