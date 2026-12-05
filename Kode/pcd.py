"""
pcd.py - Modul Pipeline Pengolahan Citra Digital (PCD) Terbaik
Penanggung Jawab: Mahasiswa 1 (Andhika)

=== RINGKASAN UNTUK DIJELASKAN (bahasa sederhana) ===
PCD = Pengolahan Citra Digital = mengolah foto pakai rumus/aturan (BUKAN belajar dari data)
supaya bagian penting di foto lebih mudah dikenali. Di proyek ini "bagian penting" =
lampu plafon yang menyala. Idenya:
  "Lampu menyala itu bercak PUTIH, SANGAT TERANG, dan ada di BAGIAN ATAS foto (plafon)."
Jadi kita: (1) ambil piksel putih-terang, (2) ambil yang di 30% bagian atas saja (area plafon),
(3) bersihkan bintik noise, (4) buang bercak yang ukurannya tidak masuk akal.
Hasilnya mask hitam-putih: putih = "kemungkinan lampu", hitam = bukan.
Makin banyak putih di mask => makin mungkin lampu menyala.

Fungsi utama:
  pcd(img_bgr) -> mask biner (hasil PCD)
  hitung_fitur_pcd(img_bgr) -> angka ringkas dari mask (dipakai M2/Ajel untuk ML)

Strategi PCD Terpilih:
  1. ROI plafon (30% bagian atas citra) -> mengurangi gangguan cahaya jendela, dinding, lantai, meja.
     Nilai 30% dipilih dari perbandingan ukuran ROI di pcd_eksplorasi.ipynb (bagian 5b): akurasi
     tertinggi di sekitar 25-30%, dan turun bila ROI 50% atau lebih (jendela ikut terhitung).
  2. Ruang warna HSV -> memisahkan "terang" (V) dari "warna" (H,S). Lampu = V tinggi, S rendah.
  3. Morfologi (Opening lalu Closing) -> buang noise kecil, rapatkan blob lampu yang pecah.
  4. Connected Components -> saring blob berdasar luas.
"""

import cv2
import numpy as np


def pcd(img_bgr, roi_top_ratio=0.3, v_thresh=235, s_thresh=75, min_blob_area=15, max_blob_area=50000):
    """
    Menjalankan pipeline PCD terbaik untuk mendeteksi sumber cahaya lampu plafon.

    Args:
        img_bgr (np.ndarray): Citra input dalam format BGR (standar OpenCV).
        roi_top_ratio (float): Proporsi tinggi citra dari atas yang dianggap area plafon (default: 0.3 = 30% atas).
        v_thresh (int): Ambang batas minimum kanal Value (0-255).
        s_thresh (int): Ambang batas maksimum kanal Saturation (0-255) untuk mendeteksi warna putih terang.
        min_blob_area (int): Luas piksel minimum untuk sebuah blob lampu yang valid.
        max_blob_area (int): Luas piksel maksimum untuk sebuah blob lampu yang valid.

    Returns:
        mask_lampu (np.ndarray): Mask biner (0 atau 255) dengan dimensi sama persis seperti citra input.
    """
    h, w = img_bgr.shape[:2]  # tinggi & lebar foto (dalam piksel)

    # ---- LANGKAH 1: Konversi ke HSV ----
    # Foto aslinya BGR (campuran biru-hijau-merah), susah dipakai untuk bilang "seberapa terang".
    # HSV memisahkan: H = jenis warna, S = kepucatan (0 = putih/abu, 255 = warna pekat),
    # V = kecerahan (0 = gelap, 255 = paling terang). Jadi "terang" bisa diukur langsung lewat V.
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h_chan, s_chan, v_chan = cv2.split(hsv)  # h_chan tidak dipakai, hanya s dan v

    # ---- LANGKAH 2: Thresholding (ambang batas) ----
    # Aturan: piksel dianggap "lampu" kalau SANGAT terang (V >= 235) DAN putih/pucat (S <= 75).
    # Hasil berupa True/False per piksel, lalu diubah jadi 0 (hitam) / 255 (putih).
    # Lampu plafon menyala = putih menyilaukan (low saturation, very high value).
    mask_terang = (v_chan >= v_thresh) & (s_chan <= s_thresh)
    mask_terang = mask_terang.astype(np.uint8) * 255

    # ---- LANGKAH 3: ROI (Region of Interest) = hanya area plafon ----
    # Lampu ada di plafon = bagian ATAS foto. Jendela, lantai, meja ada di bawah/samping.
    # Jadi semua piksel di bawah batas ROI (default: 30% dari atas) dihitamkan (diabaikan).
    roi_h = int(h * roi_top_ratio)  # batas baris: roi_top_ratio * tinggi
    mask_roi = np.zeros_like(mask_terang)  # kanvas hitam seukuran foto
    mask_roi[:roi_h, :] = mask_terang[:roi_h, :]  # salin hanya bagian atas

    # ---- LANGKAH 4: Operasi Morfologi ----
    # Kernel = "kuas" kotak kecil yang digeser ke seluruh mask.
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    # Opening (erosi lalu dilasi) = menghapus bintik putih kecil (noise) yang bukan lampu.
    mask_clean = cv2.morphologyEx(mask_roi, cv2.MORPH_OPEN, kernel_open)
    # Closing (dilasi lalu erosi) = menutup lubang kecil & menyambung blob lampu yang terpecah.
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel_close)

    # ---- LANGKAH 5: Connected Components (komponen terhubung) ----
    # Mengelompokkan piksel putih yang saling bersebelahan jadi "blob" (1 blob = 1 bercak terang).
    # connectivity=8 artinya piksel diagonal juga dianggap bersebelahan.
    # stats[i] berisi info blob ke-i, termasuk luasnya (jumlah piksel). Label 0 = latar, dilewati.
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_clean, connectivity=8)

    # Simpan hanya blob yang ukurannya masuk akal untuk lampu:
    #  - terlalu kecil (< min_blob_area)  -> kemungkinan noise/pantulan titik
    #  - terlalu besar (> max_blob_area)  -> kemungkinan jendela/overexposed
    mask_final = np.zeros_like(mask_clean)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if min_blob_area <= area <= max_blob_area:
            mask_final[labels == i] = 255

    return mask_final


def hitung_fitur_pcd(img_bgr, roi_top_ratio=0.3):
    """
    Menghasilkan fitur ringkas dari hasil PCD untuk baseline model.

    Returns:
        dict: Fitur-fitur statistik dan blob hasil PCD.
    """
    h, w = img_bgr.shape[:2]
    mask = pcd(img_bgr, roi_top_ratio=roi_top_ratio)

    # rasio_lampu_plafon = (jumlah piksel putih di mask) / (luas area plafon).
    # Angka 0 s.d. 1. Ini fitur terpenting: makin besar => makin mungkin lampu menyala.
    # roi_top_ratio diteruskan ke pcd() dan dipakai juga di sini, jadi keduanya selalu sama.
    total_piksel_roi = int(h * roi_top_ratio) * w
    piksel_lampu = np.count_nonzero(mask)
    rasio_lampu = piksel_lampu / max(1, total_piksel_roi)

    # Hitung jumlah blob dan luas blob terbesar sebagai fitur tambahan.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    jumlah_blob = num_labels - 1  # dikurangi 1 karena label 0 = latar belakang
    luas_terbesar = max([stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)], default=0)

    return {
        "rasio_lampu_plafon": rasio_lampu,
        "jumlah_blob_lampu": jumlah_blob,
        "luas_blob_terbesar": luas_terbesar
    }
