"""
pcd.py - Modul Pipeline Pengolahan Citra Digital (PCD) Terbaik
Penanggung Jawab: Mahasiswa 1 (Andhika)

Fungsi utama:
  pcd(img_bgr) -> citra_hasil_pcd (mask biner / visualisasi fitur lampu)

Strategi PCD Terpilih:
  1. Cropping / Masking Region of Interest (ROI) plafon (area 40-50% bagian atas citra)
     untuk meminimalkan interferensi cahaya jendela, pantulan lantai, dan meja.
  2. Konversi ruang warna ke HSV:
     - Lampu menyala memiliki intensitas Value (V) sangat tinggi (mendekati 255)
       dan Saturation (S) relatif rendah (putih/pucat, S <= 70).
     - Cahaya matahari langsung/pantulan luar umumnya memiliki warna/saturasi berbeda
       atau berada di luar area plafon utama.
  3. Morphological Operations (Opening lalu Closing):
     - Membuang noise titik-titik kecil yang bukan lampu.
     - Merapatkan area blob sumber cahaya lampu yang terfragmentasi.
  4. Connected Components & Filtering Luas/Bentuk Blob:
     - Menyaring blob dengan ukuran area tertentu (menghindari noise piksel tunggal
       maupun area luar biasa besar yang merupakan overexposed jendela).
"""

import cv2
import numpy as np


def pcd(img_bgr, roi_top_ratio=0.5, v_thresh=235, s_thresh=75, min_blob_area=15, max_blob_area=50000):
    """
    Menjalankan pipeline PCD terbaik untuk mendeteksi sumber cahaya lampu plafon.

    Args:
        img_bgr (np.ndarray): Citra input dalam format BGR (standar OpenCV).
        roi_top_ratio (float): Proporsi tinggi citra dari atas yang dianggap area plafon (default: 0.5 = 50% atas).
        v_thresh (int): Ambang batas minimum kanal Value (0-255).
        s_thresh (int): Ambang batas maksimum kanal Saturation (0-255) untuk mendeteksi warna putih terang.
        min_blob_area (int): Luas piksel minimum untuk sebuah blob lampu yang valid.
        max_blob_area (int): Luas piksel maksimum untuk sebuah blob lampu yang valid.

    Returns:
        mask_lampu (np.ndarray): Mask biner (0 atau 255) dengan dimensi sama persis seperti citra input.
    """
    h, w = img_bgr.shape[:2]

    # 1. Konversi ke HSV
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h_chan, s_chan, v_chan = cv2.split(hsv)

    # 2. Thresholding: Cari piksel yang sangat terang (V tinggi) dan bernuansa putih (S rendah)
    # Lampu plafon menyala umumnya putih menyilaukan (low saturation, very high value)
    mask_terang = (v_chan >= v_thresh) & (s_chan <= s_thresh)
    mask_terang = mask_terang.astype(np.uint8) * 255

    # 3. Batasi hanya pada Region of Interest (ROI) Plafon (bagian atas citra)
    roi_h = int(h * roi_top_ratio)
    mask_roi = np.zeros_like(mask_terang)
    mask_roi[:roi_h, :] = mask_terang[:roi_h, :]

    # 4. Operasi Morfologi: Opening untuk hilangkan noise, Closing untuk menyatukan lampu
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask_clean = cv2.morphologyEx(mask_roi, cv2.MORPH_OPEN, kernel_open)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel_close)

    # 5. Connected Components Analysis untuk memfilter luas blob
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_clean, connectivity=8)

    mask_final = np.zeros_like(mask_clean)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if min_blob_area <= area <= max_blob_area:
            mask_final[labels == i] = 255

    return mask_final


def hitung_fitur_pcd(img_bgr):
    """
    Menghasilkan fitur ringkas dari hasil PCD untuk baseline model.

    Returns:
        dict: Fitur-fitur statistik dan blob hasil PCD.
    """
    h, w = img_bgr.shape[:2]
    mask = pcd(img_bgr)
    
    total_piksel_roi = (h * 0.5) * w
    piksel_lampu = np.count_nonzero(mask)
    rasio_lampu = piksel_lampu / max(1, total_piksel_roi)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    jumlah_blob = num_labels - 1
    luas_terbesar = max([stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)], default=0)

    return {
        "rasio_lampu_plafon": rasio_lampu,
        "jumlah_blob_lampu": jumlah_blob,
        "luas_blob_terbesar": luas_terbesar
    }
