"""
pcd_v2.py - Blok bangunan dan pipeline PCD versi 2 (hasil eksplorasi di pcd_eksplorasi2.ipynb)
Penanggung Jawab: Mahasiswa 1 (Andhika)

pcd.py (versi 1) TIDAK diubah, supaya mask PNG dan fitur yang sudah dipakai M2/M3 tetap valid.

Apa isi file ini, bahasa sederhana:
  1. Fungsi-fungsi kecil (potong ROI, threshold HSV/LAB, morfologi, analisis blob) yang dipakai
     notebook eksplorasi 2 supaya tiap tahap PCD bisa diuji sendiri-sendiri.
  2. pcd_v2(): pipeline yang sama dengan pcd() versi 1, ditambah TIGA opsi yang hasil
     eksplorasinya paling menjanjikan (tetapi belum terbukti signifikan, lihat notebook bagian 10):
       - gamma_adaptif : gamma disesuaikan dengan kecerahan rata-rata ROI tiap foto
       - aspek_max     : buang blob yang terlalu memanjang (dinding/garis tepi)
       - inti_min      : threshold ganda (hysteresis). Blob hanya dipertahankan bila punya minimal
                         inti_min piksel yang jenuh (V >= 254). Lampu punya inti jenuh, dinding
                         terang biasanya tidak.
     Dengan semua opsi dimatikan (bawaan), hasilnya SAMA PERSIS dengan pcd() versi 1.
  3. hitung_fitur_pcd_v2(): fitur yang lebih kaya untuk Eksperimen A (ML klasik).

Hipotesis yang sudah diuji dan TERBANTAH (tidak dimasukkan ke pipeline):
  filter kontras blob terhadap sekitar, membuang blob yang menempel tepi atas foto,
  top-hat (kontras lokal), segmentasi LAB, fitur relatif ROI terhadap seluruh foto,
  filter warna blob (a*, b*), filter posisi blob, ROI dua zona, koreksi eksposur -1 EV.
"""

import cv2
import numpy as np

K_OPEN = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
K_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
K_DALAM = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))     # batas dalam cincin sekitar blob
K_LUAR = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))    # batas luar cincin sekitar blob
PAD = 3                                                           # baris nol di bawah ROI, meniru pcd.py


def potong_roi(img_bgr, roi_top_ratio=0.3):
    """Ambil bagian atas citra (area plafon). Tinggi dihitung sama seperti pcd.py: int(h * rasio)."""
    return img_bgr[: int(img_bgr.shape[0] * roi_top_ratio)]


def ambang_hsv(roi_bgr, v_min=235, s_max=75):
    """Piksel putih-terang: V tinggi dan S rendah (0/255)."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 2] >= v_min) & (hsv[..., 1] <= s_max)).astype(np.uint8) * 255


def ambang_lab(roi_bgr, l_min=215, kroma_max=4):
    """Versi LAB: L tinggi dan kroma sqrt(a^2+b^2) rendah (0/255). a dan b OpenCV bergeser 128."""
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    kroma = np.hypot(lab[..., 1].astype(np.float32) - 128, lab[..., 2].astype(np.float32) - 128)
    return ((lab[..., 0] >= l_min) & (kroma <= kroma_max)).astype(np.uint8) * 255


def bersihkan(mask, buka=True, tutup=True):
    """Opening 3x3 lalu closing 5x5. Diberi bantalan nol di bawah agar sama persis dengan pcd.py,
    yang menganggap baris di bawah batas ROI berisi nol."""
    m = np.vstack([mask, np.zeros((PAD, mask.shape[1]), mask.dtype)])
    if buka:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K_OPEN)
    if tutup:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K_CLOSE)
    return m[: mask.shape[0]]


def analisis_blob(mask, v_chan, lab=None):
    """Tabel sifat tiap blob (connected components, 8 tetangga).

    Kolom: label, luas, x, y, lebar, tinggi, extent (luas / kotak pembatas),
    aspek (sisi panjang / sisi pendek), tempel_atas / tempel_kiri / tempel_kanan,
    v_dalam (rata-rata V di blob), v_sekitar (rata-rata V di cincin sekitar), kontras (selisih keduanya),
    inti (jumlah piksel jenuh V >= 254 di blob), cy (posisi tengah blob, 0 = tepi atas ROI, 1 = tepi bawah).
    Bila citra LAB diberikan: a, b (rata-rata a* dan b* blob, pusat 0).
    """
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    H, W = mask.shape
    baris = []
    for i in range(1, n):
        x, y, w, h, luas = (int(t) for t in st[i])
        m = 12                                              # margin = setengah K_LUAR dibulatkan
        y0, y1, x0, x1 = max(0, y - m), min(H, y + h + m), max(0, x - m), min(W, x + w + m)
        blob = (lbl[y0:y1, x0:x1] == i).astype(np.uint8)
        v = v_chan[y0:y1, x0:x1]
        cincin = (cv2.dilate(blob, K_LUAR) > 0) & (cv2.dilate(blob, K_DALAM) == 0)
        v_dalam = float(v[blob > 0].mean())
        v_sekitar = float(v[cincin].mean()) if cincin.any() else v_dalam
        di = blob > 0
        d = dict(inti=int((v[di] >= 254).sum()), cy=(y + h / 2) / H)
        if lab is not None:
            d['a'] = float(lab[y0:y1, x0:x1, 1][di].mean()) - 128
            d['b'] = float(lab[y0:y1, x0:x1, 2][di].mean()) - 128
        baris.append(dict(label=i, luas=luas, x=x, y=y, lebar=w, tinggi=h, **d,
                          extent=luas / (w * h), aspek=max(w, h) / min(w, h),
                          tempel_atas=y == 0, tempel_kiri=x == 0, tempel_kanan=x + w == W,
                          v_dalam=v_dalam, v_sekitar=v_sekitar, kontras=v_dalam - v_sekitar))
    return baris


def gamma_adaptif_roi(roi_bgr):
    """Gamma yang membuat rata-rata V ROI menjadi 0,5 (foto terang digelapkan, foto gelap dicerahkan).
    Batas gamma 0,3 sampai 3 supaya tidak ekstrem."""
    v = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)[..., 2].mean() / 255
    g = float(np.clip(np.log(0.5) / np.log(max(v, 1e-3)), 0.3, 3.0))
    tabel = (255 * (np.arange(256) / 255.0) ** g).astype(np.uint8)
    return cv2.LUT(roi_bgr, tabel)


def mask_roi_blob(roi, v_min, s_max, luas_min, luas_max, aspek_max=None, inti_min=None):
    """Mask ROI setelah threshold, morfologi, dan saring blob. Mengembalikan (mask, v_chan)."""
    mask = bersihkan(ambang_hsv(roi, v_min, s_max))
    v_chan = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[..., 2]
    n, lbl, _, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boleh = np.zeros(n, bool)
    for b in analisis_blob(mask, v_chan):
        ok = luas_min <= b['luas'] <= luas_max
        if aspek_max is not None:
            ok &= b['aspek'] <= aspek_max
        if inti_min is not None:
            ok &= b['inti'] >= inti_min
        boleh[b['label']] = ok
    return boleh[lbl].astype(np.uint8) * 255, v_chan


def pcd_v2(img_bgr, roi_top_ratio=0.3, v_min=235, s_max=75, luas_min=15, luas_max=50000,
           gamma_adaptif=False, aspek_max=None, inti_min=None):
    """Pipeline versi 2. Bawaan (semua opsi mati) = pcd() versi 1.
    Mengembalikan mask biner 0/255 seukuran citra."""
    roi = potong_roi(img_bgr, roi_top_ratio)
    if gamma_adaptif:
        roi = gamma_adaptif_roi(roi)
    mask, _ = mask_roi_blob(roi, v_min, s_max, luas_min, luas_max, aspek_max, inti_min)
    penuh = np.zeros(img_bgr.shape[:2], np.uint8)
    penuh[: mask.shape[0]] = mask
    return penuh


def hitung_fitur_pcd_v2(img_bgr, roi_top_ratio=0.3, **kw):
    """Fitur ringkas untuk ML klasik (Eksperimen A). Semua dihitung dari ROI plafon.

    rasio_lampu_plafon : piksel mask / luas ROI (fitur utama, sama dengan versi 1)
    rasio_v240, rasio_v250 : rasio piksel putih-terang pada ambang V lebih ketat (mentah, tanpa morfologi)
    jumlah_blob, luas_blob_terbesar (relatif luas ROI), aspek_median : bentuk blob
    v_persentil_995 : persentil ke-99,5 kanal V di ROI (menangkap bercak terang kecil)
    a_terang, b_terang : rata-rata a* dan b* (LAB, pusat 0) piksel putih-terang. Lampu LED sedikit lebih
                         'dingin/hijau' (a* lebih rendah) daripada dinding putih kena matahari.
                         Bernilai 0 bila piksel terang kurang dari 20.
    """
    roi = potong_roi(img_bgr, roi_top_ratio)
    luas_roi = roi.shape[0] * roi.shape[1]
    mask, v_chan = mask_roi_blob(roi, kw.get('v_min', 235), kw.get('s_max', 75), kw.get('luas_min', 15),
                              kw.get('luas_max', 50000), kw.get('aspek_max'))
    blob = analisis_blob(mask, v_chan)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    terang = (hsv[..., 2] >= 235) & (hsv[..., 1] <= 75)
    ada = terang.sum() >= 20
    return {
        'rasio_lampu_plafon': np.count_nonzero(mask) / luas_roi,
        'rasio_v240': ((hsv[..., 2] >= 240) & (hsv[..., 1] <= 75)).mean(),
        'rasio_v250': ((hsv[..., 2] >= 250) & (hsv[..., 1] <= 75)).mean(),
        'jumlah_blob': len(blob),
        'luas_blob_terbesar': max((b['luas'] for b in blob), default=0) / luas_roi,
        'aspek_median': float(np.median([b['aspek'] for b in blob])) if blob else 0.0,
        'v_persentil_995': float(np.percentile(v_chan, 99.5)),
        'a_terang': float(lab[..., 1][terang].mean() - 128) if ada else 0.0,
        'b_terang': float(lab[..., 2][terang].mean() - 128) if ada else 0.0,
    }
