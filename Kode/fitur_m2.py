"""Fitur handcrafted Eksperimen A, dihitung dari mask pipeline PCD M1."""

import cv2
import numpy as np

from pcd import pcd

FEATURE_VERSION = "mask-v1"
FEATURE_COLUMNS = [
    "rasio_lampu_plafon",
    "jumlah_blob_lampu",
    "rasio_blob_terbesar",
    "rasio_blob_rerata",
    "rasio_blob_std",
    "extent_rerata",
    "extent_maks",
    "aspect_rerata",
    "aspect_maks",
    "lebar_relatif_maks",
    "tinggi_relatif_maks",
    "pusat_y_rerata",
    "sebaran_x",
    "rasio_kiri",
    "rasio_tengah",
    "rasio_kanan",
]


def ekstrak_fitur(img_bgr):
    """Input BGR <=1024 px sisi panjang; semua fitur model berasal dari mask.

    Luas blob dinormalisasi dengan luas ROI, panjang dengan dimensi citra/ROI.
    Identitas orang, ruang, waktu, tirai, nama file, dan label bukan fitur model.
    """
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("Input harus citra BGR tiga kanal.")
    h, w = img_bgr.shape[:2]
    roi_h = int(h * 0.3)
    if roi_h < 1 or w < 3:
        raise ValueError("Citra terlalu kecil untuk ROI plafon.")
    mask = pcd(img_bgr)
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    stats, centers = stats[1:], centers[1:]
    roi_area = roi_h * w
    values = dict.fromkeys(FEATURE_COLUMNS, 0.0)
    values["rasio_lampu_plafon"] = float(np.count_nonzero(mask) / roi_area)
    values["jumlah_blob_lampu"] = n - 1
    # Kolom ini disimpan untuk kompatibilitas dengan fitur awal M1,
    # tetapi tidak digunakan model karena luas absolut bergantung resolusi.
    values["luas_blob_terbesar"] = (
        int(stats[:, cv2.CC_STAT_AREA].max()) if len(stats) else 0
    )
    if len(stats):
        areas = stats[:, cv2.CC_STAT_AREA].astype(float)
        widths = stats[:, cv2.CC_STAT_WIDTH].astype(float)
        heights = stats[:, cv2.CC_STAT_HEIGHT].astype(float)
        extent = areas / (widths * heights)
        aspect = widths / heights
        values.update(
            rasio_blob_terbesar=float(areas.max() / roi_area),
            rasio_blob_rerata=float(areas.mean() / roi_area),
            rasio_blob_std=float(areas.std() / roi_area),
            extent_rerata=float(extent.mean()),
            extent_maks=float(extent.max()),
            aspect_rerata=float(aspect.mean()),
            aspect_maks=float(aspect.max()),
            lebar_relatif_maks=float(widths.max() / w),
            tinggi_relatif_maks=float(heights.max() / roi_h),
            pusat_y_rerata=float(np.average(centers[:, 1] / roi_h, weights=areas)),
            sebaran_x=float(np.std(centers[:, 0] / w)),
        )
    for name, part in zip(
        ("kiri", "tengah", "kanan"), np.array_split(mask[:roi_h], 3, axis=1)
    ):
        values[f"rasio_{name}"] = float(np.count_nonzero(part) / part.size)
    return values


def siapkan_foto(path):
    """Samakan orientasi/resize foto baru dengan preprocessing M1, termasuk HEIC."""
    from PIL import Image, ImageOps

    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
