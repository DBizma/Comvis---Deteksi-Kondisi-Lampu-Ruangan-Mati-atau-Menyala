"""Inferensi deteksi lampu ruangan (versi 23 Nov): A (PCD + fitur + WeightedKNN), B (foto mentah + ResNet50), C (foto RGB + mask PCD 4 kanal + ResNet50)."""
import os, glob, sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import warnings
warnings.filterwarnings("ignore", message="The structure of")
import numpy as np, pandas as pd, cv2, joblib
from PIL import Image, ImageOps
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass
import keras
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Kode'))  # pcd.py, pcd_v2.py milik M1
from pcd import pcd
from pcd_v2 import hitung_fitur_pcd_v2

DIR = os.path.dirname(os.path.abspath(__file__))
S = 224


def baca_foto(path):
    """Baca foto, putar sesuai EXIF, kecilkan sisi panjang ke 1024 px (sama seperti dataset). Kembalikan BGR + ISO + shutter."""
    im = Image.open(path)
    exif = im.getexif().get_ifd(0x8769) if hasattr(im, 'getexif') else {}
    iso = exif.get(34855)
    if isinstance(iso, (tuple, list)):
        iso = iso[0]
    shutter = exif.get(33434)
    im = ImageOps.exif_transpose(im).convert('RGB')
    im.thumbnail((1024, 1024), Image.LANCZOS)
    bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    iso = float(iso) if iso else None
    shutter = float(shutter) if shutter else None
    return bgr, iso, shutter


def input_B(bgr):
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (S, S), interpolation=cv2.INTER_AREA)


def input_C4(bgr):
    """RGB + mask PCD sebagai kanal ke-4 (warna tidak dibuang)."""
    return cv2.resize(np.dstack([cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), pcd(bgr)]), (S, S), interpolation=cv2.INTER_AREA)


# preprocessing bawaan tiap backbone (sama dengan saat latih)
PREP = {'resnet50': lambda x: x[..., ::-1] - np.array([103.939, 116.779, 123.68], 'float32'),
        'mnv2': lambda x: x / 127.5 - 1}
MODEL_DL = {'B': 'resnet50_B', 'C': 'resnet50_C4'}


class Detektor:
    def __init__(self, folder=os.path.join(DIR, 'models')):
        self.A = joblib.load(os.path.join(folder, 'model_A_wknn.joblib'))
        self.dl = {}
        for exp, nama in MODEL_DL.items():
            self.dl[exp] = []
            for p in sorted(glob.glob(os.path.join(folder, f'fitur_{nama}_s*.keras'))):
                h = np.load(p.replace('fitur_', 'head_').replace('.keras', '.npz'))
                ad = (h['adaptor_w'], h['adaptor_b']) if 'adaptor_w' in h else None   # adaptor 1x1: 4 kanal -> 3 kanal
                self.dl[exp].append((keras.models.load_model(p, compile=False), h['w'], float(h['b'][0]), ad))

    def _dl(self, exp, x):
        x = x.astype('float32')
        prep = PREP[MODEL_DL[exp].split('_')[0]]
        probs, cams = [], []
        for fitur, w, b, ad in self.dl[exp]:
            xi = prep(x @ ad[0] + ad[1] if ad is not None else x)[None]
            A = fitur(xi, training=False).numpy()[0]          # 7x7xK (peta fitur terakhir)
            logit = A.mean((0, 1)) @ w + b
            probs.append(1 / (1 + np.exp(-logit)))
            cams.append(A @ w)                                # CAM: kontribusi tiap area ke skor "menyala"
        return float(np.mean(probs)), np.mean(cams, 0)

    def prediksi(self, path):
        bgr, iso, shutter = baca_foto(path)
        f = {f'pcd9__{k}': v for k, v in hitung_fitur_pcd_v2(bgr).items()}
        f['log2_iso'] = np.log2(iso) if iso else np.nan
        f['log2_exposure_s'] = np.log2(shutter) if shutter else np.nan
        pA = float(self.A['model'].predict_proba(pd.DataFrame([f])[self.A['columns']])[0, 1])
        pB, camB = self._dl('B', input_B(bgr))
        pC, camC = self._dl('C', input_C4(bgr))
        return dict(bgr=bgr, mask=pcd(bgr), iso=iso, shutter=shutter,
                    prob={'A': pA, 'B': pB, 'C': pC}, cam={'B': camB, 'C': camC})


def overlay_cam(bgr, cam, prob):
    """Area terang kehijauan = area yang paling mendorong keputusan model; area gelap = tidak dipakai."""
    c = cam if prob >= 0.5 else -cam
    c = np.maximum(c, 0)
    c = c / (c.max() + 1e-6)
    c = cv2.resize(c.astype('float32'), (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_CUBIC)[..., None]
    hijau = np.zeros_like(bgr, dtype='float32'); hijau[..., 1] = 255
    out = bgr.astype('float32') * (0.25 + 0.75 * c) * (1 - 0.35 * c) + hijau * 0.35 * c
    return np.clip(out, 0, 255).astype('uint8')


def overlay_mask(bgr, mask):
    out = bgr.copy()
    out[mask > 0] = (0, 255, 0)
    h = int(bgr.shape[0] * 0.3)
    cv2.line(out, (0, h), (bgr.shape[1], h), (255, 128, 0), 3)
    return out
