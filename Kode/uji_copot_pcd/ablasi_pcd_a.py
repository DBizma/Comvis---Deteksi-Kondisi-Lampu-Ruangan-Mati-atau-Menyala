# Uji copot langkah PCD (ablasi) pada Eksperimen A: fitur PCD9 dihitung ulang dengan satu langkah PCD dibuang,
# setelan WeightedKNN sama dengan hasil tuning (tidak dituning ulang).
# Jalankan dari root repo: python Kode/uji_copot_pcd/ablasi_pcd_a.py
# (opsional: python ablasi_pcd_a.py <folder root repo> <folder hasil>)
import sys, json, numpy as np, pandas as pd, cv2
from pathlib import Path
K = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(K / "Kode"))
import pcd_v2
from tuning_alternatif_m2 import build_model
from sklearn.metrics import accuracy_score, f1_score

t = pd.read_csv(K / "hasil_m2_exif/fitur_pcd_exif.csv")
t = t[t.dipakai].reset_index(drop=True)
cfg = json.load(open(K / "hasil_m2_alternatif/konfigurasi.json")); cols = cfg["columns"]
par = json.loads(pd.read_csv(K / "hasil_m2_alternatif/pilihan_parameter.csv").set_index("method").loc["WeightedKNN", "params"])
exif = ["log2_iso", "log2_exposure_s"]
pcd_cols = [c for c in cols if c.startswith("pcd9__")]
tr, te, va = t.split == "train", t.split == "test", t.split == "val"
asli_bersihkan = pcd_v2.bersihkan

def fitur(roi=0.3, morf=True, blob=True):
    pcd_v2.bersihkan = asli_bersihkan if morf else (lambda m, buka=True, tutup=True: m)
    kw = {} if blob else dict(luas_min=0, luas_max=10**9)
    rows = []
    for f in t.file:
        img = cv2.imread(str(K / "data_proses" / f))
        rows.append({f"pcd9__{k}": v for k, v in pcd_v2.hitung_fitur_pcd_v2(img, roi_top_ratio=roi, **kw).items()})
    pcd_v2.bersihkan = asli_bersihkan
    return pd.DataFrame(rows)

def global_tanpa_pcd():
    rows = []
    for f in t.file:
        img = cv2.imread(str(K / "data_proses" / f))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); v = hsv[..., 2]; s = hsv[..., 1]
        rows.append(dict(pcd9__g_mean=v.mean(), pcd9__g_std=v.std(), pcd9__g_p50=np.percentile(v, 50), pcd9__g_p90=np.percentile(v, 90),
                         pcd9__g_p995=np.percentile(v, 99.5), pcd9__g_smean=s.mean()))
    return pd.DataFrame(rows)

def nilai(X, c, w=None):
    p = dict(par) if w is None else dict(par, exif_weight=w)
    m = build_model("WeightedKNN", p, c).fit(X.loc[tr, c], t.target[tr])
    pr = m.predict(X[c])
    return dict(acc=accuracy_score(t.target[te], pr[te]), f1=f1_score(t.target[te], pr[te]),
                salah=int((pr[te] != t.target[te]).sum()), val=accuracy_score(t.target[va], pr[va])), pr

hasil, pred = [], {}
def catat(nama, X, c, w=None):
    r, pr = nilai(X, c, w); r = dict(varian=nama, **r); hasil.append(r); pred[nama] = pr; print(r, flush=True)

catat("A final (fitur tersimpan)", t, cols)
F = fitur(); X = pd.concat([F, t[exif]], axis=1)
print("selisih maks fitur hitung ulang vs tersimpan:", float((F[pcd_cols].values - t[pcd_cols].values).__abs__().max()))
catat("A final (hitung ulang)", X, cols)
for nama, kw in [("tanpa ROI (seluruh foto)", dict(roi=1.0)), ("ROI 50%", dict(roi=0.5)),
                 ("tanpa morfologi", dict(morf=False)), ("tanpa saring luas blob", dict(blob=False))]:
    catat(nama, pd.concat([fitur(**kw), t[exif]], axis=1), cols)
G = global_tanpa_pcd(); gc = list(G.columns)
catat("tanpa PCD (statistik kecerahan global)", pd.concat([G, t[exif]], axis=1), gc + exif)
catat("EXIF saja", t, exif)
catat("PCD9 saja (bobot EXIF 0)", t, cols, w=0.0)
out = Path(sys.argv[2]) if len(sys.argv) > 2 else K / "hasil_final" / "uji_copot_pcd"; out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(hasil).to_csv(out / "hasil_ablasi_pcd_A.csv", index=False)
from scipy.stats import binomtest
y = t.target.values[te]; a = pred["A final (fitur tersimpan)"][te] == y
rows = []
for k, v in pred.items():
    b = v[te] == y; n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    rows.append(dict(varian=k, hanya_A_benar=n01, hanya_varian_benar=n10, p=p))
pd.DataFrame(rows).to_csv(out / "mcnemar_ablasi_vs_A.csv", index=False); print(pd.DataFrame(rows))
catat("tanpa PCD, tanpa EXIF (kecerahan global saja)", G, gc, w=0.0)
catat("tanpa PCD, bobot EXIF 1", pd.concat([G, t[exif]], axis=1), gc + exif, w=1.0)
pd.DataFrame(hasil).to_csv(out / "hasil_ablasi_pcd_A.csv", index=False)
