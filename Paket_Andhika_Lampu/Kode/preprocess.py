"""
Preprocessing dataset Deteksi Kondisi Lampu Ruangan (Progress 1).

Yang dikerjakan:
  1. Membaca salinan lokal folder Drive "Data Primer" (TIDAK mengubah file asli).
  2. HEIC/JPG/PNG -> JPG RGB, orientasi EXIF dibetulkan, EXIF dibuang (GPS ikut hilang).
  3. Resize seragam: sisi terpanjang = --long-side (default 1024 px), rasio dipertahankan.
  4. Rename: <nama>_kelas<N>_<waktu>_<tirai>_<lampu>_t<titik>_<ulang>.jpg
     (titik 1-5 dari urutan waktu ambil, 2 foto per titik; kalau isi folder bukan 10 foto
     dipakai nomor urut _NN). Foto bebas: <nama>_<closeup|pengecoh>_<lampu>_NN.jpg
  5. Mencatat metadata ke metadata.csv dan ringkasan jumlah ke statistik.csv.
  6. Melewati duplikat ("Salinan dari ...", file "(LAMA ...", atau isi file identik).

Struktur sumber yang diharapkan (sama seperti di Drive):
  Data Primer/<Nama>-Foto/kelas_<N>_<waktu>/<buka|tutup>_<mati|menyala>/*.jpg|heic
  Data Primer/<Nama>-Foto/bebas/<closeup|pengecoh>_<mati|menyala>/*

Contoh:
  python preprocess.py --src "../Data Primer" --dst "../data_proses" --ruang ruang.csv
"""
import argparse
import csv
import hashlib
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pillow_heif = None

EKSTENSI = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
NAMA_FOLDER = {"bisma": "bisma", "andika": "andhika", "andhika": "andhika",
               "ajel": "fahrezel", "fahrezel": "fahrezel"}
POLA_KELAS = re.compile(r"kelas_(\d+)_(pagi|siang|sore)", re.I)
POLA_KONDISI = re.compile(r"^(buka|tutup)_(mati|menyala)$", re.I)
POLA_BEBAS = re.compile(r"^(closeup|pengecoh)_(mati|menyala)$", re.I)
EXIF_WAKTU = 36867  # DateTimeOriginal


def nama_anggota(folder):
    kunci = folder.lower().split("-")[0].strip()
    return NAMA_FOLDER.get(kunci, kunci)


def baca_ruang(path):
    """ruang.csv: nama,sesi,ruang,tanggal -> {(nama, sesi): (ruang, tanggal)}"""
    hasil = {}
    if path and Path(path).exists():
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                hasil[(r["nama"].strip(), r["sesi"].strip())] = (r["ruang"].strip(), r.get("tanggal", "").strip())
    return hasil


def waktu_ambil(img, path):
    try:
        exif = img.getexif()
        nilai = exif.get(EXIF_WAKTU) or exif.get_ifd(0x8769).get(EXIF_WAKTU) or exif.get(306)
        if nilai:
            return datetime.strptime(str(nilai)[:19], "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    m = re.search(r"(\d{8})_(\d{6})", path.name)  # pola nama kamera Samsung 20261024_102154
    if m:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    return datetime.fromtimestamp(path.stat().st_mtime)


def kumpulkan(src):
    """Mengembalikan daftar grup: (info_grup, [path foto])."""
    grup = []
    for orang in sorted(p for p in src.iterdir() if p.is_dir() and p.name.lower().endswith("-foto")):
        nama = nama_anggota(orang.name)
        for sesi in sorted(p for p in orang.iterdir() if p.is_dir()):
            m_kelas = POLA_KELAS.fullmatch(sesi.name.lower())
            for sub in sorted(p for p in sesi.iterdir() if p.is_dir()):
                foto = sorted(p for p in sub.iterdir()
                              if p.suffix.lower() in EKSTENSI
                              and not p.name.lower().startswith(("salinan dari", "copy of", "(lama")))
                if not foto:
                    continue
                if m_kelas and POLA_KONDISI.match(sub.name.lower()):
                    tirai, lampu = POLA_KONDISI.match(sub.name.lower()).groups()
                    info = dict(nama=nama, kategori="kelas", sesi=sesi.name.lower(),
                                no_kelas=m_kelas.group(1), waktu=m_kelas.group(2), tirai=tirai, label=lampu)
                elif sesi.name.lower() == "bebas" and POLA_BEBAS.match(sub.name.lower()):
                    jenis, lampu = POLA_BEBAS.match(sub.name.lower()).groups()
                    info = dict(nama=nama, kategori=jenis, sesi="bebas", no_kelas="",
                                waktu="", tirai="", label=lampu)
                else:
                    print(f"  [lewati] folder tidak dikenal: {sub.relative_to(src)}")
                    continue
                grup.append((info, foto))
    return grup


def proses(args):
    src, dst = Path(args.src).resolve(), Path(args.dst).resolve()
    if dst == src or src in dst.parents:
        raise SystemExit("--dst tidak boleh berada di dalam --src (file asli tidak boleh tersentuh).")
    if pillow_heif is None:
        print("Peringatan: pillow-heif belum terpasang, file HEIC akan dilewati (pip install pillow-heif).")
    ruang = baca_ruang(args.ruang)
    dst.mkdir(parents=True, exist_ok=True)
    sudah = {}
    baris = []

    for info, daftar in kumpulkan(src):
        item = []
        for p in daftar:
            data = p.read_bytes()
            md5 = hashlib.md5(data).hexdigest()
            if md5 in sudah:
                print(f"  [duplikat] {p.relative_to(src)} = {sudah[md5]}")
                continue
            try:
                img = Image.open(p)
                img.load()
            except Exception as e:
                print(f"  [gagal baca] {p.relative_to(src)}: {e}")
                continue
            sudah[md5] = str(p.relative_to(src))
            item.append((waktu_ambil(img, p), p, img, md5))
        item.sort(key=lambda t: (t[0], t[1].name))

        sepuluh = info["kategori"] == "kelas" and len(item) == 10
        ruang_sesi, tanggal = ruang.get((info["nama"], info["sesi"]), ("", ""))
        for i, (t, p, img, md5) in enumerate(item):
            if info["kategori"] == "kelas":
                dasar = f'{info["nama"]}_kelas{info["no_kelas"]}_{info["waktu"]}_{info["tirai"]}_{info["label"]}'
                titik, ulang = (i // 2 + 1, i % 2 + 1) if sepuluh else ("", "")
                akhir = f"t{titik}_{ulang}" if sepuluh else f"{i + 1:02d}"
            else:
                dasar = f'{info["nama"]}_{info["kategori"]}_{info["label"]}'
                titik, ulang, akhir = "", "", f"{i + 1:02d}"
            nama_baru = f"{dasar}_{akhir}.jpg"

            w0, h0 = img.size
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            skala = args.long_side / max(rgb.size)
            if skala < 1:
                rgb = rgb.resize((round(rgb.width * skala), round(rgb.height * skala)), Image.LANCZOS)
            rgb.save(dst / nama_baru, "JPEG", quality=92)  # tanpa EXIF

            baris.append(dict(file=nama_baru, file_asli=str(p.relative_to(src)).replace("\\", "/"),
                              nama=info["nama"], kategori=info["kategori"], sesi=info["sesi"],
                              waktu=info["waktu"], ruang=ruang_sesi, tanggal=tanggal,
                              tirai=info["tirai"], label=info["label"], titik=titik, ulang=ulang,
                              waktu_ambil=t.strftime("%Y-%m-%d %H:%M:%S"),
                              format_asli=p.suffix.lower().lstrip("."), lebar_asli=w0, tinggi_asli=h0,
                              lebar=rgb.width, tinggi=rgb.height, md5_asli=md5))
        print(f'{info["nama"]:9s} {info["sesi"]:13s} {info["tirai"] or info["kategori"]:8s} '
              f'{info["label"]:8s} {len(item):3d} foto' + ("" if sepuluh or info["kategori"] != "kelas" else "  <- bukan 10"))

    if not baris:
        raise SystemExit("Tidak ada foto yang diproses. Cek --src.")
    with open(dst / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(baris[0]))
        w.writeheader()
        w.writerows(baris)

    hitung = Counter((b["nama"], b["sesi"], b["ruang"], b["kategori"], b["label"]) for b in baris)
    with open(dst / "statistik.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["nama", "sesi", "ruang", "kategori", "label", "jumlah"])
        for k in sorted(hitung):
            w.writerow([*k, hitung[k]])
    label = Counter(b["label"] for b in baris)
    print(f"\nSelesai: {len(baris)} foto -> {dst}")
    print("Per label:", dict(label))
    print("Tanpa ruang tercatat:", sum(1 for b in baris if b["kategori"] == "kelas" and not b["ruang"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help='folder salinan lokal "Data Primer"')
    ap.add_argument("--dst", required=True, help="folder keluaran (di luar --src)")
    ap.add_argument("--ruang", default="ruang.csv", help="CSV nama,sesi,ruang,tanggal")
    ap.add_argument("--long-side", type=int, default=1024)
    proses(ap.parse_args())
