"""Fungsi bersama untuk evaluasi dan laporan eksperimen M2."""

import hashlib
from pathlib import Path
from string import Template

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut

BASE = Path(__file__).resolve().parents[1]
LABELS = {"mati": 0, "menyala": 1}
SEED = 42


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cek_hash_sumber(expected):
    paths = {
        "metadata": BASE / "data_proses/metadata.csv",
        "exif": BASE / "data_proses/exif_ringkas.csv",
        "pcd_v1": Path(__file__).with_name("pcd.py"),
        "pcd_v2": Path(__file__).with_name("pcd_v2.py"),
    }
    for name, path in paths.items():
        if sha256_file(path) != expected[name]:
            raise ValueError(
                f"Sumber {name} berubah; jalankan eksperimen_fitur_exif.py dahulu."
            )


def skor_antar_ruang(model, data, columns):
    """Fit ulang seluruh pipeline pada tiap fold ruang."""
    x, y, groups = data[columns], data["target"], data["ruang"]
    scores = []
    for fit_idx, score_idx in LeaveOneGroupOut().split(x, y, groups):
        fitted = clone(model).fit(x.iloc[fit_idx], y.iloc[fit_idx])
        scores.append(
            {
                "ruang_holdout": str(groups.iloc[score_idx].iloc[0]),
                **metrik(y.iloc[score_idx], fitted.predict(x.iloc[score_idx])),
            }
        )
    return scores


def tabel_markdown(frame, columns):
    """Columns berisi pasangan (nama kolom, judul)."""

    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "-" if np.isnan(value) else f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    names, titles = zip(*columns)
    rows = [
        "| " + " | ".join(titles) + " |",
        "| " + " | ".join(["---"] * len(names)) + " |",
    ]
    rows.extend(
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in frame[list(names)].itertuples(index=False, name=None)
    )
    return "\n".join(rows)


def tulis_template(name, output, **values):
    template = Path(__file__).with_name("laporan") / f"{name}.md"
    text = Template(template.read_text(encoding="utf-8")).substitute(values)
    Path(output).write_text(text, encoding="utf-8")


def metrik(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        n=len(y),
        accuracy=float(accuracy_score(y, pred)),
        precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred, zero_division=0)),
        f1=float(f1_score(y, pred, zero_division=0)),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def validasi_metadata(meta, data_dir):
    required = {
        "file",
        "label",
        "split",
        "kategori",
        "nama",
        "sesi",
        "ruang",
        "md5_asli",
        "tirai",
        "waktu",
    }
    if required - set(meta):
        raise ValueError(f"Kolom metadata kurang: {required - set(meta)}")
    if meta.empty or meta["file"].duplicated().any():
        raise ValueError("Metadata kosong atau nama file duplikat.")
    if (
        not meta["label"].isin(LABELS).all()
        or not meta["split"].isin(["train", "val", "test"]).all()
    ):
        raise ValueError("Label/split tidak dikenali.")
    hashes = meta.loc[meta["md5_asli"].notna() & meta["md5_asli"].ne("")]
    if (hashes.groupby("md5_asli")["split"].nunique() > 1).any():
        raise ValueError("Duplikat sumber melintasi split.")
    for split in ("train", "val", "test"):
        active = meta.loc[meta["kategori"].ne("pengecoh") & meta["split"].eq(split)]
        if set(active["label"]) != set(LABELS):
            raise ValueError(f"Split {split} harus memiliki kedua kelas.")
    missing = [name for name in meta["file"] if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} foto tidak tersedia: {missing[:3]}")
