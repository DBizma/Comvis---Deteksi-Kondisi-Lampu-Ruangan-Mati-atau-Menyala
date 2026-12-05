"""Baseline klasifikasi lampu dengan fitur mask PCD."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from fitur_m2 import FEATURE_COLUMNS, FEATURE_VERSION, ekstrak_fitur
from m2_common import (
    BASE,
    LABELS,
    SEED,
    metrik,
    tabel_markdown,
    tulis_template,
    validasi_metadata,
)


def kandidat_model():
    return {
        "SVM": (
            Pipeline([("scaler", StandardScaler()), ("model", SVC())]),
            {
                "model__C": [0.1, 1, 10],
                "model__kernel": ["linear", "rbf"],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "RandomForest": (
            Pipeline(
                [
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=200, random_state=SEED, n_jobs=2
                        ),
                    )
                ]
            ),
            {
                "model__max_depth": [3, 6, None],
                "model__min_samples_leaf": [1, 3, 5],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "KNN": (
            Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())]),
            {
                "model__n_neighbors": [3, 5, 9, 15],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        ),
    }


def pilih_parameter(base, grid, train, val):
    """Tidak menerima data test. Tie F1 -> accuracy -> urutan grid tetap."""
    best, best_key, best_params, trials = None, (-1, -1), None, []
    for params in ParameterGrid(grid):
        model = clone(base).set_params(**params)
        model.fit(train[FEATURE_COLUMNS], train["target"])
        score = metrik(val["target"], model.predict(val[FEATURE_COLUMNS]))
        trials.append({"params": json.dumps(params, sort_keys=True), **score})
        key = (score["f1"], score["accuracy"])
        if key > best_key:
            best, best_key, best_params = model, key, params
    return best, best_params, trials


def buat_fitur(meta, data_dir):
    records = []
    for i, name in enumerate(meta["file"], 1):
        image = cv2.imread(str(data_dir / name))
        if image is None:
            raise ValueError(f"Gagal membaca foto: {name}")
        if max(image.shape[:2]) > 1024:
            raise ValueError(f"Foto {name} belum di-resize M1 (maksimal 1024 px).")
        records.append(ekstrak_fitur(image))
        if i % 100 == 0:
            print(f"Fitur: {i}/{len(meta)}", flush=True)
    table = pd.concat([meta.reset_index(drop=True), pd.DataFrame(records)], axis=1)
    table["target"] = table["label"].map(LABELS)
    table["dipakai_eksperimen"] = table["kategori"].ne("pengecoh")
    if not np.isfinite(table[FEATURE_COLUMNS].to_numpy()).all():
        raise ValueError("Fitur mengandung NaN/inf.")
    return table


def gambar_error(predictions, data_dir, out):
    errors = predictions.loc[predictions["salah"]].copy()
    errors["tipe_error"] = np.where(
        errors["prediksi"].eq("menyala"), "false_positive", "false_negative"
    )
    # Penyebab tidak ditebak dari label: anotasi manual setelah melihat foto + mask.
    errors["penyebab_manual"] = ""
    errors["catatan_manual"] = ""
    errors.to_csv(out / "analisis_error.csv", index=False)
    for model_name in predictions["model"].unique():
        subset = errors.loc[errors["model"].eq(model_name)]
        # Seimbangkan FP/FN pada contoh agar kedua jenis kegagalan bisa diperiksa.
        sample = pd.concat(
            [
                subset.loc[subset["tipe_error"].eq(kind)].head(4)
                for kind in ["false_positive", "false_negative"]
            ]
        )
        if sample.empty:
            continue
        fig, axes = plt.subplots(
            len(sample), 2, figsize=(10, 3 * len(sample)), squeeze=False
        )
        from pcd import pcd

        for ax, (_, row) in zip(axes, sample.iterrows()):
            img = cv2.imread(str(data_dir / row["file"]))
            ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax[0].set_title(
                f"Asli: {row['label']} | Prediksi: {row['prediksi']}\n{row['file']}",
                fontsize=8,
            )
            ax[1].imshow(pcd(img), cmap="gray", vmin=0, vmax=255)
            ax[1].set_title("Mask PCD (putih = kandidat lampu)", fontsize=9)
            for a in ax:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"error_{model_name}.png", dpi=110)
        plt.close(fig)
    return errors


def run_experiment(data_dir=BASE / "data_proses", out=BASE / "hasil_m2"):
    data_dir, out = Path(data_dir).resolve(), Path(out).resolve()
    if out == data_dir or data_dir in out.parents or out in data_dir.parents:
        raise ValueError("Folder hasil harus terpisah dari folder data.")
    meta = pd.read_csv(data_dir / "metadata.csv", dtype={"ruang": str}).fillna("")
    validasi_metadata(meta, data_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    table = buat_fitur(meta, data_dir)
    table.to_csv(out / "fitur_handcrafted.csv", index=False)
    data = table.loc[table["dipakai_eksperimen"]].copy()
    parts = {s: data.loc[data["split"].eq(s)].copy() for s in ["train", "val", "test"]}
    print("Split:", {s: len(d) for s, d in parts.items()}, flush=True)
    selected, searches, parameters, validation = {}, [], {}, []
    # Seluruh pemilihan diselesaikan sebelum ada prediksi test.
    for name, (base, grid) in kandidat_model().items():
        print(f"Memilih parameter {name} dari validasi...", flush=True)
        model, params, trials = pilih_parameter(
            base, grid, parts["train"], parts["val"]
        )
        selected[name], parameters[name] = model, params
        searches.extend([{"model": name, **trial} for trial in trials])
        validation.append(
            {
                "model": name,
                **metrik(
                    parts["val"]["target"], model.predict(parts["val"][FEATURE_COLUMNS])
                ),
            }
        )
    winner = max(validation, key=lambda r: (r["f1"], r["accuracy"]))["model"]
    pd.DataFrame(searches).to_csv(out / "pencarian_parameter.csv", index=False)
    summary, predictions, grouped = [], [], []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, model) in zip(axes, selected.items()):
        joblib.dump(
            {
                "model": model,
                "feature_columns": FEATURE_COLUMNS,
                "feature_version": FEATURE_VERSION,
                "labels": LABELS,
                "params": parameters[name],
            },
            out / "models" / f"{name}.joblib",
        )
        for split, part in parts.items():
            pred = model.predict(part[FEATURE_COLUMNS])
            summary.append(
                {"model": name, "split": split, **metrik(part["target"], pred)}
            )
            if split != "test":
                continue
            rows = part[
                [
                    "file",
                    "nama",
                    "sesi",
                    "ruang",
                    "kategori",
                    "tirai",
                    "waktu",
                    "label",
                    "target",
                ]
            ].copy()
            rows["model"] = name
            rows["pred_target"] = pred
            rows["prediksi"] = np.where(pred == 1, "menyala", "mati")
            rows["salah"] = pred != part["target"].to_numpy()
            predictions.append(rows)
            for column in ["tirai", "waktu", "ruang", "kategori"]:
                for value, group in rows.groupby(column, dropna=False):
                    grouped.append(
                        {
                            "model": name,
                            "kelompok": column,
                            "nilai": value or "tidak_berlaku",
                            **metrik(group["target"], group["pred_target"]),
                        }
                    )
            # Hasil kelas saja memisahkan evaluasi ruangan dari foto close-up.
            kelas = rows.loc[rows["kategori"].eq("kelas")]
            grouped.append(
                {
                    "model": name,
                    "kelompok": "subset",
                    "nilai": "kelas_saja",
                    **metrik(kelas["target"], kelas["pred_target"]),
                }
            )
            ConfusionMatrixDisplay.from_predictions(
                part["target"],
                pred,
                labels=[0, 1],
                display_labels=["Mati", "Menyala"],
                colorbar=False,
                ax=ax,
                cmap="Blues",
            )
            ax.set_title(name)
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Label sebenarnya")
    fig.suptitle("Eksperimen A - confusion matrix data uji (eksploratif)")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    summary = pd.DataFrame(summary)
    predictions = pd.concat(predictions, ignore_index=True)
    summary.to_csv(out / "perbandingan_model.csv", index=False)
    predictions.to_csv(out / "prediksi_test.csv", index=False)
    pd.DataFrame(grouped).to_csv(out / "evaluasi_per_kondisi.csv", index=False)
    errors = gambar_error(predictions, data_dir, out)
    audit = {
        "seed": SEED,
        "feature_version": FEATURE_VERSION,
        "features": FEATURE_COLUMNS,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "metadata_sha256": hashlib.sha256(
            (data_dir / "metadata.csv").read_bytes()
        ).hexdigest(),
        "pcd_sha256": hashlib.sha256(
            Path(__file__).with_name("pcd.py").read_bytes()
        ).hexdigest(),
        "split_counts": {s: len(d) for s, d in parts.items()},
        "excluded_pengecoh": int((~table["dipakai_eksperimen"]).sum()),
        "pemilihan": "F1 validasi, lalu accuracy validasi, lalu urutan kandidat tetap; tidak refit train+val",
        "model_pilihan_validasi": winner,
        "parameters": parameters,
        "peringatan": [
            "PCD M1 sudah dieksplorasi pada test ini; hasil bukan estimasi final independen.",
            "Ruang 3.14 terdapat pada train dan test; pembagian bukan murni per ruang.",
            "Validasi hanya 40 foto satu sesi/ruang; tuning dapat overfit validasi.",
            "Close-up ikut eksperimen; hasil foto kelas dilaporkan terpisah.",
            "Bercak pada mask bukan jumlah lampu fisik; mask kosong bukan bukti lampu mati.",
        ],
    }
    (out / "konfigurasi.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tulis_laporan(summary, errors, audit, out)
    print(summary.to_string(index=False), flush=True)
    print(f"Pilihan berdasarkan validasi: {winner}. Hasil: {out}", flush=True)
    return summary


def tulis_laporan(summary, errors, audit, out):
    counts = []
    for name in summary["model"].unique():
        subset = errors.loc[errors["model"].eq(name)]
        fp = int(subset["tipe_error"].eq("false_positive").sum())
        fn = int(subset["tipe_error"].eq("false_negative").sum())
        counts.append(f"- {name}: {len(subset)} salah ({fp} FP, {fn} FN).")
    table = tabel_markdown(
        summary,
        [
            (c, c)
            for c in ["model", "split", "n", "accuracy", "precision", "recall", "f1"]
        ],
    )
    tulis_template(
        "baseline",
        out / "LAPORAN_M2.md",
        split_counts=audit["split_counts"],
        excluded=audit["excluded_pengecoh"],
        selected=audit["model_pilihan_validasi"],
        results=table,
        errors="\n".join(counts),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data_proses")
    parser.add_argument("--out", type=Path, default=BASE / "hasil_m2")
    args = parser.parse_args()
    run_experiment(args.data_dir, args.out)
