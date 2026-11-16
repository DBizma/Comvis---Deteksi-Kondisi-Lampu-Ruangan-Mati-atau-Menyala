"""Perbandingan fitur PCD dan EXIF dengan seleksi parameter antar ruang."""

import hashlib
import json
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
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from eksperimen_a import kandidat_model
from fitur_m2 import FEATURE_COLUMNS, ekstrak_fitur
from m2_common import (
    BASE,
    metrik,
    skor_antar_ruang,
    tabel_markdown,
    tulis_template,
    validasi_metadata,
)
from pcd_v2 import hitung_fitur_pcd_v2

OUT = BASE / "hasil_m2_exif"
DATA = BASE / "data_proses"
EXIF2 = ["log2_iso", "log2_exposure_s"]
EXIF5 = EXIF2 + ["exif_fnum", "exif_focal35", "exif_bias_ev"]


def fitur_exif(exif):
    """Kolom identitas kamera, waktu, GPS, nama file tidak menjadi fitur."""
    result = pd.DataFrame(index=exif.index)
    for name in ["iso", "exposure_s"]:
        values = pd.to_numeric(exif[name], errors="coerce")
        result[f"log2_{name}"] = np.log2(values.where(values > 0))
    for name in ["fnum", "focal35", "bias_ev"]:
        result[f"exif_{name}"] = pd.to_numeric(exif[name], errors="coerce")
    return result


def feature_table():
    meta = pd.read_csv(DATA / "metadata.csv", dtype={"ruang": str}).fillna("")
    validasi_metadata(meta, DATA)
    exif = pd.read_csv(DATA / "exif_ringkas.csv")
    if exif["file"].duplicated().any():
        raise ValueError("File EXIF duplikat.")
    meta = meta.merge(
        exif[["file"] + ["iso", "exposure_s", "fnum", "focal35", "bias_ev"]],
        on="file",
        how="left",
        validate="one_to_one",
    )
    old, new = [], []
    for i, filename in enumerate(meta["file"], 1):
        image = cv2.imread(str(DATA / filename))
        if image is None:
            raise ValueError(f"Gagal baca {filename}")
        old.append(
            {
                f"mask16__{k}": v
                for k, v in ekstrak_fitur(image).items()
                if k in FEATURE_COLUMNS
            }
        )
        # Opsi v2 bawaan saja; tidak menggunakan gamma/inti_min yang tidak
        # diteruskan oleh fungsi hitung_fitur_pcd_v2() upstream saat ini.
        new.append({f"pcd9__{k}": v for k, v in hitung_fitur_pcd_v2(image).items()})
        if i % 100 == 0:
            print(f"Ekstraksi {i}/{len(meta)}", flush=True)
    table = pd.concat(
        [meta, pd.DataFrame(old), pd.DataFrame(new), fitur_exif(meta)], axis=1
    )
    table["target"] = table["label"].map({"mati": 0, "menyala": 1})
    table["dipakai"] = table["kategori"].ne("pengecoh")
    sets = {
        "Mask16": [f"mask16__{k}" for k in FEATURE_COLUMNS],
        "PCD9": list(new[0]),
        "EXIF2": EXIF2,
        "EXIF5": EXIF5,
        "PCD9_EXIF2": list(new[0]) + EXIF2,
        "PCD9_EXIF5": list(new[0]) + EXIF5,
    }
    numeric = list(dict.fromkeys(c for cols in sets.values() for c in cols))
    if np.isinf(table[numeric].to_numpy()).any():
        raise ValueError("Fitur inf.")
    return table, sets


def pipeline_imputasi(base):
    return Pipeline([("imputer", SimpleImputer(strategy="median"))] + base.steps)


def select_train_only(table, columns, base, grid):
    selection = table.loc[
        table["split"].eq("train") & table["kategori"].eq("kelas")
    ].copy()
    if selection["ruang"].eq("").any():
        raise ValueError("Foto kelas seleksi tanpa nomor ruang.")
    if selection["ruang"].nunique() < 2:
        raise ValueError("Butuh minimal dua ruang train.")
    all_trials, best_key, best_params = [], (-1, -1), None
    for params in ParameterGrid(grid):
        scores = skor_antar_ruang(clone(base).set_params(**params), selection, columns)
        mean_f1 = float(np.mean([s["f1"] for s in scores]))
        mean_acc = float(np.mean([s["accuracy"] for s in scores]))
        all_trials.append(
            {
                "params": json.dumps(params, sort_keys=True, default=repr),
                "cv_f1": mean_f1,
                "cv_accuracy": mean_acc,
                "folds": scores,
            }
        )
        if (mean_f1, mean_acc) > best_key:
            best_key, best_params = (mean_f1, mean_acc), params
    final = clone(base).set_params(**best_params)
    train = table.loc[table["split"].eq("train")]
    final.fit(train[columns], train["target"])
    return final, best_params, best_key, all_trials


def run():
    OUT.mkdir(exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    table, sets = feature_table()
    table.to_csv(OUT / "fitur_pcd_exif.csv", index=False)
    used = table.loc[table["dipakai"]].copy()
    models, searches, choices = {}, [], []
    # Semua pilihan parameter dan kombinasi fitur dikunci sebelum prediksi test.
    for feature_set, columns in sets.items():
        for name, (base, grid) in kandidat_model().items():
            print(f"Seleksi LORO {feature_set} / {name}...", flush=True)
            model, params, key, trials = select_train_only(
                used, columns, pipeline_imputasi(base), grid
            )
            models[(feature_set, name)] = model
            choices.append(
                {
                    "feature_set": feature_set,
                    "model": name,
                    "n_features": len(columns),
                    "cv_f1": key[0],
                    "cv_accuracy": key[1],
                    "params": json.dumps(params, sort_keys=True),
                }
            )
            for trial in trials:
                searches.append({"feature_set": feature_set, "model": name, **trial})
            joblib.dump(
                {
                    "model": model,
                    "feature_columns": columns,
                    "feature_set": feature_set,
                    "params": params,
                },
                OUT / "models" / f"{feature_set}_{name}.joblib",
            )
    choice_table = pd.DataFrame(choices)
    choice_table.to_csv(OUT / "pilihan_parameter.csv", index=False)
    winner_by_set = {
        name: group.sort_values(
            ["cv_f1", "cv_accuracy"], ascending=False, kind="stable"
        ).iloc[0]["model"]
        for name, group in choice_table.groupby("feature_set", sort=False)
    }
    winner_row = choice_table.sort_values(
        ["cv_f1", "cv_accuracy"], ascending=False, kind="stable"
    ).iloc[0]
    rows, predictions, conditions = [], [], []
    for (feature_set, name), model in models.items():
        columns = sets[feature_set]
        for split in ["train", "val", "test"]:
            data = used.loc[used["split"].eq(split)]
            pred = model.predict(data[columns])
            rows.append(
                {
                    "feature_set": feature_set,
                    "model": name,
                    "split": split,
                    **metrik(data["target"], pred),
                }
            )
            if split == "test":
                p = data[
                    ["file", "label", "target", "kategori", "tirai", "waktu", "ruang"]
                ].copy()
                p["feature_set"], p["model"], p["pred_target"] = feature_set, name, pred
                p["salah"] = p["target"].ne(p["pred_target"])
                p["exif_lengkap"] = data[EXIF5].notna().all(axis=1)
                predictions.append(p)
                for column in ["kategori", "tirai", "waktu", "exif_lengkap"]:
                    for value, sub in p.groupby(column, dropna=False):
                        conditions.append(
                            {
                                "feature_set": feature_set,
                                "model": name,
                                "kelompok": column,
                                "nilai": str(value),
                                **metrik(sub["target"], sub["pred_target"]),
                            }
                        )
    results = pd.DataFrame(rows).merge(
        choice_table.drop(columns="params"), on=["feature_set", "model"]
    )
    results["pilihan_cv_dalam_set"] = [
        winner_by_set[f] == m for f, m in zip(results["feature_set"], results["model"])
    ]
    results.to_csv(OUT / "perbandingan.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        OUT / "prediksi_test.csv", index=False
    )
    pd.DataFrame(conditions).to_csv(OUT / "evaluasi_kondisi.csv", index=False)
    (OUT / "pencarian_loro.json").write_text(
        json.dumps(searches, indent=2), encoding="utf-8"
    )
    audit = {
        "protocol": "LORO foto kelas train saja: mean F1 antar ruang, mean accuracy, urutan kandidat tetap; refit train 240 termasuk close-up; val/test tidak untuk seleksi.",
        "cv_rows": int(
            (used["split"].eq("train") & used["kategori"].eq("kelas")).sum()
        ),
        "cv_rooms": sorted(
            used.loc[used["split"].eq("train") & used["kategori"].eq("kelas"), "ruang"]
            .unique()
            .tolist()
        ),
        "split_counts": used["split"].value_counts().to_dict(),
        "feature_sets": sets,
        "seed": 42,
        "sklearn": sklearn.__version__,
        "missing_exif_rows_used": int(used[EXIF5].isna().any(axis=1).sum()),
        "selected_by_cv": {
            "feature_set": winner_row["feature_set"],
            "model": winner_row["model"],
        },
        "selected_by_set": winner_by_set,
        "sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in {
                "metadata": DATA / "metadata.csv",
                "exif": DATA / "exif_ringkas.csv",
                "pcd_v1": Path(__file__).with_name("pcd.py"),
                "pcd_v2": Path(__file__).with_name("pcd_v2.py"),
            }.items()
        },
    }
    (OUT / "konfigurasi.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    report(results, choice_table, audit)
    print(
        results.loc[
            results["split"].eq("test"),
            [
                "feature_set",
                "model",
                "cv_f1",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "fp",
                "fn",
                "pilihan_cv_dalam_set",
            ],
        ].to_string(index=False),
        flush=True,
    )
    print("Pilihan CV:", audit["selected_by_cv"], flush=True)
    return results


def report(results, choices, audit):
    test = results.loc[results["split"].eq("test")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric in zip(axes, ["accuracy", "f1"]):
        test.pivot(index="feature_set", columns="model", values=metric).plot.bar(
            ax=ax, ylim=(0, 1.05), rot=20
        )
        ax.set_title(f"{metric} pada 130 foto test (eksploratif)")
        ax.set_xlabel("Kelompok fitur")
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "perbandingan_fitur.png", dpi=150)
    plt.close(fig)
    validation = results.loc[
        results["split"].eq("val"), ["feature_set", "model", "accuracy"]
    ]
    test = test.merge(
        validation.rename(columns={"accuracy": "accuracy_val"}),
        on=["feature_set", "model"],
        validate="one_to_one",
    )
    columns = [
        (c, c)
        for c in [
            "feature_set",
            "model",
            "cv_f1",
            "accuracy_val",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "fp",
            "fn",
        ]
    ]
    selected = audit["selected_by_cv"]
    selections = "\n".join(
        f"- {name}: {model}" for name, model in audit["selected_by_set"].items()
    )
    tulis_template(
        "exif",
        OUT / "LAPORAN_FITUR_EXIF.md",
        selected=f"{selected['feature_set']} / {selected['model']}",
        results=tabel_markdown(test, columns),
        selections=selections,
    )


if __name__ == "__main__":
    run()
