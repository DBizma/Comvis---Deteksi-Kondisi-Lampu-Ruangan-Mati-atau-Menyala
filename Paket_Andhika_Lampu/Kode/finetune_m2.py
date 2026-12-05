"""Tuning parameter dan ambang pada fitur PCD9 + ISO/shutter."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut, ParameterGrid, ParameterSampler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVC

from eksperimen_a import kandidat_model
from eksperimen_fitur_exif import select_train_only
from m2_common import BASE, cek_hash_sumber, metrik, tabel_markdown, tulis_template

SOURCE = BASE / "hasil_m2_exif"
OUT = BASE / "hasil_m2_finetune"


def identitas_params(params):
    return json.dumps(params, default=repr, sort_keys=True)


def singleton_grids(candidates):
    """Select_train_only menerima ParameterGrid, pertahankan urutan deterministik."""
    seen, grids = set(), []
    for params in candidates:
        key = identitas_params(params)
        if key not in seen:
            grids.append({k: [v] for k, v in params.items()})
            seen.add(key)
    return grids


def ruang_pencarian():
    knn_base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier()),
        ]
    )
    knn = list(
        ParameterGrid(
            {
                "scaler": [
                    StandardScaler(),
                    RobustScaler(),
                    MinMaxScaler(),
                    "passthrough",
                ],
                "model__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            }
        )
    )
    svm_base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC()),
        ]
    )
    svm = list(
        ParameterGrid(
            [
                {
                    "scaler": [StandardScaler(), RobustScaler()],
                    "model__C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
                    "model__kernel": ["rbf"],
                    "model__gamma": ["scale", 0.001, 0.01, 0.1, 1.0],
                    "model__class_weight": [None, "balanced"],
                },
                {
                    "scaler": [StandardScaler(), RobustScaler()],
                    "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
                    "model__kernel": ["linear"],
                    "model__class_weight": [None, "balanced"],
                },
            ]
        )
    )
    forest_base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=2),
            ),
        ]
    )
    forest = list(ParameterGrid(kandidat_model()["RandomForest"][1]))
    forest += list(
        ParameterSampler(
            {
                "model__max_depth": [2, 3, 4, 6, 10, None],
                "model__min_samples_leaf": [1, 2, 3, 5, 8],
                "model__min_samples_split": [2, 5, 10],
                "model__max_features": ["sqrt", 0.5, 1.0],
                "model__class_weight": [None, "balanced", "balanced_subsample"],
            },
            n_iter=64,
            random_state=42,
        )
    )
    return {
        "KNN": (knn_base, singleton_grids(knn)),
        "SVM": (svm_base, singleton_grids(svm)),
        "RandomForest": (forest_base, singleton_grids(forest)),
    }


def decision_scores(model, x):
    return (
        model.decision_function(x)
        if hasattr(model, "decision_function")
        else model.predict_proba(x)[:, 1]
    )


def labels_at(scores, threshold):
    # Positif bila skor > ambang; varian default memakai predict() asli sklearn.
    return (np.asarray(scores) > threshold).astype(int)


def pilih_ambang_oof(model, used, columns, thresholds, default):
    data = used.loc[used["split"].eq("train") & used["kategori"].eq("kelas")]
    x, y, groups = data[columns], data["target"], data["ruang"]
    folds = []
    for fit_idx, score_idx in LeaveOneGroupOut().split(x, y, groups):
        fitted = clone(model).fit(x.iloc[fit_idx], y.iloc[fit_idx])
        scores = decision_scores(fitted, x.iloc[score_idx])
        folds.append((y.iloc[score_idx], scores))
    rows = []
    for t in thresholds:
        metrics = [metrik(y_true, labels_at(scores, t)) for y_true, scores in folds]
        rows.append(
            {
                "threshold": float(t),
                "cv_f1": float(np.mean([r["f1"] for r in metrics])),
                "cv_accuracy": float(np.mean([r["accuracy"] for r in metrics])),
            }
        )
    winner = max(
        rows,
        key=lambda r: (r["cv_f1"], r["cv_accuracy"], -abs(r["threshold"] - default)),
    )
    return winner, rows


def run():
    audit = json.loads((SOURCE / "konfigurasi.json").read_text())
    cek_hash_sumber(audit["sha256"])
    table = pd.read_csv(SOURCE / "fitur_pcd_exif.csv", dtype={"ruang": str})
    used = table.loc[table["dipakai"]].copy()
    columns = audit["feature_sets"]["PCD9_EXIF2"]
    OUT.mkdir(exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    choices, models, trial_rows, threshold_rows = [], {}, [], []
    grids = ruang_pencarian()
    for name, (base, grid) in grids.items():
        print(f"Tuning {name}: {len(grid)} parameter x 3 ruang...", flush=True)
        model, params, key, trials = select_train_only(used, columns, base, grid)
        trial_rows.extend([{"model": name, **trial} for trial in trials])
        default = 0.0 if name == "SVM" else 0.5
        thresholds = (
            [-0.5, -0.25, 0.0, 0.25, 0.5]
            if name == "SVM"
            else [0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
        )
        winner, rows = pilih_ambang_oof(model, used, columns, thresholds, default)
        threshold_rows.extend([{"model": name, **r} for r in rows])
        # Default menggunakan predict(), bukan asumsi arah tie sklearn.
        for variant, threshold, cv_key in [
            ("parameter", None, key),
            (
                "parameter_ambang",
                winner["threshold"],
                (winner["cv_f1"], winner["cv_accuracy"]),
            ),
        ]:
            run_id = f"{name}_{variant}"
            choices.append(
                {
                    "run_id": run_id,
                    "model": name,
                    "variant": variant,
                    "threshold": threshold,
                    "cv_f1": cv_key[0],
                    "cv_accuracy": cv_key[1],
                    "params": identitas_params(params),
                }
            )
            models[run_id] = {
                "model": model,
                "feature_columns": columns,
                "feature_set": "PCD9_EXIF2",
                "threshold": threshold,
                "params": identitas_params(params),
            }
            joblib.dump(models[run_id], OUT / "models" / f"{run_id}.joblib")
        print(
            f"{name}: F1 CV parameter {key[0]:.4f}, dengan ambang {winner['cv_f1']:.4f}",
            flush=True,
        )
    # Kunci pilihan sebelum seluruh evaluasi val/test di bawah.
    selected = max(choices, key=lambda r: (r["cv_f1"], r["cv_accuracy"]))["run_id"]
    pd.DataFrame(choices).to_csv(OUT / "pilihan_parameter.csv", index=False)
    (OUT / "pencarian_parameter.json").write_text(
        json.dumps(trial_rows, indent=2, default=repr)
    )
    pd.DataFrame(threshold_rows).to_csv(OUT / "pencarian_ambang.csv", index=False)
    results, predictions = [], []
    for choice in choices:
        bundle = models[choice["run_id"]]
        for split in ["train", "val", "test"]:
            data = used.loc[used["split"].eq(split)]
            pred = predict_bundle(bundle, data[columns])
            results.append(
                {
                    **choice,
                    "split": split,
                    "selected": choice["run_id"] == selected,
                    **metrik(data["target"], pred),
                }
            )
            if split == "test":
                p = data[
                    ["file", "target", "label", "ruang", "tirai", "waktu", "kategori"]
                ].copy()
                p["run_id"], p["pred_target"] = choice["run_id"], pred
                p["salah"] = p["target"].ne(p["pred_target"])
                predictions.append(p)
    results = pd.DataFrame(results)
    results.to_csv(OUT / "perbandingan.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        OUT / "prediksi_test.csv", index=False
    )
    config = {
        "feature_set": "PCD9_EXIF2",
        "features": columns,
        "seed": 42,
        "source_sha256": audit["sha256"],
        "feature_table_sha256": hashlib.sha256(
            (SOURCE / "fitur_pcd_exif.csv").read_bytes()
        ).hexdigest(),
        "selection": "Mean F1 LORO 200 foto kelas train tiga ruang, lalu mean accuracy, lalu urutan kandidat. Ambang dituning dari OOF train saja sesudah parameter. Refit 240 train; val/test tidak dipakai memilih.",
        "candidate_counts": {n: len(g) for n, (_, g) in grids.items()},
        "selected": selected,
    }
    (OUT / "konfigurasi.json").write_text(json.dumps(config, indent=2))
    report(results, config)
    print(
        results.loc[
            results["split"].eq("test"),
            [
                "run_id",
                "cv_f1",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "fp",
                "fn",
                "selected",
            ],
        ].to_string(index=False),
        flush=True,
    )
    print("Pilihan CV:", selected, flush=True)


def predict_bundle(bundle, x):
    if bundle["threshold"] is None:
        return bundle["model"].predict(x)
    return labels_at(decision_scores(bundle["model"], x), bundle["threshold"])


def report(results, config):
    baseline = pd.read_csv(SOURCE / "perbandingan.csv")
    baseline = baseline.loc[
        baseline["feature_set"].eq("PCD9_EXIF2") & baseline["split"].eq("test")
    ]
    test = results.loc[results["split"].eq("test")]
    chosen = test.loc[test["selected"]].iloc[0]
    previous = baseline.loc[baseline["model"].eq("KNN")].iloc[0]
    old = pd.read_csv(SOURCE / "prediksi_test.csv")
    old = old.loc[
        old["feature_set"].eq("PCD9_EXIF2") & old["model"].eq("KNN")
    ].set_index("file")
    new = pd.read_csv(OUT / "prediksi_test.csv")
    new = (
        new.loc[new["run_id"].eq(config["selected"])]
        .set_index("file")
        .reindex(old.index)
    )
    fixed = int((old["salah"] & ~new["salah"]).sum())
    broken = int((~old["salah"] & new["salah"]).sum())
    comparison = (
        f"KNN sebelumnya: accuracy {previous['accuracy']:.4f}, F1 {previous['f1']:.4f}. "
        f"Pilihan tuning: accuracy {chosen['accuracy']:.4f}, F1 {chosen['f1']:.4f}. "
        f"Tuning memperbaiki {fixed} foto dan membuat {broken} kesalahan baru."
    )
    parameters = "\n".join(
        f"- {r['run_id']}: threshold={r['threshold']}; {r['params']}"
        for r in test.to_dict("records")
    )
    tulis_template(
        "finetune",
        OUT / "LAPORAN_FINETUNING.md",
        candidate_counts=config["candidate_counts"],
        selected=config["selected"],
        baseline=tabel_markdown(
            baseline, [(c, c) for c in ["model", "accuracy", "f1", "fp", "fn"]]
        ),
        results=tabel_markdown(
            test,
            [
                (c, c)
                for c in [
                    "run_id",
                    "cv_f1",
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "fp",
                    "fn",
                ]
            ],
        ),
        parameters=parameters,
        comparison=comparison,
    )


if __name__ == "__main__":
    run()
