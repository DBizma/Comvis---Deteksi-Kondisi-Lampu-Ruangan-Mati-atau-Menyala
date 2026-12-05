"""Pencarian TPE untuk pembobotan fitur, seleksi fitur, dan ensemble."""

import argparse
import hashlib
import json

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from m2_common import BASE, cek_hash_sumber, metrik, tabel_markdown, tulis_template
from m2_common import skor_antar_ruang as fold_scores

SOURCE = BASE / "hasil_m2_exif"
OUT = BASE / "hasil_m2_alternatif"
METHODS = ["WeightedKNN", "SelectedKNN", "HistBoost", "ExtraTrees", "SoftVoting"]
SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}


def numeric_preprocessor(scaler):
    return Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", SCALERS[scaler]())]
    )


def build_model(method, params, columns):
    """Konstruksi deterministik dari parameter JSON, termasuk untuk muat ulang."""
    if method in ["WeightedKNN", "SelectedKNN"]:
        visual = [c for c in columns if c.startswith("pcd9__")]
        exposure = [c for c in columns if c.startswith("log2_")]
        prep = ColumnTransformer(
            [
                ("visual", numeric_preprocessor(params["scaler"]), visual),
                ("exif", numeric_preprocessor(params["scaler"]), exposure),
            ],
            transformer_weights={"visual": 1.0, "exif": params["exif_weight"]},
        )
        steps = [("prepare", prep)]
        if method == "SelectedKNN":
            steps.append(("select", SelectKBest(f_classif, k=params["k_features"])))
        steps.append(
            (
                "model",
                KNeighborsClassifier(
                    n_neighbors=params["neighbors"],
                    weights=params["weights"],
                    p=params["p"],
                ),
            )
        )
        return Pipeline(steps)
    if method == "HistBoost":
        model = HistGradientBoostingClassifier(
            learning_rate=params["learning_rate"],
            max_iter=params["iterations"],
            max_leaf_nodes=params["leaf_nodes"],
            min_samples_leaf=params["min_leaf"],
            l2_regularization=params["l2"],
            early_stopping=False,
            random_state=42,
        )
        return Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("model", model)]
        )
    if method == "ExtraTrees":
        model = ExtraTreesClassifier(
            n_estimators=200,
            max_depth=params["depth"],
            min_samples_leaf=params["min_leaf"],
            max_features=params["max_features"],
            class_weight=params["class_weight"],
            n_jobs=2,
            random_state=42,
        )
        return Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("model", model)]
        )
    if method == "SoftVoting":
        # Estimator dasar dan bobot dipilih di fold train saja; tidak stacking
        # pada prediksi in-sample, tidak memakai kalibrasi dari test.
        knn = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    KNeighborsClassifier(
                        n_neighbors=params["neighbors"], weights="uniform", p=1
                    ),
                ),
            ]
        )
        lr = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(C=params["C"], max_iter=1500, random_state=42),
                ),
            ]
        )
        extra = ExtraTreesClassifier(
            n_estimators=100, max_depth=6, min_samples_leaf=3, n_jobs=2, random_state=42
        )
        vote = VotingClassifier(
            [("knn", knn), ("lr", lr), ("extra", extra)],
            voting="soft",
            weights=[params["weight_knn"], params["weight_lr"], params["weight_extra"]],
        )
        return Pipeline(
            [("imputer", SimpleImputer(strategy="median")), ("model", vote)]
        )
    raise ValueError(f"Metode tidak dikenal: {method}")


def suggest(trial, method):
    if method in ["WeightedKNN", "SelectedKNN"]:
        params = dict(
            scaler=trial.suggest_categorical("scaler", list(SCALERS)),
            exif_weight=trial.suggest_float("exif_weight", 0.05, 4.0, log=True),
            neighbors=trial.suggest_int("neighbors", 1, 31, step=2),
            weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
            p=trial.suggest_categorical("p", [1, 2]),
        )
        if method == "SelectedKNN":
            params["k_features"] = trial.suggest_int("k_features", 3, 11)
        return params
    if method == "HistBoost":
        return dict(
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            iterations=trial.suggest_int("iterations", 50, 250, step=50),
            leaf_nodes=trial.suggest_int("leaf_nodes", 3, 15),
            min_leaf=trial.suggest_int("min_leaf", 5, 30),
            l2=trial.suggest_float("l2", 1e-4, 10, log=True),
        )
    if method == "ExtraTrees":
        return dict(
            depth=trial.suggest_categorical("depth", [3, 5, 8, None]),
            min_leaf=trial.suggest_int("min_leaf", 1, 10),
            max_features=trial.suggest_float("max_features", 0.3, 1.0),
            class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
        )
    return dict(
        neighbors=trial.suggest_int("neighbors", 3, 25, step=2),
        C=trial.suggest_float("C", 0.01, 100, log=True),
        weight_knn=trial.suggest_float("weight_knn", 0.2, 5, log=True),
        weight_lr=trial.suggest_float("weight_lr", 0.2, 5, log=True),
        weight_extra=trial.suggest_float("weight_extra", 0.2, 5, log=True),
    )


def optimize_method(method, selection, columns, trials):
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    # Dua pembanding terencana, bukan dipilih setelah melihat test putaran ini.
    if method in ["WeightedKNN", "SelectedKNN"]:
        for scaler, neighbors in [("standard", 15), ("robust", 7)]:
            params = dict(
                scaler=scaler,
                neighbors=neighbors,
                weights="uniform",
                p=1,
                exif_weight=1.0,
            )
            if method == "SelectedKNN":
                params["k_features"] = 11
            study.enqueue_trial(params)

    def objective(trial):
        params = suggest(trial, method)
        scores = fold_scores(build_model(method, params, columns), selection, columns)
        mean_f1 = float(np.mean([s["f1"] for s in scores]))
        mean_accuracy = float(np.mean([s["accuracy"] for s in scores]))
        trial.set_user_attr("cv_accuracy", mean_accuracy)
        trial.set_user_attr("folds", scores)
        if (trial.number + 1) % 10 == 0:
            print(f"{method}: {trial.number + 1}/{trials} percobaan", flush=True)
        return mean_f1

    study.optimize(objective, n_trials=trials, n_jobs=1)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    winner = max(
        completed, key=lambda t: (t.value, t.user_attrs["cv_accuracy"], -t.number)
    )
    return winner, study


def run(n_trials=40):
    config = json.loads((SOURCE / "konfigurasi.json").read_text())
    previous = json.loads((BASE / "hasil_m2_finetune/konfigurasi.json").read_text())
    cek_hash_sumber(config["sha256"])
    if (
        hashlib.sha256((SOURCE / "fitur_pcd_exif.csv").read_bytes()).hexdigest()
        != previous["feature_table_sha256"]
    ):
        raise ValueError("Tabel fitur tidak sama dengan putaran sebelumnya.")
    table = pd.read_csv(SOURCE / "fitur_pcd_exif.csv", dtype={"ruang": str})
    used = table.loc[table["dipakai"]].copy()
    selection = used.loc[
        used["split"].eq("train") & used["kategori"].eq("kelas")
    ].copy()
    columns = config["feature_sets"]["PCD9_EXIF2"]
    OUT.mkdir(exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    choices, models, trials_all = [], {}, []
    for method in METHODS:
        print(f"Optuna TPE {method}: {n_trials} percobaan x 3 ruang", flush=True)
        winner, study = optimize_method(method, selection, columns, n_trials)
        row = {
            "method": method,
            "cv_f1": winner.value,
            "cv_accuracy": winner.user_attrs["cv_accuracy"],
            "params": winner.params,
            "trial": winner.number,
        }
        choices.append(row)
        for t in study.trials:
            trials_all.append(
                {
                    "method": method,
                    "number": t.number,
                    "state": t.state.name,
                    "cv_f1": t.value,
                    "params": t.params,
                    **t.user_attrs,
                }
            )
        model = build_model(method, winner.params, columns)
        train = used.loc[used["split"].eq("train")]
        model.fit(train[columns], train["target"])
        models[method] = model
        joblib.dump(
            {
                "model": model,
                "feature_columns": columns,
                "method": method,
                "params": winner.params,
            },
            OUT / "models" / f"{method}.joblib",
        )
        print(f"{method}: F1 LORO terpilih {winner.value:.4f}", flush=True)
    # Kunci pilihan sebelum pemakaian test.
    selected = max(choices, key=lambda r: (r["cv_f1"], r["cv_accuracy"]))["method"]
    rows, predictions = [], []
    for choice in choices:
        method = choice["method"]
        for split in ["train", "val", "test"]:
            data = used.loc[used["split"].eq(split)]
            pred = models[method].predict(data[columns])
            rows.append(
                {
                    "method": method,
                    "split": split,
                    "cv_f1": choice["cv_f1"],
                    "cv_accuracy": choice["cv_accuracy"],
                    "selected": method == selected,
                    **metrik(data["target"], pred),
                }
            )
            if split == "test":
                p = data[
                    ["file", "target", "label", "ruang", "tirai", "waktu", "kategori"]
                ].copy()
                p["method"], p["pred_target"] = method, pred
                p["salah"] = p["target"].ne(p["pred_target"])
                predictions.append(p)
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "perbandingan.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        OUT / "prediksi_test.csv", index=False
    )
    pd.DataFrame(
        [{**c, "params": json.dumps(c["params"], sort_keys=True)} for c in choices]
    ).to_csv(OUT / "pilihan_parameter.csv", index=False)
    (OUT / "riwayat_optuna.json").write_text(
        json.dumps(trials_all, indent=2), encoding="utf-8"
    )
    audit = {
        "selected": selected,
        "optuna": optuna.__version__,
        "sampler": "TPESampler(seed=42), sequential",
        "trials_per_method": n_trials,
        "total_trials": len(trials_all),
        "columns": columns,
        "source_sha256": config["sha256"],
        "feature_table_sha256": previous["feature_table_sha256"],
        "protocol": "Mean F1 LORO 200 foto kelas train (3 ruang), lalu mean accuracy. Refit 240 train. Val/test hanya evaluasi.",
        "selection_warning": "Kombinasi fitur dan ruang pencarian dikembangkan setelah melihat test putaran sebelumnya; hasil tetap eksploratif.",
    }
    (OUT / "konfigurasi.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    write_report(results, choices, audit)
    print(results.loc[results["split"].eq("test")].to_string(index=False), flush=True)
    print("Pilihan CV:", selected, flush=True)


def write_report(results, choices, audit):
    parameters = "\n".join(
        f"- {r['method']}: {json.dumps(r['params'], sort_keys=True)}" for r in choices
    )
    features = []
    for method in ["WeightedKNN", "SelectedKNN"]:
        bundle = joblib.load(OUT / "models" / f"{method}.joblib")
        names = list(bundle["model"]["prepare"].get_feature_names_out())
        if method == "SelectedKNN":
            support = bundle["model"]["select"].get_support()
            names = [name for name, keep in zip(names, support) if keep]
        features.append(f"- {method}: {', '.join(names)}")
    test = results.loc[results["split"].eq("test")]
    tulis_template(
        "alternatif",
        OUT / "LAPORAN_ALTERNATIF.md",
        version=audit["optuna"],
        trials=audit["total_trials"],
        selected=audit["selected"],
        parameters=parameters,
        results=tabel_markdown(
            test,
            [
                (c, c)
                for c in [
                    "method",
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
        features="\n".join(features),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=40)
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("--trials minimal 2")
    run(args.trials)
