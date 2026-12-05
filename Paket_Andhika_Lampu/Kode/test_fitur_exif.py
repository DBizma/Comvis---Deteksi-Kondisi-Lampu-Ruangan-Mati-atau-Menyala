"""Pemeriksaan fitur exposure dan isolasi seleksi dari val/test."""

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from eksperimen_fitur_exif import fitur_exif, pipeline_imputasi, select_train_only


def test_exposure_detik_log_dan_nilai_hilang():
    meta = pd.DataFrame(
        {
            "iso": [100, 200, 0],
            "exposure_s": [0.01, 0.02, -1],
            "fnum": [1.6] * 3,
            "focal35": [26] * 3,
            "bias_ev": [1] * 3,
        }
    )
    values = fitur_exif(meta)
    assert values.loc[1, "log2_iso"] - values.loc[0, "log2_iso"] == 1
    assert np.isclose(
        values.loc[1, "log2_exposure_s"] - values.loc[0, "log2_exposure_s"], 1
    )
    assert values.loc[2, ["log2_iso", "log2_exposure_s"]].isna().all()


def test_cv_tidak_memakai_label_atau_scaling_val_test():
    data = pd.DataFrame(
        [
            {
                "x": float(y),
                "target": y,
                "ruang": str(room),
                "kategori": "kelas",
                "split": "train",
            }
            for room in range(3)
            for y in [0, 0, 1, 1]
        ]
    )
    heldout = pd.DataFrame(
        [
            {
                "x": 100000.0,
                "target": -100,
                "ruang": "outside",
                "kategori": "kelas",
                "split": split,
            }
            for split in ["val", "test"]
        ]
    )
    table = pd.concat([data, heldout], ignore_index=True)
    base = pipeline_imputasi(
        Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())])
    )
    model, params, score, trials = select_train_only(
        table,
        ["x"],
        base,
        {"model__n_neighbors": [1], "scaler": [StandardScaler(), RobustScaler()]},
    )
    assert score == (1.0, 1.0)
    assert len(trials[0]["folds"]) == 3
    assert model["scaler"].n_samples_seen_ == 12
    np.testing.assert_allclose(model["scaler"].mean_, [0.5])
    np.testing.assert_allclose(model["imputer"].statistics_, [0.5])
