"""Pemeriksaan pemilihan ambang OOF dan pemakaian ambang saat inferensi."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from finetune_m2 import pilih_ambang_oof, predict_bundle


def test_ambang_hanya_memakai_kelas_train_dan_tie_dekat_default():
    data = pd.DataFrame(
        [
            {
                "x": y,
                "target": y,
                "ruang": str(r),
                "kategori": "kelas",
                "split": "train",
            }
            for r in range(3)
            for y in [0, 0, 1, 1]
        ]
    )
    poison = pd.DataFrame(
        [
            {
                "x": 10000,
                "target": -100,
                "ruang": "outside",
                "kategori": "kelas",
                "split": s,
            }
            for s in ["val", "test"]
        ]
    )
    model = Pipeline(
        [("imputer", SimpleImputer()), ("model", KNeighborsClassifier(n_neighbors=1))]
    )
    winner, rows = pilih_ambang_oof(
        model, pd.concat([data, poison]), ["x"], [0.4, 0.5, 0.6], 0.5
    )
    assert winner["threshold"] == 0.5
    assert winner["cv_f1"] == 1
    assert len(rows) == 3


def test_bundle_memakai_ambang_tersimpan():
    x = pd.DataFrame({"x": [0, 1]})
    model = KNeighborsClassifier(n_neighbors=1).fit(x, [0, 1])
    np.testing.assert_array_equal(
        predict_bundle({"model": model, "threshold": None}, x), [0, 1]
    )
    np.testing.assert_array_equal(
        predict_bundle({"model": model, "threshold": 1.0}, x), [0, 0]
    )
