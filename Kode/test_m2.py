"""Pemeriksaan kontrak fitur, isolasi scaling, dan prediksi model tersimpan."""

import tempfile
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest
from prediksi_m2 import prediksi
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eksperimen_a import pilih_parameter
from fitur_m2 import FEATURE_COLUMNS, FEATURE_VERSION, ekstrak_fitur
from pcd import hitung_fitur_pcd


def test_fitur_sesuai_m1_dan_mask_kosong():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    empty = ekstrak_fitur(image)
    assert all(value == 0 for value in empty.values())
    image[4:15, 30:80] = 255
    actual, reference = ekstrak_fitur(image), hitung_fitur_pcd(image)
    for key in reference:
        assert actual[key] == pytest.approx(reference[key])
    assert all(np.isfinite(list(actual.values())))
    assert actual["rasio_lampu_plafon"] > 0


def test_cahaya_di_bawah_roi_tidak_jadi_fitur():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    expected = ekstrak_fitur(image)
    image[60:90, 10:190] = 255
    assert ekstrak_fitur(image) == expected


def test_scaler_hanya_fit_train_dan_roundtrip_inferensi():
    train = pd.DataFrame(np.zeros((4, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    train.loc[2:, :] = 1
    train["target"] = [0, 0, 1, 1]
    val = pd.DataFrame(
        np.full((2, len(FEATURE_COLUMNS)), 100.0), columns=FEATURE_COLUMNS
    )
    val["target"] = [0, 1]
    base = Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())])
    model, _, trials = pilih_parameter(base, {"model__n_neighbors": [1, 3]}, train, val)
    np.testing.assert_allclose(model["scaler"].mean_, 0.5)
    assert len(trials) == 2
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        photo = path / "black.png"
        cv2.imwrite(str(photo), np.zeros((100, 200, 3), dtype=np.uint8))
        saved = path / "model.joblib"
        joblib.dump(
            {
                "model": model,
                "feature_columns": FEATURE_COLUMNS,
                "feature_version": FEATURE_VERSION,
            },
            saved,
        )
        assert prediksi(photo, saved)["label"] == "mati"


def test_input_tidak_valid_ditolak():
    with pytest.raises(ValueError):
        ekstrak_fitur(None)
