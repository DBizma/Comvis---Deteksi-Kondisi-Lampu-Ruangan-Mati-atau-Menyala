"""Kontrak transformer fitur gabungan dan ensemble pada data EXIF hilang."""

import numpy as np
import pandas as pd
from sklearn.base import clone

from tuning_alternatif_m2 import build_model


def sample():
    rng = np.random.default_rng(42)
    cols = [f"pcd9__f{i}" for i in range(9)] + ["log2_iso", "log2_exposure_s"]
    x = pd.DataFrame(rng.normal(size=(30, 11)), columns=cols)
    return x, np.array([0, 1] * 15), cols


def test_seleksi_fitur_dan_exif_hilang_tidak_refit_scaler():
    x, y, cols = sample()
    params = dict(
        scaler="standard",
        exif_weight=0.5,
        neighbors=3,
        weights="uniform",
        p=1,
        k_features=5,
    )
    model = clone(build_model("SelectedKNN", params, cols)).fit(x, y)
    prep = model["prepare"].named_transformers_["exif"]
    learned = prep["scaler"].mean_.copy()
    unseen = x.iloc[:2].copy()
    unseen.loc[:, ["log2_iso", "log2_exposure_s"]] = np.nan
    assert np.isfinite(model.predict_proba(unseen)).all()
    np.testing.assert_allclose(prep["scaler"].mean_, learned)
    assert model["select"].get_support().sum() == 5


def test_voting_inferensi_tanpa_exif_dan_probabilitas_valid():
    x, y, cols = sample()
    params = dict(neighbors=3, C=1.0, weight_knn=2, weight_lr=1, weight_extra=1)
    model = build_model("SoftVoting", params, cols).fit(x, y)
    unseen = x.iloc[:2].copy()
    unseen.loc[:, ["log2_iso", "log2_exposure_s"]] = np.nan
    probability = model.predict_proba(unseen)
    assert np.isfinite(probability).all()
    np.testing.assert_allclose(probability.sum(axis=1), 1.0)
