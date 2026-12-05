"""Prediksi foto baru dengan model M2. Contoh: python prediksi_m2.py foto.jpg"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from fitur_m2 import FEATURE_VERSION, ekstrak_fitur, siapkan_foto


def prediksi(foto, model_path):
    bundle = joblib.load(model_path)
    if bundle["feature_version"] != FEATURE_VERSION:
        raise ValueError("Versi ekstraksi fitur tidak cocok dengan model.")
    fitur = ekstrak_fitur(siapkan_foto(foto))
    frame = pd.DataFrame([fitur])[bundle["feature_columns"]]
    target = int(bundle["model"].predict(frame)[0])
    return {
        "foto": str(foto),
        "label": "menyala" if target else "mati",
        "target": target,
    }


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1] / "hasil_m2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("foto", type=Path)
    parser.add_argument(
        "--model", type=Path, help="Model joblib tepercaya; default pilihan validasi."
    )
    args = parser.parse_args()
    chosen = args.model
    if chosen is None:
        config = json.loads((base / "konfigurasi.json").read_text(encoding="utf-8"))
        chosen = base / "models" / f"{config['model_pilihan_validasi']}.joblib"
    print(json.dumps(prediksi(args.foto, chosen), ensure_ascii=False, indent=2))
