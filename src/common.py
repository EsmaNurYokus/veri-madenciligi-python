"""Ortak yardimcilar: yollar, veri yukleme, on isleme."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # ekransiz ortamda dosyaya cizim

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

RANDOM_STATE = 42

# Pima veri setinde bu sutunlarda 0 degeri "olculmemis" anlamina gelir
ZERO_AS_MISSING = ["plas", "pres", "skin", "insu", "mass"]


def load_pima(clean: bool = True) -> pd.DataFrame:
    """Pima Indians Diabetes verisini yukler. clean=True ise 0'lari NaN yapip
    medyan ile doldurur (Bolum 3: eksik veri ile calisma)."""
    df = pd.read_csv(DATA / "pima_diabetes.csv")
    df["class"] = (df["class"] == "tested_positive").astype(int)
    if clean:
        df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
        df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].fillna(df[ZERO_AS_MISSING].median())
    return df


def save_text(name: str, text: str) -> None:
    (OUT / name).write_text(text, encoding="utf-8")
    print(f"[kaydedildi] outputs/{name}")
