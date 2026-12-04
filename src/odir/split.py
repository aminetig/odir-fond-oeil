"""Étiquettes par œil et découpage train / validation / test par patient.

Deux défauts de l'ancienne préparation (notebooks/etape1 et etape2) sont corrigés ici.

1. Les colonnes N, D, G... de full_df.csv décrivent le PATIENT, pas l'image. Le patient 0 a une
   cataracte à l'œil gauche, mais sa photo de l'œil droit, normale, héritait de l'étiquette
   « cataracte ». Sur les 5 391 images gardées par l'étape 1, 724 (13,4 %) étaient ainsi mal
   étiquetées, dont 205 yeux normaux notés « rétinopathie diabétique ». On utilise désormais la
   colonne `labels`, qui vient du diagnostic de chaque œil, et on garde les 6 392 images.

2. Les deux yeux d'un même patient se ressemblent beaucoup (même rétine, même appareil, même
   éclairage). Avec un tirage image par image, l'œil gauche pouvait être en entraînement et
   l'œil droit en test : le score de test était alors optimiste. Ici, chaque patient est
   entièrement dans un seul des trois jeux.

Lancer depuis la racine du projet : python -m odir.split
"""

import ast
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .labels import CLASSES

ROOT = Path(__file__).resolve().parents[2]
FULL_CSV = ROOT / "data" / "images" / "full_df.csv"
OUT_CSV = ROOT / "data" / "splits.csv"
SEED = 42


def load_labels(path: Path = FULL_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    labels = df["labels"].map(ast.literal_eval)
    assert labels.map(len).eq(1).all(), "une image a plusieurs étiquettes"
    out = pd.DataFrame({
        "filename": df["filename"],
        "patient_id": df["ID"],
        "label": labels.str[0],
    })
    assert out["label"].isin(CLASSES).all()
    return out


def make_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Environ 70 / 15 / 15, stratifié par classe et groupé par patient."""
    df = df.copy()
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    df["fold"] = -1
    for i, (_, idx) in enumerate(folds.split(df, df["label"], groups=df["patient_id"])):
        df.loc[df.index[idx], "fold"] = i
    df["split"] = "train"
    df.loc[df["fold"] == 0, "split"] = "test"
    df.loc[df["fold"] == 1, "split"] = "val"
    return df.drop(columns="fold")


def main() -> None:
    df = make_splits(load_labels())
    by_split = df.groupby("split")["patient_id"].apply(set)
    assert not (by_split["train"] & by_split["test"]), "un patient est à la fois en train et test"
    assert not (by_split["train"] & by_split["val"])
    assert not (by_split["val"] & by_split["test"])

    df.to_csv(OUT_CSV, index=False)
    table = pd.crosstab(df["label"], df["split"]).reindex(CLASSES)[["train", "val", "test"]]
    print(table, "\n")
    print(df["split"].value_counts(normalize=True).round(3).to_dict())

    summary = {
        "images": len(df),
        "patients": int(df["patient_id"].nunique()),
        "per_split": df["split"].value_counts().to_dict(),
        "per_class_and_split": {c: table.loc[c].to_dict() for c in CLASSES},
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "data_summary.json").write_text(json.dumps(summary, indent=2),
                                                         encoding="utf-8")
    print(f"\nÉcrit : {OUT_CSV}")


if __name__ == "__main__":
    main()
