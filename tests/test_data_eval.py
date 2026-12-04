from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from odir.evaluate import false_positives, threshold_for_recall, tune_thresholds
from odir.labels import CLASSES, IMG_SIZE, MEAN, STD
from odir.preprocess import preprocess

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits.csv"
IMAGES = ROOT / "data" / "images" / "preprocessed_images"


@pytest.mark.skipif(not SPLITS.exists(), reason="lancer d'abord python -m odir.split")
def test_splits_have_per_eye_labels_and_no_patient_leak():
    df = pd.read_csv(SPLITS)
    assert len(df) == 6392
    # Patient 0 : cataracte à gauche, œil droit normal. L'ancienne préparation notait « C ».
    assert df.set_index("filename").loc["0_right.jpg", "label"] == "N"
    assert df.set_index("filename").loc["0_left.jpg", "label"] == "C"
    patients = df.groupby("split")["patient_id"].apply(set)
    assert not patients["train"] & patients["test"]
    assert not patients["train"] & patients["val"]
    assert not patients["val"] & patients["test"]
    assert set(df["label"]) == set(CLASSES)


def test_preprocess_shape_and_normalisation():
    img = Image.new("RGB", (512, 512), (255, 0, 128))
    x = preprocess(img)
    assert x.shape == (1, 3, IMG_SIZE, IMG_SIZE) and x.dtype == np.float32
    expected = [(1 - MEAN[0]) / STD[0], (0 - MEAN[1]) / STD[1], (128 / 255 - MEAN[2]) / STD[2]]
    assert np.allclose(x[0, :, 10, 10], expected, atol=1e-5)


@pytest.mark.skipif(not IMAGES.exists(), reason="images absentes")
def test_preprocess_matches_torchvision_training_transform():
    tv = pytest.importorskip("torchvision.transforms.v2")
    torch = pytest.importorskip("torch")
    img = Image.open(next(IMAGES.glob("*.jpg"))).convert("RGB")
    # Ce que fait le notebook Colab : PIL bilinéaire, puis normalisation sur le tenseur
    pixels = np.array(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
    t = torch.from_numpy(pixels).permute(2, 0, 1).float().div(255)
    ref = tv.Normalize(MEAN, STD)(t).numpy()
    assert np.allclose(preprocess(img)[0], ref, atol=1e-5)


def test_threshold_for_recall_keeps_the_requested_recall():
    scores = np.array([0.9, 0.8, 0.7, 0.2])
    assert threshold_for_recall(scores, 0.5) == 0.8      # 2 positifs sur 4
    assert threshold_for_recall(scores, 0.51) == 0.7     # il en faut 3
    assert threshold_for_recall(scores, 1.0) == 0.2
    assert threshold_for_recall(scores, 0.0) == 1.0      # l'argmax ne détectait personne


def test_tuned_thresholds_keep_val_recall_and_never_add_false_positives_on_val():
    rng = np.random.default_rng(0)
    n = 3000
    y = rng.integers(0, len(CLASSES), n)
    logits = rng.normal(size=(n, len(CLASSES)))
    logits[np.arange(n), y] += 1.5
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    fp = false_positives(y, p, tune_thresholds(y, p))
    for r in fp["per_pathology"].values():
        assert r["tp_after"] >= r["tp_before"]           # au moins autant de malades détectés
    assert fp["total"]["fp_after"] <= fp["total"]["fp_before"]
