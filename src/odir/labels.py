"""Les 8 classes d'ODIR, dans l'ordre des sorties du réseau."""

CLASSES = ["N", "D", "G", "C", "A", "H", "M", "O"]

NAMES_FR = {
    "N": "Normal",
    "D": "Rétinopathie diabétique",
    "G": "Glaucome",
    "C": "Cataracte",
    "A": "DMLA",
    "H": "Rétinopathie hypertensive",
    "M": "Myopie pathologique",
    "O": "Autre anomalie",
}

# Les 7 classes « malades » : celles où un faux positif envoie à tort un patient chez le spécialiste
PATHOLOGIES = [c for c in CLASSES if c != "N"]

# Normalisation ImageNet : celle des réseaux pré-entraînés de torchvision
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_SIZE = 300
