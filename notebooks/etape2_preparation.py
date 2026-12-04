"""
ÉTAPE 2 — PRÉPARATION DES DONNÉES
===================================
Section 1 : Comprendre ce qu'est une image pour l'ordinateur
Section 2 : Charger et redimensionner toutes les images
Section 3 : Encoder les labels
Section 4 : Split train / validation / test
Section 5 : Calculer les class weights
Section 6 : Sauvegarder tout
"""

import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image

df_mono = pd.read_csv(Path("data/df_mono_label.csv"))
IMAGES_DIR = Path("data/images/preprocessed_images")

LABEL_NAMES = {
    'N': 'Normal',
    'D': 'Diabetic Retinopathy',
    'G': 'Glaucoma',
    'C': 'Cataract',
    'A': 'AMD',
    'H': 'Hypertension',
    'M': 'Pathological Myopia',
    'O': 'Other'
}


# ============================================================
# SECTION 1 : Comprendre ce qu'est une image pour l'ordinateur
# ============================================================

sample_filename = df_mono['filename'].iloc[0]
img_path = IMAGES_DIR / sample_filename

print(f"Image choisie : {sample_filename}")

img_pil = Image.open(img_path)
print(f"Type PIL       : {type(img_pil)}")
print(f"Taille PIL     : {img_pil.size}")      # (largeur, hauteur)
print(f"Mode           : {img_pil.mode}")       # RGB = 3 canaux couleur

# --- Convertir en tableau NumPy ---
# C'est LA transformation clé : image → nombres
img_array = np.array(img_pil)

print(f"\nType NumPy     : {type(img_array)}")
print(f"Shape          : {img_array.shape}")    # (hauteur, largeur, canaux)
print(f"Type données   : {img_array.dtype}")    # uint8 = entiers 0-255
print(f"Valeur min     : {img_array.min()}")
print(f"Valeur max     : {img_array.max()}")

# --- Voir les valeurs réelles d'un pixel ---
# Prenons le pixel au centre de l'image
h, w = img_array.shape[0] // 2, img_array.shape[1] // 2
pixel = img_array[h, w]
print(f"\nPixel au centre ({h}, {w}) :")
print(f"  Rouge : {pixel[0]}")
print(f"  Vert  : {pixel[1]}")
print(f"  Bleu  : {pixel[2]}")
print(f"  → Ce pixel est une combinaison de ces 3 couleurs")

# --- Pourquoi normaliser ? ---
# Les valeurs vont de 0 à 255 (entiers)
# Le réseau préfère des valeurs entre 0.0 et 1.0 (flottants)
# C'est exactement comme ton MinMaxScaler en LSTM !
img_normalized = img_array.astype(np.float32) / 255.0

print(f"\nAprès normalisation (/ 255) :")
print(f"  Type    : {img_normalized.dtype}")
print(f"  Min     : {img_normalized.min():.3f}")
print(f"  Max     : {img_normalized.max():.3f}")
print(f"  Pixel centre : R={img_normalized[h,w,0]:.3f}, "
      f"G={img_normalized[h,w,1]:.3f}, B={img_normalized[h,w,2]:.3f}")

# --- Taille mémoire ---
print(f"\nTaille mémoire d'UNE image :")
print(f"  Avant normalisation : {img_array.nbytes / 1024:.1f} Ko")
print(f"  Après normalisation : {img_normalized.nbytes / 1024:.1f} Ko")
print(f"  (float32 = 4 octets par valeur, uint8 = 1 octet)")

print(f"\nTaille estimée pour les {len(df_mono)} images en 512x512 :")
one_img_mb = img_normalized.nbytes / (1024 * 1024)
total_gb = one_img_mb * len(df_mono) / 1024
print(f"  {one_img_mb:.1f} Mo × {len(df_mono)} = {total_gb:.1f} Go")
print(f"  → C'est beaucoup ! C'est pourquoi on va redimensionner à 224x224")

small_size = 224 * 224 * 3 * 4  # 4 bytes par float32
total_small_gb = small_size * len(df_mono) / (1024**3)
print(f"\n  En 224x224 : {total_small_gb:.1f} Go — beaucoup plus raisonnable")


# ============================================================
# SECTION 2 : Charger et redimensionner toutes les images
# ============================================================

import cv2
import time

IMG_SIZE = 224

print(f"\n{'=' * 55}")
print(f"CHARGEMENT DE {len(df_mono)} IMAGES")
print(f"  Source     : {IMAGES_DIR}")
print(f"  Taille src : 512×512")
print(f"  Taille dst : {IMG_SIZE}×{IMG_SIZE}")
print(f"{'=' * 55}")

images = []
labels = []
skipped = []

start_time = time.time()

for i, (_, row) in enumerate(df_mono.iterrows()):
    img_path = IMAGES_DIR / row['filename']

    # --- Charger l'image avec OpenCV ---
    # cv2.imread lit le fichier JPG et retourne un tableau NumPy
    # ATTENTION : OpenCV charge en BGR (Bleu-Vert-Rouge), pas RGB
    # C'est une bizarrerie historique d'OpenCV qu'il faut connaître
    img = cv2.imread(str(img_path))

    if img is None:
        skipped.append(row['filename'])
        continue

    # --- Convertir BGR → RGB ---
    # Sans cette conversion, le rouge et le bleu seraient inversés
    # Le réseau apprendrait des couleurs fausses
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # --- Redimensionner 512×512 → 224×224 ---
    # INTER_AREA est le meilleur algorithme pour RÉDUIRE une image
    # Il fait une moyenne des pixels, pas un simple "saut de pixels"
    # Résultat plus net et sans artefacts
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE),
                     interpolation=cv2.INTER_AREA)

    # --- Normaliser [0, 255] → [0.0, 1.0] ---
    img = img.astype(np.float32) / 255.0

    images.append(img)
    labels.append(row['label'])

    if (i + 1) % 1000 == 0:
        elapsed = time.time() - start_time
        per_img = elapsed / (i + 1) * 1000  # ms par image
        remaining = per_img * (len(df_mono) - i - 1) / 1000
        print(f"  {i+1:5d} / {len(df_mono)} "
              f"({per_img:.1f} ms/img, ~{remaining:.0f}s restantes)")

# --- Convertir les listes en tableaux NumPy ---
# np.array transforme la liste de 5391 images en UN SEUL tableau 4D
X = np.array(images)
y_labels = np.array(labels)

elapsed = time.time() - start_time

print(f"\n  Terminé en {elapsed:.1f} secondes")
print(f"  Images chargées : {len(X)}")
print(f"  Images sautées  : {len(skipped)}")

print(f"\n  X shape : {X.shape}")
print(f"    → {X.shape[0]} images")
print(f"    → {X.shape[1]}×{X.shape[2]} pixels")
print(f"    → {X.shape[3]} canaux (RGB)")
print(f"  X dtype : {X.dtype}")
print(f"  X mémoire : {X.nbytes / (1024**3):.2f} Go")

print(f"\n  y shape : {y_labels.shape}")
print(f"  y exemples : {y_labels[:5]}")


# ============================================================
# SECTION 3 : Encoder les labels
# ============================================================

from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# --- Étape 1 : Lettres → Numéros ---
# LabelEncoder transforme 'A','C','D','G','H','M','N','O' en 0,1,2,3,4,5,6,7
# (il trie par ordre alphabétique)
le = LabelEncoder()
y_encoded = le.fit_transform(y_labels)

print(f"\n{'=' * 55}")
print("ENCODAGE DES LABELS")
print(f"{'=' * 55}")

print(f"\nÉtape 1 — LabelEncoder (lettres → numéros) :")
print(f"  Avant : {y_labels[:5]}")
print(f"  Après : {y_encoded[:5]}")

print(f"\n  Correspondance :")
for num, letter in enumerate(le.classes_):
    name = LABEL_NAMES[letter]
    count = (y_encoded == num).sum()
    print(f"    {num} → {letter} → {name:25s} ({count} images)")

# --- Étape 2 : Numéros → One-hot ---
# to_categorical transforme le numéro 3 en [0,0,0,1,0,0,0,0]
NUM_CLASSES = len(le.classes_)
y_onehot = to_categorical(y_encoded, NUM_CLASSES)

print(f"\nÉtape 2 — One-hot encoding :")
print(f"  Shape avant : {y_encoded.shape}   (un numéro par image)")
print(f"  Shape après : {y_onehot.shape}  (un vecteur de {NUM_CLASSES} par image)")

print(f"\n  Exemples :")
for i in range(3):
    letter = y_labels[i]
    number = y_encoded[i]
    onehot = y_onehot[i].astype(int)
    name = LABEL_NAMES[letter]
    print(f"    '{letter}' ({name}) → {number} → {list(onehot)}")

print(f"\n  Vérification :")
print(f"    Somme de chaque vecteur = {y_onehot[0].sum():.0f} (doit être 1)")
print(f"    Nombre de classes = {NUM_CLASSES}")
print(f"    y_onehot dtype = {y_onehot.dtype}")


# ============================================================
# SECTION 4 : Split train / validation / test
# ============================================================

from sklearn.model_selection import train_test_split

print(f"\n{'=' * 55}")
print("SPLIT DES DONNÉES")
print(f"{'=' * 55}")

# --- Premier split : séparer le test (15%) ---
# On met de côté 15% des données qu'on ne touchera plus
# stratify=y_encoded garantit les mêmes proportions par classe
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y_onehot,
    test_size=0.15,
    random_state=42,       # fixer le hasard = résultats reproductibles
    stratify=y_encoded      # CRUCIAL : garder les proportions par classe
)

# --- Deuxième split : séparer val (15%) depuis les 85% restants ---
# On veut 15% du total pour la validation
# 15% du total = 17.6% des 85% restants (0.15 / 0.85 ≈ 0.176)
# Il faut recalculer y_encoded pour le sous-ensemble temp
y_temp_encoded = y_temp.argmax(axis=1)  # reconvertir one-hot → numéro

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.176,
    random_state=42,
    stratify=y_temp_encoded
)

total = len(X)
print(f"\n  Total   : {total} images (100%)")
print(f"  Train   : {len(X_train)} images ({len(X_train)/total*100:.1f}%)")
print(f"  Val     : {len(X_val)} images ({len(X_val)/total*100:.1f}%)")
print(f"  Test    : {len(X_test)} images ({len(X_test)/total*100:.1f}%)")

print(f"\n  Shapes :")
print(f"    X_train : {X_train.shape}")
print(f"    y_train : {y_train.shape}")
print(f"    X_val   : {X_val.shape}")
print(f"    y_val   : {y_val.shape}")
print(f"    X_test  : {X_test.shape}")
print(f"    y_test  : {y_test.shape}")

# --- Vérifier la stratification ---
# Chaque classe doit avoir à peu près le même % dans chaque split
print(f"\n  Vérification de la stratification :")
print(f"  {'Classe':<25s} {'Train':>6s} {'Val':>6s} {'Test':>6s}")
print(f"  {'-'*48}")

y_train_labels = y_train.argmax(axis=1)
y_val_labels = y_val.argmax(axis=1)
y_test_labels = y_test.argmax(axis=1)

for i, letter in enumerate(le.classes_):
    name = LABEL_NAMES[letter]
    pct_train = (y_train_labels == i).sum() / len(y_train_labels) * 100
    pct_val = (y_val_labels == i).sum() / len(y_val_labels) * 100
    pct_test = (y_test_labels == i).sum() / len(y_test_labels) * 100
    print(f"  {name:<25s} {pct_train:5.1f}% {pct_val:5.1f}% {pct_test:5.1f}%")

print(f"\n  → Si les % sont similaires par ligne, la stratification a marché")


# ============================================================
# SECTION 5 : Calculer les class weights
# ============================================================

from sklearn.utils.class_weight import compute_class_weight

print(f"\n{'=' * 55}")
print("CLASS WEIGHTS")
print(f"{'=' * 55}")

# On calcule les poids à partir du train set uniquement
# (pas val ni test — ils ne participent pas à l'entraînement)
y_train_integers = y_train.argmax(axis=1)

class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train_integers),
    y=y_train_integers
)

# Convertir en dictionnaire {numéro_classe: poids}
# C'est le format que Keras attend dans model.fit()
class_weights = dict(enumerate(class_weights_array))

print(f"\n  Formule : poids = total / (n_classes × count_classe)")
print(f"  → Classe rare → count petit → poids GRAND → erreur coûte cher")
print(f"  → Classe fréquente → count grand → poids PETIT → erreur coûte peu")

print(f"\n  {'Classe':<25s} {'Images':>7s} {'Poids':>7s}")
print(f"  {'-'*42}")

for i, letter in enumerate(le.classes_):
    name = LABEL_NAMES[letter]
    count = (y_train_integers == i).sum()
    weight = class_weights[i]
    print(f"  {name:<25s} {count:7d} {weight:7.2f}")

print(f"\n  Interprétation :")
max_w = max(class_weights.values())
min_w = min(class_weights.values())
print(f"    Poids le plus fort : {max_w:.2f} (classe la plus rare)")
print(f"    Poids le plus faible : {min_w:.2f} (classe la plus fréquente)")
print(f"    → Une erreur sur la classe rare coûte {max_w/min_w:.1f}× plus cher")


# ============================================================
# SECTION 6 : Sauvegarder tout
# ============================================================

import pickle

print(f"\n{'=' * 55}")
print("SAUVEGARDE")
print(f"{'=' * 55}")

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# Sauvegarder les tableaux NumPy
# np.savez_compressed compresse les données — 3 Go → beaucoup moins sur disque
print(f"\n  Sauvegarde des images et labels...")
np.savez_compressed(
    MODELS_DIR / "dataset_split.npz",
    X_train=X_train, y_train=y_train,
    X_val=X_val, y_val=y_val,
    X_test=X_test, y_test=y_test
)
file_size = (MODELS_DIR / "dataset_split.npz").stat().st_size / (1024**3)
print(f"  ✓ dataset_split.npz ({file_size:.2f} Go)")

# Sauvegarder la configuration (class weights, label encoder, etc.)
# pickle permet de sauvegarder n'importe quel objet Python
config = {
    'le': le,                      # le LabelEncoder (pour reconvertir numéros → lettres)
    'class_weights': class_weights, # les poids par classe
    'NUM_CLASSES': NUM_CLASSES,     # 8
    'IMG_SIZE': IMG_SIZE,           # 224
    'LABEL_NAMES': LABEL_NAMES     # le dictionnaire des noms
}

with open(MODELS_DIR / "config.pkl", 'wb') as f:
    pickle.dump(config, f)
print(f"  ✓ config.pkl")

# --- Vérification : recharger et comparer ---
print(f"\n  Vérification du rechargement...")
data = np.load(MODELS_DIR / "dataset_split.npz")
assert data['X_train'].shape == X_train.shape, "X_train ne correspond pas !"
assert data['y_train'].shape == y_train.shape, "y_train ne correspond pas !"
print(f"  ✓ Rechargement OK — les données sont intactes")

print(f"\n{'=' * 55}")
print("ÉTAPE 2 TERMINÉE")
print(f"{'=' * 55}")
print(f"""
  Résumé de ce qu'on a fait :
    1. Chargé {len(X)} images (512x512 → 224x224, normalisées 0-1)
    2. Encodé les labels en one-hot ({NUM_CLASSES} classes)
    3. Split stratifié : {len(X_train)} train / {len(X_val)} val / {len(X_test)} test
    4. Calculé les class weights (compensation du déséquilibre)
    5. Tout sauvegardé dans models/

  Fichiers créés :
    → models/dataset_split.npz  (images + labels)
    → models/config.pkl         (configuration)

  Prochaine étape :
    → etape3_augmentation.py (data augmentation)
""")
