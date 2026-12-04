"""
ÉTAPE 1 — EXPLORATION DU DATASET
=================================
Section 1 : Distribution des labels (tout le dataset)
Section 2 : Filtrage mono-label
Section 3 : Vérification des fichiers images
Section 4 : Un exemple par classe
Section 5 : Plusieurs exemples par classe (variabilité intra-classe)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

CSV_PATH = Path("data/images/full_df.csv")
df = pd.read_csv(CSV_PATH)

LABEL_COLS = ['N', 'D', 'G', 'C', 'A', 'H', 'M', 'O']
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
# SECTION 1 : Distribution des labels (tout le dataset)
# ============================================================

df['n_labels'] = df[LABEL_COLS].sum(axis=1)
print("Nombre de diagnostics par image :")
for n in sorted(df['n_labels'].unique()):
    count = (df['n_labels'] == n).sum()
    pct = count / len(df) * 100
    print(f"  {int(n)} diagnostic(s) : {count} images ({pct:.1f}%)")

print("\nNombre d'images par maladie (toutes images) :")
for col in LABEL_COLS:
    count = df[col].sum()
    pct = count / len(df) * 100
    bar = "#" * int(pct)
    print(f"  {LABEL_NAMES[col]:25s} : {count:5d} ({pct:5.1f}%) {bar}")

counts = [df[col].sum() for col in LABEL_COLS]
ratio = max(counts) / min(counts)
print(f"\nRatio de déséquilibre : {max(counts)} / {min(counts)} = {ratio:.1f}x")


# ============================================================
# SECTION 2 : Filtrage mono-label
# ============================================================

df_mono = df[df['n_labels'] == 1].copy()

print(f"Avant filtrage : {len(df)} images")
print(f"Après filtrage  : {len(df_mono)} images")
print(f"Images exclues  : {len(df) - len(df_mono)}")

def get_single_label(row):
    for col in LABEL_COLS:
        if row[col] == 1:
            return col
    return None

df_mono['label'] = df_mono.apply(get_single_label, axis=1)

print(f"\nDistribution mono-label :")
counts = df_mono['label'].value_counts()
for label, count in counts.items():
    pct = count / len(df_mono) * 100
    name = LABEL_NAMES[label]
    print(f"  {name:25s} : {count:5d} ({pct:.1f}%)")

ratio = counts.max() / counts.min()
print(f"\nRatio de déséquilibre : {ratio:.1f}x")
print(f"(avant filtrage c'était 10.5x — ça a empiré !)")

df_mono.to_csv(Path("data/df_mono_label.csv"), index=False)
print(f"\nFichier sauvegardé : data/df_mono_label.csv ({len(df_mono)} lignes)")


# ============================================================
# SECTION 3 : Vérification des fichiers images
# ============================================================

df_mono = pd.read_csv(Path("data/df_mono_label.csv"))
IMAGES_DIR = Path("data/images/preprocessed_images")

print(f"Dossier images : {IMAGES_DIR}")
print(f"Dossier existe : {IMAGES_DIR.exists()}")

image_files = list(IMAGES_DIR.glob("*.jpg"))
print(f"Fichiers JPG trouvés : {len(image_files)}")
print(f"Images dans le CSV   : {df_mono['filename'].nunique()}")

csv_names = set(df_mono['filename'].values)
disk_names = set(f.name for f in image_files)

matched = csv_names & disk_names
missing = csv_names - disk_names
extra = disk_names - csv_names

print(f"\nCorrespondance :")
print(f"  Matchées  : {len(matched)}")
print(f"  Manquantes (CSV mais pas disque) : {len(missing)}")
print(f"  Extra (disque mais pas CSV)      : {len(extra)}")

if missing:
    print(f"\n  Exemples de fichiers manquants :")
    for f in list(missing)[:5]:
        print(f"    - {f}")

print(f"\nVérification de 100 images (corruption + dimensions)...")
sample = list(matched)[:100]
sizes = []
corrupted = []

for fname in sample:
    fpath = IMAGES_DIR / fname
    try:
        with Image.open(fpath) as img:
            sizes.append(img.size)
    except Exception as e:
        corrupted.append((fname, str(e)))

if sizes:
    widths, heights = zip(*sizes)
    print(f"\n  Dimensions :")
    print(f"    Largeur  — min: {min(widths)}, max: {max(widths)}, médiane: {int(np.median(widths))}")
    print(f"    Hauteur  — min: {min(heights)}, max: {max(heights)}, médiane: {int(np.median(heights))}")

    unique_sizes = set(sizes)
    if len(unique_sizes) == 1:
        w, h = list(unique_sizes)[0]
        print(f"\n  Toutes les images font {w}x{h} — parfait !")
    else:
        print(f"\n  {len(unique_sizes)} tailles différentes — il faudra redimensionner")

print(f"\n  Images corrompues : {len(corrupted)}")
if corrupted:
    for name, err in corrupted:
        print(f"    - {name} : {err}")
else:
    print("  Aucune corruption détectée !")


# ============================================================
# SECTION 4 : Un exemple par classe
# ============================================================

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle("Un exemple par classe — Dataset ODIR", fontsize=16, fontweight='bold')

for idx, label in enumerate(LABEL_COLS):
    ax = axes[idx // 4, idx % 4]

    subset = df_mono[df_mono['label'] == label]
    if len(subset) > 0:
        sample = subset.iloc[0]
        img_path = IMAGES_DIR / sample['filename']
        img = Image.open(img_path)
        ax.imshow(img)

        count = len(subset)
        name = LABEL_NAMES[label]
        ax.set_title(f"{name}\n({count} images)", fontsize=11, fontweight='bold')

    ax.axis('off')

plt.tight_layout()
plt.savefig(RESULTS_DIR / "01_exemples_par_classe.png", dpi=150)
plt.show()
print(f"Sauvegardé : results/01_exemples_par_classe.png")


# ============================================================
# SECTION 5 : Plusieurs exemples par classe (variabilité intra-classe)
# ============================================================

fig, axes = plt.subplots(8, 5, figsize=(18, 30))
fig.suptitle("5 exemples par classe — variabilité intra-classe",
             fontsize=16, fontweight='bold', y=1.0)

for row_idx, label in enumerate(LABEL_COLS):
    subset = df_mono[df_mono['label'] == label]
    samples = subset.sample(min(5, len(subset)), random_state=42)

    for col_idx in range(5):
        ax = axes[row_idx, col_idx]
        if col_idx < len(samples):
            sample = samples.iloc[col_idx]
            img_path = IMAGES_DIR / sample['filename']
            img = Image.open(img_path)
            ax.imshow(img)
        ax.axis('off')

        if col_idx == 0:
            name = LABEL_NAMES[label]
            count = len(subset)
            ax.set_title(f"{name} ({count})", fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(RESULTS_DIR / "02_variabilite_intra_classe.png", dpi=120)
plt.show()
print(f"Sauvegardé : results/02_variabilite_intra_classe.png")
