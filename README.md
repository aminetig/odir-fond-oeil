# ODIR : dépistage de maladies oculaires sur fond d'œil

**Classer une photo de fond d'œil parmi 8 diagnostics (normal, rétinopathie diabétique, glaucome,
cataracte, DMLA, rétinopathie hypertensive, myopie pathologique, autre), et dire s'il faut
orienter le patient vers un ophtalmologue.** Le projet va de bout en bout :
- **Modèle :** transfer learning de ResNet50 et EfficientNet-B3 (PyTorch, GPU Colab) sur les
  6 392 fonds d'œil du dataset ODIR-5K.
- **Évaluation :** sur 481 patients jamais vus, avec des intervalles de confiance par patient.
- **Explicabilité :** cartes Grad-CAM, et un contrôle chiffré de l'endroit où le réseau regarde.
- **Service :** export ONNX, API FastAPI dans une image Docker sans PyTorch, temps de réponse
  mesuré.

> Projet de démonstration. Ce n'est pas un dispositif médical : il n'est ni validé cliniquement,
> ni marqué CE.

## Résultats

Le test porte sur **914 yeux de 481 patients**. Aucun de ces patients n'a servi à
l'entraînement ni au choix du modèle ou des seuils (voir [les pièges corrigés](#deux-pièges-corrigés-dans-les-données)).

| Mesure (test) | ResNet50, version servie | IC 95 % (bootstrap par patient) |
| --- | --- | --- |
| **AUC macro** | **0,882** | 0,860 – 0,902 |
| F1 macro | 0,550 | 0,505 – 0,590 |
| Justesse équilibrée | 0,633 | |

| Classe | AUC | F1 | Précision | Rappel | Yeux au test |
| --- | --- | --- | --- | --- | --- |
| Cataracte | 0,979 | 0,758 | 0,679 | 0,857 | 42 |
| Myopie pathologique | 0,978 | 0,771 | 0,750 | 0,794 | 34 |
| Glaucome | 0,915 | 0,407 | 0,267 | 0,854 | 41 |
| DMLA | 0,904 | 0,587 | 0,500 | 0,711 | 38 |
| Rétinopathie diabétique | 0,844 | 0,617 | 0,780 | 0,511 | 229 |
| Normal | 0,826 | 0,645 | 0,755 | 0,563 | 410 |
| Autre anomalie | 0,825 | 0,479 | 0,392 | 0,614 | 101 |
| Rétinopathie hypertensive | 0,788 | 0,133 | 0,115 | 0,158 | 19 |

![Matrice de confusion](reports/confusion_matrix.png)

Ce qu'il faut retenir :

- **Les atteintes visibles sur toute l'image sont bien reconnues** : la cataracte (image voilée)
  et la myopie pathologique (atrophie autour du nerf optique) dépassent 0,97 d'AUC.
- **La rétinopathie hypertensive reste hors de portée** : 90 images d'entraînement, 19 au test,
  et des signes (vaisseaux rétrécis) proches de ceux de la rétinopathie diabétique. Son F1 de
  0,13 est le principal frein au F1 macro.
- **La plus grosse source de fausses alertes est le glaucome** : 71 des 410 yeux normaux du test
  (17 %) sont classés « glaucome ». Le poids de la classe à l'entraînement (rare, donc pénalisée
  plus fort) pousse le modèle à la signaler largement : il en trouve 85 %, avec une précision de 27 %.
- **Choix du modèle sur la validation seulement.** ResNet50 a la meilleure AUC de validation
  (0,900 contre 0,893) et a été retenu. Sur le test, EfficientNet-B3 a un meilleur F1 (0,587
  contre 0,550) : l'écart entre les deux reste dans les intervalles de confiance.

| Modèle | AUC macro val | F1 macro val | AUC macro test | F1 macro test | Entraînement (T4) |
| --- | --- | --- | --- | --- | --- |
| ResNet50 | 0,900 | 0,577 | 0,882 | 0,550 | 12 min |
| EfficientNet-B3 | 0,893 | 0,603 | 0,869 | 0,587 | 14 min |

### L'optimisation des seuils : un résultat négatif

L'idée : au lieu d'annoncer la classe la plus probable, régler pour chaque pathologie un seuil
de probabilité qui détecte autant de malades avec moins de fausses alertes. Les seuils sont
choisis sur la validation (le plus haut seuil qui garde le rappel de la décision « classe la
plus probable »), puis mesurés sur le test.

| | Faux positifs (7 pathologies) | Malades détectés |
| --- | --- | --- |
| Classe la plus probable | 301 | 307 / 504 (60,9 %) |
| Seuils optimisés | 293 | 305 / 504 (60,5 %) |

**−2,7 % de faux positifs, c'est-à-dire rien de significatif.** Même sur la validation, où les
seuils sont réglés, le gain n'est que de −6,8 %. Explication : le modèle est entraîné avec des
poids de classes équilibrés, si bien que sa décision « classe la plus probable » est déjà proche
du meilleur compromis pour chaque pathologie. Les seuils sont gardés dans l'API pour signaler
plusieurs pathologies à la fois (un œil peut en avoir deux), pas pour un gain de précision.
Détail par pathologie : [`reports/RESULTS.md`](reports/RESULTS.md) et
[`reports/false_positives.png`](reports/false_positives.png).

### Dépistage : orienter ou non vers un ophtalmologue

Score « œil anormal » = 1 − P(Normal) : **AUC 0,826**. Au seuil qui détecte 95 % des yeux malades
(fixé sur la validation), on obtient au test 95,6 % de sensibilité, mais seulement 23,2 % de
spécificité : 87 % des yeux seraient adressés au spécialiste. **En l'état, le modèle ne permet
donc pas de trier les patients à haute sensibilité.** Le premier levier serait des données plus
fines sur les yeux normaux, qui ressemblent souvent aux anomalies légères de la classe « autre ».

## Deux pièges corrigés dans les données

La première version du projet (scripts `notebooks/etape1_exploration.py` et
`notebooks/etape2_preparation.py`) contenait deux erreurs, qui faussaient le score dans des
sens opposés.

1. **13,4 % d'étiquettes fausses.** Les colonnes N, D, G… de `full_df.csv` décrivent le
   *patient*, pas l'œil photographié. Le patient 0 a une cataracte à l'œil gauche : la photo de
   son œil droit, normale, était notée « cataracte ». Sur les 5 391 images gardées, 724 étaient
   ainsi mal étiquetées, dont 205 yeux normaux notés « rétinopathie diabétique ». Les étiquettes
   viennent désormais du diagnostic de chaque œil (colonne `labels`), ce qui permet aussi de
   garder les 6 392 images.
2. **Fuite entre entraînement et test.** 3 034 patients ont leurs deux yeux dans le dataset, et
   les deux yeux d'un patient se ressemblent beaucoup (même rétine, même appareil). Avec un
   tirage image par image, l'œil gauche pouvait être appris et l'œil droit testé. Le découpage
   ([`src/odir/split.py`](src/odir/split.py)) met chaque patient dans un seul jeu, stratifié par
   classe : 4 565 / 913 / 914 images. Un test automatique le vérifie.

## Où regarde le réseau ? (Grad-CAM)

Grad-CAM colore les zones de l'image qui ont le plus pesé dans la décision ([`gradcam.py`](src/odir/gradcam.py),
calculé sur le dernier bloc de ResNet50). Pour les prédictions justes, les zones retenues ont un
sens médical :

![Grad-CAM, prédictions justes](reports/gradcam_correct.png)

- **Glaucome** : le nerf optique, là où l'ophtalmologue mesure l'excavation de la papille.
- **DMLA** : la macula et ses dépôts (drusen).
- **Rétinopathie diabétique** : plusieurs points dispersés, comme les lésions de la maladie.
- **Normal** : une chaleur diffuse, sans foyer, puisqu'il n'y a pas de lésion à trouver.

**Les erreurs aussi s'expliquent.** Parmi les erreurs les plus confiantes, des yeux normaux avec
une grande papille bien visible sont classés « glaucome », et la chaleur est sur la papille : le
réseau a appris « grosse papille claire = glaucome », un critère trop grossier. C'est la source
des 71 fausses alertes au glaucome. Des photos floues ou voilées d'yeux normaux sont classées
« cataracte », dont le signe est justement le flou.

![Grad-CAM, erreurs les plus confiantes](reports/gradcam_errors.png)

**Contrôle chiffré sur les 914 images du test** ([`reports/gradcam.json`](reports/gradcam.json)) :
en moyenne, **98,4 % de la chaleur tombe sur la rétine**, qui n'occupe que 78 % de l'image. Le
réseau ne s'appuie donc ni sur le cadre noir ni sur les dates incrustées par certains appareils.
Une seule image sur 914 a moins de la moitié de sa chaleur sur la rétine : une photo au cadrage
blanc inhabituel, classée à tort « cataracte ».

## En production : ONNX, FastAPI, Docker

- **Export ONNX** ([`export_onnx.py`](src/odir/export_onnx.py)) : 90 Mo. Sur 64 images, l'écart
  maximal avec PyTorch est de 3·10⁻⁶. Sur les 914 images de test, ONNX en local et PyTorch sur le
  GPU de Colab (en float16) donnent la même classe pour 99,3 % des images.
- **Même prétraitement partout** ([`preprocess.py`](src/odir/preprocess.py)) : le redimensionnement
  de l'API est celui de l'entraînement. Un test le vérifie face à la transformation de torchvision.
- **API FastAPI** ([`app/main.py`](app/main.py)) : `POST /predict` reçoit une photo et renvoie la
  décision d'orientation, les pathologies au-dessus de leur seuil, les 8 probabilités et le temps
  de calcul. Elle répond 400 pour un fichier illisible et 413 au-delà de 10 Mo. Une page de
  démonstration est servie sur `/`.
- **Image Docker sans PyTorch** ([`Dockerfile`](Dockerfile)) : ONNX Runtime, Pillow et FastAPI,
  705 Mo, utilisateur non root, contrôle de santé.

Temps de prédiction, une image à la fois, sur un portable de 2017 (Intel Core i5-7300U, 2 cœurs,
sans carte graphique), sur 200 images du test ([`reports/latency.json`](reports/latency.json)) :

| Mesure | Médiane | 95 % des images en moins de |
| --- | --- | --- |
| Prétraitement (décodage JPEG, redimensionnement) | 12 ms | 16 ms |
| Inférence ONNX Runtime | 162 ms | 234 ms |
| **Total, en direct** | **173 ms** | **245 ms** |
| Requête HTTP complète vers le conteneur Docker | 246 ms | 537 ms |

```powershell
docker build -t odir-api .
docker run -p 8000:8000 odir-api
# http://localhost:8000 (démonstration) ou http://localhost:8000/docs
```

## Reproduire

```powershell
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m odir.split                  # étiquettes par œil, découpage par patient -> data/splits.csv
```

1. Entraînement sur Colab (GPU T4, environ 30 min) : déposer `colab/odir_data.zip` dans
   `Mon Drive/odir/` et lancer [`colab/train_odir.ipynb`](colab/train_odir.ipynb). Mettre le contenu
   de `Mon Drive/odir/outputs/` dans `models/colab/`.
2. Tout le reste, en local :

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

Ce script enchaîne : export ONNX et contrôle d'équivalence, évaluation sur le test, Grad-CAM,
tests, mesure du temps de réponse, construction et lancement de l'image Docker.

## Limites

- Un seul dataset (ODIR-5K, hôpitaux chinois), donc des appareils photo et une population
  donnés. Rien ne garantit le même score sur d'autres appareils.
- Une seule étiquette par œil : un œil avec deux atteintes ne compte que pour une.
- Les images sont celles prétraitées de la version Kaggle (rétine centrée, 512 x 512). Une photo
  brute devrait être recadrée de la même façon avant l'API.
- La classe « autre anomalie » regroupe des atteintes très différentes.

## Organisation

```
src/odir/        split.py (données), model.py, preprocess.py, predictor.py (ONNX),
                 export_onnx.py, evaluate.py, gradcam.py
colab/           notebook d'entraînement GPU
app/             API FastAPI et page de démonstration
scripts/         bench_latency.py, run_all.ps1
reports/         chiffres (RESULTS.md, *.json) et figures
tests/           données, prétraitement, seuils, API
```
