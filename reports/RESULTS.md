# Résultats ODIR (jeu de test)

Modèle servi : **resnet50** (ONNX), choisi sur la validation. Test : 914 images de 481 patients, aucun vu à l'entraînement ou à la validation.

## Vue d'ensemble

| Mesure | Test | IC 95 % (bootstrap par patient) |
| --- | --- | --- |
| AUC macro | 0.882 | 0.860 – 0.902 |
| F1 macro | 0.550 | 0.505 – 0.590 |
| Justesse | 0.589 | |
| Justesse équilibrée | 0.633 | |

## Par classe

| Classe | AUC | F1 | Précision | Rappel | Images |
| --- | --- | --- | --- | --- | --- |
| Normal | 0.826 | 0.645 | 0.755 | 0.563 | 410 |
| Rétinopathie diabétique | 0.844 | 0.617 | 0.780 | 0.511 | 229 |
| Glaucome | 0.915 | 0.407 | 0.267 | 0.854 | 41 |
| Cataracte | 0.979 | 0.758 | 0.679 | 0.857 | 42 |
| DMLA | 0.904 | 0.587 | 0.500 | 0.711 | 38 |
| Rétinopathie hypertensive | 0.788 | 0.133 | 0.115 | 0.158 | 19 |
| Myopie pathologique | 0.978 | 0.771 | 0.750 | 0.794 | 34 |
| Autre anomalie | 0.825 | 0.479 | 0.392 | 0.614 | 101 |

## Faux positifs avant et après optimisation des seuils

Seuils réglés sur la validation (même rappel que l'argmax), mesurés sur le test.

| Pathologie | Seuil | FP avant | FP après | Détectés avant | Détectés après | Malades |
| --- | --- | --- | --- | --- | --- | --- |
| Rétinopathie diabétique | 0.302 | 33 | 34 | 117 | 121 | 229 |
| Glaucome | 0.319 | 96 | 95 | 35 | 35 | 41 |
| Cataracte | 0.461 | 17 | 11 | 36 | 36 | 42 |
| DMLA | 0.280 | 27 | 37 | 27 | 28 | 38 |
| Rétinopathie hypertensive | 0.332 | 23 | 17 | 3 | 3 | 19 |
| Myopie pathologique | 0.326 | 9 | 7 | 27 | 27 | 34 |
| Autre anomalie | 0.328 | 96 | 92 | 62 | 55 | 101 |
| **Total** | | **301** | **293** | **307** | **305** | **504** |

**Faux positifs : -2.7%**, rappel 60.9% → 60.5%.

## Dépistage : orienter vers un ophtalmologue ?

Score « œil anormal » = 1 − P(Normal). AUC 0.826. Seuil fixé sur la validation pour détecter 95% des yeux malades.

| Sur le test | Sensibilité | Spécificité |
| --- | --- | --- |
| Seuil de dépistage | 95.6% | 23.2% |
| Classe la plus probable | 85.1% | 56.3% |

Au seuil de dépistage, 12.8% des yeux du test ne sont pas orientés vers le spécialiste.

## Comparaison des architectures

| Modèle | AUC macro val | F1 macro val | AUC macro test | F1 macro test |
| --- | --- | --- | --- | --- |
| efficientnet_b3 | 0.893 | 0.603 | 0.869 | 0.587 |
| resnet50 | 0.900 | 0.577 | 0.882 | 0.548 |

Contrôle : ONNX en local et PyTorch sur le GPU de Colab donnent la même classe pour 99.34% des images de test (écart de probabilité maximal 0.0152).
