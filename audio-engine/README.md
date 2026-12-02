# Classification de phonocardiogrammes

Ce projet classe des phonocardiogrammes en normal/anormal. La chaîne comprend
le data mining, la segmentation par pic cardiaque, le benchmark de modèles
classiques et de deep learning, puis l'entraînement du modèle final.

## Arborescence

```text
pipeline/
  01_data_mining.py
  02_baseline_features.py
  03_segmentation.py
  04_benchmark_classical.py
  05_benchmark_dl.py
  06_compare_models.py
  07_train_final.py
  run_pipeline.sh
  run_pipeline.ps1
legacy/
  README.md
app/
  api.py
  inference_service.py
  preprocessing.py
  features.py
  dl_features.py
  dataset_loader.py
  models/
```

## Tableau d'ordre d'exécution

| N° | Script | Rôle | Entrées principales | Sorties principales | Expérience MLflow |
|---:|---|---|---|---|---|
| 1 | `01_data_mining.py` | qualité, doublons et groupes | dataset WAV | `data_mining_report.csv`, `near_dup_pairs.csv` | `pcg-data-mining` |
| 2 | `02_baseline_features.py` | features MFCC et validation initiale | `data_mining_report.csv` | `features_{recipe}.npy`, `summary_cv.csv` | `pcg-features-cv` |
| 3 | `03_segmentation.py` | segmentation par pic cardiaque | dataset WAV | `cycles_features.csv`, `segmentation_recordings.csv`, images optionnelles | `pcg-segmentation` |
| 4 | `04_benchmark_classical.py` | benchmark classique par groupes | sorties 1 à 3 | `splits.csv`, `oof_predictions.csv` | `pcg-cycles-cv` |
| 5 | `05_benchmark_dl.py` | benchmark CNN, ResNet18 et Transformer-CNN | images et `splits.csv` | `oof_dl_<modèle>.csv` | `pcg-dl-images` |
| 6 | `06_compare_models.py` | comparaison bootstrap et ensemble | prédictions hors-pli | `model_comparison.csv`, `pairwise_vs_reference.csv` | `pcg-comparison` |
| 7 | `07_train_final.py` | entraînement et bundle final | sorties précédentes | `final_bundle/`, `reference_scores.json`, `operating_points` | `pcg-final` |

## Prérequis

Python 3.13 est utilisé dans l'environnement actuel. Un GPU est facultatif
pour les étapes 05 et 07. Pour MLflow :

```bash
mlflow server --host 127.0.0.1 --port 5000
```

## Lancement

Depuis `audio-engine/`, le lancement complet est :

```bash
bash pipeline/run_pipeline.sh
```

Sous PowerShell :

```powershell
.\pipeline\run_pipeline.ps1
```

Les étapes peuvent aussi être lancées séparément dans un dossier de travail
contenant leurs entrées et sorties. Les variables `DATA_DIR`,
`EXCLUDE_SOURCES` et `MLFLOW_TRACKING_URI` sont configurables.

## Protocole d'évaluation

La source `letter_e` est exclue car tous ses enregistrements anormaux ont un
pic à 1,0. Les plis sont stratifiés par classe et groupés par enregistrement.
Le score d'un enregistrement est la moyenne des probabilités de ses cycles.
La métrique principale est l'AUC moyen par source.

| Modèle | AUC moyen par source (bootstrap 95 %) |
|---|---:|
| Ensemble | 0,804 [0,778 ; 0,846] |
| XGBoost cycles « all » | 0,776 [0,743 ; 0,816] |
| SVM | 0,764 [0,731 ; 0,807] |
| XGBoost cycles « mfcc » | 0,760 |
| ResNet18 | 0,747 [0,719 ; 0,801] |
| Transformer-CNN | 0,713 |
| MFCC26 par enregistrement | 0,701 |
| CNN | 0,658 |
| Decision Tree | 0,646 |
| Plancher | 0,637 |

Le deep learning utilise une seule graine. Les membres de l'ensemble ont été
choisis sur les mêmes prédictions hors-pli : son gain est donc légèrement
optimiste.

## Limites

- source e écartée ;
- groupes patients obtenus par proxy audio pour les fichiers sans identifiant ;
- petites sources (c, d, f, numeric) ;
- 3 % d'enregistrements non segmentables, avec repli sur le modèle MFCC26 ;
- les CSV contiennent des chemins de fichiers et doivent être régénérés si le
  dataset est déplacé.

Les métriques sont dans les runs MLflow imbriqués, pas dans le run parent.

## Contrat de réponse API

`POST /predict` retourne un objet Pydantic strict en version `1.0.0`. Le
résultat expose `label` (`0` ou `1`), `predicted_class` (`normal` ou
`abnormal`) et `score` avec sa valeur, son type, le seuil, le point de
fonctionnement et la base du seuil. `score.value` reste le score d'ensemble
produit par le moteur; ce n'est pas une probabilité. Les types sont
`mean_member_reference_percentiles` avec cycles et
`mfcc26_reference_percentile` en repli.

La réponse conserve `fallback_used`, `n_cycles`, les scores et percentiles des
membres, ainsi que `mfcc26_fallback_score`. `signal_duration_seconds` reste
nullable (la durée n'est pas renvoyée par le moteur) et `request_id` est
nullable; la route principale crée un identifiant de requête. Le chemin
temporaire du fichier audio n'est pas exposé. Les champs inconnus sont rejetés;
les seuils représentent le comportement observé du moteur et ne sont pas une
calibration clinique.

## Docker

Le service peut être construit indépendamment depuis la racine du dépôt :

```powershell
docker build -f audio-engine\dockerfile -t audio-engine:local audio-engine
```

Le Dockerfile copie les modules d'inférence de `app/` et le contenu du bundle
de `final_bundle/`. Les composants de segmentation et ResNet utilisés à
l'inférence sont partagés avec les scripts du pipeline. Les six fichiers du
bundle doivent être présents dans `final_bundle/` avant le build; ces artefacts
locaux sont ignorés par Git et ne sont donc pas inclus dans un clone neuf.
