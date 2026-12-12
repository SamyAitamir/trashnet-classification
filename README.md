# Classification de déchets sur TrashNet

> **Lecture rapide : [analyse.ipynb](analyse.ipynb).** Le notebook présente tout le projet en une lecture,
> sans avoir à ouvrir les scripts : données, protocole, modèles, comparaisons et évaluation finale, avec le
> code, les figures et la discussion des résultats. S'il ne s'affiche pas sur GitHub, il est aussi lisible
> sur [nbviewer](https://nbviewer.org/github/SamyAitamir/trashnet-classification/blob/main/analyse.ipynb).
>
> **Résultat principal :** F1 macro de 0,917 ± 0,006 sur le test avec EfficientNet-B0 en finetune.

Comparaison de méthodes de classification d'images sur TrashNet (2 527 photos, 6 classes :
cardboard, glass, metal, paper, plastic, trash) dans un protocole identique :

- transfert d'apprentissage depuis ImageNet avec MobileNetV3-Small, ResNet-18 et EfficientNet-B0,
  en régime *frozen* (seule la couche finale est entraînée) ou *finetune* (tout le réseau) ;
- petit CNN entraîné de zéro, comme référence sans pré-entraînement.

## Résultats

### Validation (379 images)

Moyenne sur les graines 42, 0 et 1 (une seule graine pour les régimes frozen et scratch).

| Modèle | Paramètres | Régime | F1 macro | Accuracy | Temps / époque |
|---|---|---|---|---|---|
| CNN de zéro | 0,39 M | scratch | 0,761 | 0,776 | 20 s |
| MobileNetV3-Small | 1,5 M | frozen | 0,854 | 0,863 | 15 s |
| MobileNetV3-Small | 1,5 M | finetune | 0,923 ± 0,007 | 0,931 | 18 s |
| ResNet-18 | 11,2 M | frozen | 0,831 | 0,855 | 14 s |
| ResNet-18 | 11,2 M | finetune | 0,917 ± 0,020 | 0,928 | 21 s |
| EfficientNet-B0 | 4,0 M | frozen | 0,900 | 0,908 | 20 s |
| EfficientNet-B0 | 4,0 M | finetune | 0,936 ± 0,005 | 0,939 | 30 s |

Variantes d'EfficientNet-B0 en finetune (3 graines) :

| Augmentation | Pondération des classes | F1 macro |
|---|---|---|
| oui | non | 0,936 ± 0,005 |
| oui | oui | 0,933 ± 0,007 |
| non | non | 0,948 ± 0,012 |

### Test (377 images)

Configuration retenue sur la validation : EfficientNet-B0, finetune, sans augmentation ni
pondération. Le jeu de test n'a été utilisé qu'une fois, pour cette configuration.

| | F1 macro | Accuracy |
|---|---|---|
| Moyenne sur 3 graines | 0,917 ± 0,006 | 0,927 ± 0,006 |

Rappel moyen par classe : cardboard 0,97, paper 0,97, metal 0,92, glass 0,91, plastic 0,89, trash 0,85.

### Observations

- Le finetune dépasse le régime frozen de 4 à 9 points de F1 macro sur les trois architectures.
- Le pré-entraînement apporte environ 17 points de F1 macro par rapport au CNN entraîné de zéro.
- EfficientNet-B0 obtient le meilleur score sur chacune des trois graines. Les écarts entre
  modèles pré-entraînés (1 à 2 points) restent du même ordre que la variabilité entre graines.
- La pondération des classes n'a pas d'effet mesurable. L'absence d'augmentation donne
  +1,2 point en validation, avec une variance plus élevée.
- Le score de test est inférieur d'environ 3 points à la validation, qui a servi à la
  sélection du modèle et de l'époque.

### Limites

- Validation et test sont petits (environ 380 images chacun, dont une vingtaine de la
  classe trash) : un point d'accuracy correspond à moins de 4 images.
- Les régimes frozen et scratch n'ont été évalués que sur une graine.
- Un audit du découpage montre que le seuil de quasi-doublons était un peu strict : 3 images
  de validation et 1 de test ont un quasi-doublon en entraînement (effet inférieur à 1 point,
  identique pour tous les modèles).
- Chaque photo montre un objet isolé sur un fond clair ; les performances en conditions
  réelles ne sont pas évaluées.

## Méthode

- **Découpage** : 70 / 15 / 15, stratifié par classe. Les quasi-doublons (pHash, distance de
  Hamming inférieure ou égale à 5, au sein d'une même classe) sont regroupés et chaque
  groupe est placé dans une seule partie (23 groupes détectés).
- **Prétraitement** : images réduites à 512x384, puis redimensionnées en 224x224 et
  normalisées avec les statistiques d'ImageNet. Augmentation : retournement horizontal,
  rotation de ±15° (fond blanc), luminosité ±20 %.
- **Entraînement** : Adam, lr 1e-3 pour la couche finale et 1e-4 pour le reste du réseau en
  finetune, lots de 32, arrêt anticipé sur la perte de validation (patience 7, 25 époques
  au maximum, 60 pour le CNN).
- **Évaluation** : F1 macro comme métrique principale, la classe trash étant 4 fois moins
  représentée que paper. Tous les choix sont faits sur la validation.
- **Reproductibilité** : graines fixées et cuDNN déterministe ; deux exécutions avec la
  même graine donnent des résultats identiques.

## Structure

```
├── analyse.ipynb               démarche, code et analyse des résultats (à lire en premier)
├── scripts/
│   ├── reduire_images.py       réduction des images à 512x384
│   ├── 00_prepare_split.py     découpage train / val / test
│   ├── common.py               données, entraînement, évaluation, sauvegardes
│   ├── 01_mobilenetv3_small.py
│   ├── 02_resnet18.py
│   ├── 03_efficientnet_b0.py
│   └── 04_cnn_scratch.py
├── data/
│   ├── raw/<classe>/*.jpg    images (non versionnées)
│   └── split.csv             découpage utilisé pour tous les résultats
└── results/
    ├── runs.csv              une ligne par entraînement
    ├── predictions_<run>.csv prédictions et probabilités par image
    └── historique_<run>.csv  métriques par époque
```

## Utilisation

Installation (Python 3.10, GPU NVIDIA) :

```bash
python -m venv venv
venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Toutes les commandes se lancent depuis la racine du dépôt.

Données : télécharger [TrashNet](https://huggingface.co/datasets/garythung/trashnet) et placer
les images dans `data/raw/<classe>/`, puis :

```bash
python scripts/reduire_images.py
```

Le fichier `data/split.csv` est fourni. `python scripts/00_prepare_split.py --force` le régénère.

Entraînement (évaluation sur la validation) :

```bash
python scripts/01_mobilenetv3_small.py --regime finetune
python scripts/02_resnet18.py --regime frozen
python scripts/03_efficientnet_b0.py --regime finetune --seed 0 --augment non
python scripts/04_cnn_scratch.py
```

Options : `--seed`, `--epochs`, `--lr`, `--batch-size`, `--augment oui|non`,
`--ponderation oui|non`, `--note`, `--final-test`. Liste complète : `--help`.

Évaluation finale sur le test (configuration retenue, graines 42, 0 et 1) :

```bash
python scripts/03_efficientnet_b0.py --regime finetune --augment non --seed 42 --final-test
```

Matériel utilisé : NVIDIA GTX 1060 6 Go, PyTorch 2.14 (CUDA 12.6).
