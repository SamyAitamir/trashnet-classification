"""EfficientNet-B0 pré-entraîné sur ImageNet.

Le prétraitement est le même que pour les autres modèles (redimensionnement direct en
224x224), bien que les poids officiels aient été appris avec un redimensionnement à 256
suivi d'un recadrage central à 224.

Usage :
    python scripts/03_efficientnet_b0.py --regime {frozen,finetune} [options]
"""

import torch.nn as nn
from torchvision import models

import common

NOM_MODELE = "efficientnet_b0"
EPOCHS_DEFAUT = 25
LR_DEFAUT = 1e-3
# En finetune, lr des couches pré-entraînées = lr de la couche finale x ce facteur.
FACTEUR_LR_BACKBONE = 0.1
BATCH_SIZE_DEFAUT = 32


def construire_modele(nombre_classes):
    """Renvoie (modèle, couche finale) : classifier[1] remplacée par une tête à nombre_classes sorties."""
    poids = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=poids)
    nombre_entrees = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(nombre_entrees, nombre_classes)
    return model, model.classifier[1]


def main():
    args = common.lire_arguments(
        description="EfficientNet-B0 pré-entraîné : classification de déchets",
        epochs_defaut=EPOCHS_DEFAUT,
        lr_defaut=LR_DEFAUT,
        batch_size_defaut=BATCH_SIZE_DEFAUT,
    )
    device = common.choisir_device()
    common.fixer_graines(args.seed)
    classes = common.lire_classes()

    model, couche_finale = construire_modele(len(classes))
    print(f"Couche finale : {couche_finale}")
    common.appliquer_regime(model, couche_finale, args.regime)

    common.lancer_experience(
        model=model,
        nom_modele=NOM_MODELE,
        args=args,
        couche_finale=couche_finale,
        lr_backbone=args.lr * FACTEUR_LR_BACKBONE,
        device=device,
        classes=classes,
    )


if __name__ == "__main__":
    main()
