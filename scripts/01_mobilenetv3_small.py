"""MobileNetV3-Small pré-entraîné sur ImageNet.

Usage :
    python scripts/01_mobilenetv3_small.py --regime {frozen,finetune} [options]
"""

import torch.nn as nn
from torchvision import models

import common

NOM_MODELE = "mobilenetv3_small"
EPOCHS_DEFAUT = 25
LR_DEFAUT = 1e-3
# En finetune, lr des couches pré-entraînées = lr de la couche finale x ce facteur.
FACTEUR_LR_BACKBONE = 0.1
BATCH_SIZE_DEFAUT = 32


def construire_modele(nombre_classes):
    """Renvoie (modèle, couche finale) : classifier[3] remplacée par une tête à nombre_classes sorties."""
    poids = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_small(weights=poids)
    nombre_entrees = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(nombre_entrees, nombre_classes)
    return model, model.classifier[3]


def main():
    args = common.lire_arguments(
        description="MobileNetV3-Small pré-entraîné : classification de déchets",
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
