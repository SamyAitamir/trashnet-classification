"""Petit CNN entraîné de zéro, référence sans pré-entraînement.

Usage :
    python scripts/04_cnn_scratch.py [options]
"""

import torch
import torch.nn as nn

import common

NOM_MODELE = "cnn_scratch"
EPOCHS_DEFAUT = 60
LR_DEFAUT = 1e-3
BATCH_SIZE_DEFAUT = 32


def construire_petit_cnn(nombre_classes):
    """Quatre blocs Conv-BN-ReLU-MaxPool, pooling global moyen et couche linéaire."""
    model = nn.Sequential(
        # Entrée : 3 x 224 x 224
        nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),  # 32 x 224 x 224
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),                                          # 32 x 112 x 112

        nn.Conv2d(32, 64, kernel_size=3, padding=1),                          # 64 x 112 x 112
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),                                          # 64 x 56 x 56

        nn.Conv2d(64, 128, kernel_size=3, padding=1),                         # 128 x 56 x 56
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),                                          # 128 x 28 x 28

        nn.Conv2d(128, 256, kernel_size=3, padding=1),                        # 256 x 28 x 28
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),                                          # 256 x 14 x 14

        nn.AdaptiveAvgPool2d(output_size=1),                                  # 256 x 1 x 1
        nn.Flatten(),                                                         # 256
        nn.Linear(256, nombre_classes),
    )
    return model


def afficher_formes(model, taille_image):
    """Affiche la forme de sortie et le nombre de paramètres de chaque couche."""
    print("\nArchitecture du CNN :")
    print(f"{'n°':>3}  {'couche':<18} {'forme en sortie':<22} {'paramètres':>11}")
    x = torch.randn(1, 3, taille_image, taille_image)
    print(f"{'':>3}  {'(entrée)':<18} {str(tuple(x.shape)):<22}")
    model.eval()
    with torch.no_grad():
        for numero, couche in enumerate(model):
            x = couche(x)
            nb_parametres = sum(p.numel() for p in couche.parameters())
            print(f"{numero:>3}  {couche.__class__.__name__:<18} {str(tuple(x.shape)):<22} "
                  f"{common.formater_nombre(nb_parametres):>11}")
    total = sum(p.numel() for p in model.parameters())
    print(f"Total : {common.formater_nombre(total)} paramètres\n")
    model.train()


def main():
    args = common.lire_arguments(
        description="Petit CNN entraîné de zéro : classification de déchets",
        epochs_defaut=EPOCHS_DEFAUT,
        lr_defaut=LR_DEFAUT,
        batch_size_defaut=BATCH_SIZE_DEFAUT,
        avec_regime=False,
    )
    device = common.choisir_device()
    common.fixer_graines(args.seed)
    classes = common.lire_classes()

    model = construire_petit_cnn(len(classes))
    afficher_formes(model, common.TAILLE_IMAGE)

    couche_finale = model[-1]
    common.appliquer_regime(model, couche_finale, args.regime)

    common.lancer_experience(
        model=model,
        nom_modele=NOM_MODELE,
        args=args,
        couche_finale=couche_finale,
        lr_backbone=args.lr,
        device=device,
        classes=classes,
    )


if __name__ == "__main__":
    main()
