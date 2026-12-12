"""Réduit les images de data/raw à 512x384, la résolution du TrashNet publié.

Le décodage des JPEG pleine résolution limitait la vitesse d'entraînement (environ 300 s
par époque, contre 15 s après réduction). Les originaux sont déplacés dans
data/originaux ; les noms de fichiers ne changent pas, data/split.csv reste donc valide.

Usage :
    python scripts/reduire_images.py
"""

from pathlib import Path

from PIL import Image

TAILLE_CIBLE = (512, 384)
QUALITE_JPEG = 95

DOSSIER_PROJET = Path(__file__).resolve().parent.parent
DOSSIER_RAW = DOSSIER_PROJET / "data" / "raw"
DOSSIER_REDUIT = DOSSIER_PROJET / "data" / "raw_reduit"
DOSSIER_ORIGINAUX = DOSSIER_PROJET / "data" / "originaux"


def main():
    if DOSSIER_ORIGINAUX.exists():
        print(f"{DOSSIER_ORIGINAUX} existe déjà : les images ont déjà été réduites.")
        raise SystemExit(1)
    if DOSSIER_REDUIT.exists():
        print(f"{DOSSIER_REDUIT} existe déjà (exécution interrompue ?). Le supprimer puis relancer.")
        raise SystemExit(1)

    dossiers_classes = sorted(d for d in DOSSIER_RAW.iterdir() if d.is_dir())
    if not dossiers_classes:
        print(f"Aucun dossier de classe dans {DOSSIER_RAW}")
        raise SystemExit(1)

    nb_originales = 0
    nb_reduites = 0
    for dossier in dossiers_classes:
        sortie = DOSSIER_REDUIT / dossier.name
        sortie.mkdir(parents=True)
        for fichier in sorted(dossier.glob("*.jpg")):
            nb_originales += 1
            with Image.open(fichier) as image:
                # Orientation EXIF ignorée, comme dans le Dataset d'entraînement.
                reduite = image.convert("RGB").resize(TAILLE_CIBLE, Image.LANCZOS)
            reduite.save(sortie / fichier.name, "JPEG", quality=QUALITE_JPEG)
            nb_reduites += 1
        print(f"  {dossier.name:<10} {len(list(sortie.glob('*.jpg')))} images")

    if nb_originales != nb_reduites or nb_reduites == 0:
        print("Nombre d'images incohérent : aucun dossier déplacé.")
        raise SystemExit(1)
    print(f"\n{nb_reduites} images réduites à {TAILLE_CIBLE[0]}x{TAILLE_CIBLE[1]}")

    DOSSIER_RAW.rename(DOSSIER_ORIGINAUX)
    DOSSIER_REDUIT.rename(DOSSIER_RAW)
    print(f"Originaux : {DOSSIER_ORIGINAUX}")
    print(f"Images réduites : {DOSSIER_RAW}")


if __name__ == "__main__":
    main()
