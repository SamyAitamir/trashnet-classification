"""Découpage train / validation / test (70 / 15 / 15) de TrashNet.

Les quasi-doublons d'une même classe (hash perceptuel, distance de Hamming au plus
DISTANCE_MAX_DOUBLONS) sont regroupés, et chaque groupe est placé entièrement dans une
seule partie afin d'éviter les fuites entre entraînement et évaluation. Le découpage est
stratifié par classe.

Produit data/split.csv (colonnes : chemin, classe, groupe, partie).

Usage :
    python scripts/00_prepare_split.py [--force]
"""

import argparse
import random
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

GRAINE = 42
PROPORTION_TRAIN = 0.70
PROPORTION_VAL = 0.15
# Seuil sur la distance de Hamming entre deux pHash de 64 bits.
DISTANCE_MAX_DOUBLONS = 5
EXTENSIONS_IMAGES = {".jpg", ".jpeg", ".png"}

DOSSIER_PROJET = Path(__file__).resolve().parent.parent
DOSSIER_RAW = DOSSIER_PROJET / "data" / "raw"
FICHIER_SPLIT = DOSSIER_PROJET / "data" / "split.csv"


def lister_images():
    """Renvoie un DataFrame (chemin, classe) à partir de data/raw/<classe>/."""
    if not DOSSIER_RAW.exists():
        print(f"Dossier introuvable : {DOSSIER_RAW}")
        print("Les images doivent être placées dans data/raw/<classe>/*.jpg")
        raise SystemExit(1)

    lignes = []
    dossiers_classes = sorted(d for d in DOSSIER_RAW.iterdir() if d.is_dir())
    for dossier in dossiers_classes:
        nb_images_dossier = 0
        for fichier in sorted(dossier.iterdir()):
            if fichier.suffix.lower() in EXTENSIONS_IMAGES:
                chemin_relatif = fichier.relative_to(DOSSIER_PROJET).as_posix()
                lignes.append({"chemin": chemin_relatif, "classe": dossier.name})
                nb_images_dossier += 1
        if nb_images_dossier == 0:
            print(f"  Aucune image dans {dossier.name}/")

    if len(lignes) == 0:
        print(f"Aucune image trouvée dans {DOSSIER_RAW}")
        raise SystemExit(1)

    df = pd.DataFrame(lignes)
    print(f"  {len(df)} images, {df['classe'].nunique()} classes :")
    print("  " + ", ".join(f"{c} ({n})" for c, n in df["classe"].value_counts().sort_index().items()))
    return df


def calculer_hashs(df):
    """Renvoie le DataFrame sans les images illisibles et la matrice des bits (n, 64)."""
    liste_bits = []
    lisibles = []
    for numero, chemin in enumerate(df["chemin"], start=1):
        try:
            with Image.open(DOSSIER_PROJET / chemin) as image:
                empreinte = imagehash.phash(image)
            liste_bits.append(empreinte.hash.flatten())
            lisibles.append(True)
        except OSError:
            print(f"  Image illisible ignorée : {chemin}")
            lisibles.append(False)
        if numero % 250 == 0:
            print(f"  {numero}/{len(df)}")

    df = df[lisibles].reset_index(drop=True)
    bits = np.array(liste_bits)
    return df, bits


def regrouper_quasi_doublons(df, bits):
    """Attribue un même numéro de groupe aux quasi-doublons d'une même classe.

    Le regroupement est transitif : si A est proche de B et B de C, les trois images
    forment un seul groupe. Renvoie aussi, pour chaque image, la distance à sa plus
    proche voisine de la même classe.
    """
    n = len(df)
    groupe = np.arange(n)
    distance_plus_proche = np.full(n, 64)

    classes_images = df["classe"].to_numpy()
    for classe in sorted(df["classe"].unique()):
        indices = np.where(classes_images == classe)[0]
        for position, i in enumerate(indices):
            suivantes = indices[position + 1:]
            if len(suivantes) == 0:
                continue
            distances = np.count_nonzero(bits[suivantes] != bits[i], axis=1)

            distance_plus_proche[i] = min(distance_plus_proche[i], distances.min())
            distance_plus_proche[suivantes] = np.minimum(distance_plus_proche[suivantes], distances)

            for j in suivantes[distances <= DISTANCE_MAX_DOUBLONS]:
                if groupe[j] != groupe[i]:
                    ancien_numero = groupe[j]
                    groupe[groupe == ancien_numero] = groupe[i]

    df = df.copy()
    df["groupe"] = pd.factorize(groupe)[0]
    return df, distance_plus_proche


def decouper_par_groupes(df):
    """Répartit les groupes de chaque classe entre train, val et test.

    Les groupes d'une classe sont mélangés puis affectés successivement à train, val et
    test jusqu'à atteindre les proportions cibles.
    """
    df = df.copy()
    df["partie"] = ""
    generateur = random.Random(GRAINE)

    for classe in sorted(df["classe"].unique()):
        lignes_classe = df[df["classe"] == classe]
        nb_images_classe = len(lignes_classe)
        groupes = sorted(lignes_classe["groupe"].unique())
        generateur.shuffle(groupes)

        limite_train = PROPORTION_TRAIN * nb_images_classe
        limite_val = (PROPORTION_TRAIN + PROPORTION_VAL) * nb_images_classe
        deja_places = 0
        for g in groupes:
            masque = df["groupe"] == g
            if deja_places < limite_train:
                partie = "train"
            elif deja_places < limite_val:
                partie = "val"
            else:
                partie = "test"
            df.loc[masque, "partie"] = partie
            deja_places += int(masque.sum())

    nb_parties_par_groupe = df.groupby("groupe")["partie"].nunique()
    assert (nb_parties_par_groupe == 1).all(), "Un groupe de doublons est réparti sur plusieurs parties"
    return df


def afficher_resume(df, distance_plus_proche):
    print("\n" + "=" * 70)
    print("Résumé du découpage")
    print("=" * 70)
    print(f"Nombre total d'images : {len(df)}")

    print("\nImages par classe et par partie :")
    tableau = pd.crosstab(df["classe"], df["partie"], margins=True, margins_name="total")
    print(tableau.reindex(columns=["train", "val", "test", "total"], fill_value=0))

    print("\nRépartition en % de chaque classe :")
    pourcentages = pd.crosstab(df["classe"], df["partie"], normalize="index") * 100
    print(pourcentages.reindex(columns=["train", "val", "test"], fill_value=0).round(1))

    print("\nDistance de Hamming à la plus proche voisine de la même classe :")
    for d in range(0, 13):
        nombre = int(np.sum(distance_plus_proche == d))
        repere = "   <- quasi-doublons" if d <= DISTANCE_MAX_DOUBLONS else ""
        print(f"  distance {d:2d} : {nombre:5d} images{repere}")
    print(f"  distance > 12 : {int(np.sum(distance_plus_proche > 12)):5d} images")

    tailles = df["groupe"].value_counts()
    tailles_doublons = tailles[tailles >= 2]
    print(f"\nSeuil : {DISTANCE_MAX_DOUBLONS}")
    print(f"Groupes de quasi-doublons (2 images ou plus) : {len(tailles_doublons)}")
    print(f"Images concernées : {int(tailles_doublons.sum())}")
    print(f"Nombre total de groupes : {len(tailles)}")

    if len(tailles_doublons) > 0:
        plus_grand = int(tailles_doublons.max())
        print(f"Taille du plus grand groupe : {plus_grand}")
        if plus_grand > 20:
            print("  Groupe très grand : le seuil est peut-être trop permissif (effet de chaîne).")
        print("\nExemples de groupes :")
        for g in tailles_doublons.index[:5]:
            chemins = df.loc[df["groupe"] == g, "chemin"].tolist()
            partie = df.loc[df["groupe"] == g, "partie"].iloc[0]
            print(f"  groupe {g} ({len(chemins)} images, {partie}) :")
            for chemin in chemins:
                print(f"    {chemin}")


def main():
    parser = argparse.ArgumentParser(description="Découpage train/val/test de TrashNet")
    parser.add_argument("--force", action="store_true",
                        help="écraser data/split.csv s'il existe déjà")
    args = parser.parse_args()

    if FICHIER_SPLIT.exists() and not args.force:
        print(f"{FICHIER_SPLIT} existe déjà. Utiliser --force pour l'écraser.")
        raise SystemExit(1)

    print("1/4 Liste des images")
    df = lister_images()

    print("\n2/4 Calcul des hashs perceptuels")
    df, bits = calculer_hashs(df)

    print("\n3/4 Regroupement des quasi-doublons")
    df, distance_plus_proche = regrouper_quasi_doublons(df, bits)

    print("\n4/4 Découpage stratifié par groupes")
    df = decouper_par_groupes(df)

    df = df[["chemin", "classe", "groupe", "partie"]]
    df.to_csv(FICHIER_SPLIT, index=False)
    print(f"\nDécoupage enregistré dans {FICHIER_SPLIT}")

    afficher_resume(df, distance_plus_proche)


if __name__ == "__main__":
    main()
