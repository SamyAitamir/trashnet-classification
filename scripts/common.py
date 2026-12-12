"""Code partagé par les scripts d'entraînement (01 à 04).

Données, transformations, boucle d'entraînement avec arrêt anticipé, métriques et
sauvegarde des résultats. Chaque script de modèle ne définit que son architecture,
ce qui garantit un protocole identique pour tous les modèles.

Sorties d'un run :
    checkpoints/<run>.pt            poids de la meilleure époque (validation)
    results/runs.csv                une ligne par run (configuration et métriques)
    results/predictions_<run>.csv   une ligne par image évaluée
    results/historique_<run>.csv    métriques par époque
"""

import argparse
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DOSSIER_PROJET = Path(__file__).resolve().parent.parent
FICHIER_SPLIT = DOSSIER_PROJET / "data" / "split.csv"
DOSSIER_RESULTATS = DOSSIER_PROJET / "results"
DOSSIER_CHECKPOINTS = DOSSIER_PROJET / "checkpoints"
FICHIER_RUNS = DOSSIER_RESULTATS / "runs.csv"

# 0 : chargement dans le processus principal, le réglage le plus sûr sous Windows.
NUM_WORKERS = 0
TAILLE_IMAGE = 224
MOYENNE_IMAGENET = [0.485, 0.456, 0.406]
ECART_TYPE_IMAGENET = [0.229, 0.224, 0.225]
PATIENCE = 7
# "perte" : perte de validation minimale ; "f1" : F1 macro de validation maximal.
CRITERE_ARRET = "perte"


def fixer_graines(graine):
    """Fixe les graines de random, numpy et torch, et rend cuDNN déterministe."""
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    torch.cuda.manual_seed_all(graine)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choisir_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        nom = torch.cuda.get_device_name(0)
        memoire_go = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"Calcul sur GPU : {nom} ({memoire_go:.1f} Go)")
    else:
        device = torch.device("cpu")
        print("Calcul sur CPU (aucun GPU CUDA détecté)")
    return device


def lire_arguments(description, epochs_defaut, lr_defaut, batch_size_defaut, avec_regime=True):
    parser = argparse.ArgumentParser(description=description)
    if avec_regime:
        parser.add_argument("--regime", choices=["frozen", "finetune"], required=True,
                            help="frozen : seule la couche finale est entraînée ; "
                                 "finetune : tout le réseau est entraîné")
    parser.add_argument("--seed", type=int, default=42,
                        help="graine aléatoire (défaut : 42)")
    parser.add_argument("--epochs", type=int, default=epochs_defaut,
                        help=f"nombre maximal d'époques (défaut : {epochs_defaut})")
    parser.add_argument("--lr", type=float, default=lr_defaut,
                        help=f"taux d'apprentissage de la couche finale (défaut : {lr_defaut})")
    parser.add_argument("--batch-size", type=int, default=batch_size_defaut,
                        help=f"taille de lot (défaut : {batch_size_defaut})")
    parser.add_argument("--augment", choices=["oui", "non"], default="oui",
                        help="augmentation de données à l'entraînement (défaut : oui)")
    parser.add_argument("--ponderation", choices=["oui", "non"], default="non",
                        help="pondération des classes dans la perte (défaut : non)")
    parser.add_argument("--final-test", action="store_true",
                        help="évaluer aussi sur le jeu de test (configuration finale uniquement)")
    parser.add_argument("--note", default="",
                        help="commentaire libre enregistré dans runs.csv")
    args = parser.parse_args()

    if not avec_regime:
        args.regime = "scratch"
    args.augment = args.augment == "oui"
    args.ponderation = args.ponderation == "oui"
    return args


def lire_split():
    if not FICHIER_SPLIT.exists():
        print(f"Fichier introuvable : {FICHIER_SPLIT}")
        print("Lancer d'abord : python scripts/00_prepare_split.py")
        raise SystemExit(1)
    return pd.read_csv(FICHIER_SPLIT)


def lire_classes():
    """Classes triées par ordre alphabétique : l'indice i correspond à la sortie i du réseau."""
    return sorted(lire_split()["classe"].unique())


class DatasetDechets(Dataset):
    """Renvoie (image transformée, indice de classe, chemin) pour chaque ligne du split."""

    def __init__(self, df_partie, classes, transformation):
        self.chemins = df_partie["chemin"].tolist()
        self.numeros_classes = [classes.index(c) for c in df_partie["classe"]]
        self.transformation = transformation

    def __len__(self):
        return len(self.chemins)

    def __getitem__(self, i):
        chemin = self.chemins[i]
        with Image.open(DOSSIER_PROJET / chemin) as fichier_image:
            image = fichier_image.convert("RGB")
        tenseur = self.transformation(image)
        return tenseur, self.numeros_classes[i], chemin


def creer_transformations(augmentation):
    """Renvoie (transformation d'entraînement, transformation d'évaluation)."""
    normalisation = transforms.Normalize(mean=MOYENNE_IMAGENET, std=ECART_TYPE_IMAGENET)

    # Redimensionnement direct, sans recadrage, pour ne pas couper les bords de l'objet.
    transformation_eval = transforms.Compose([
        transforms.Resize((TAILLE_IMAGE, TAILLE_IMAGE)),
        transforms.ToTensor(),
        normalisation,
    ])

    if not augmentation:
        return transformation_eval, transformation_eval

    transformation_train = transforms.Compose([
        transforms.Resize((TAILLE_IMAGE, TAILLE_IMAGE)),
        transforms.RandomHorizontalFlip(p=0.5),
        # Coins remplis en blanc, proche du fond clair de la plupart des photos.
        transforms.RandomRotation(degrees=15, fill=(255, 255, 255)),
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor(),
        normalisation,
    ])
    return transformation_train, transformation_eval


def creer_dataloaders(df_split, classes, taille_batch, augmentation, graine, avec_test):
    """Le chargeur de test n'est créé qu'avec --final-test."""
    transformation_train, transformation_eval = creer_transformations(augmentation)

    generateur = torch.Generator()
    generateur.manual_seed(graine)

    loaders = {}
    loaders["train"] = DataLoader(
        DatasetDechets(df_split[df_split["partie"] == "train"], classes, transformation_train),
        batch_size=taille_batch,
        shuffle=True,
        # Évite un dernier lot de 1 ou 2 images, instable avec BatchNorm.
        drop_last=True,
        num_workers=NUM_WORKERS,
        generator=generateur,
    )
    loaders["val"] = DataLoader(
        DatasetDechets(df_split[df_split["partie"] == "val"], classes, transformation_eval),
        batch_size=taille_batch,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    if avec_test:
        loaders["test"] = DataLoader(
            DatasetDechets(df_split[df_split["partie"] == "test"], classes, transformation_eval),
            batch_size=taille_batch,
            shuffle=False,
            num_workers=NUM_WORKERS,
        )
    return loaders


def calculer_poids_classes(df_train, classes):
    """Poids inversement proportionnels à l'effectif (équivalent de class_weight="balanced")."""
    effectifs = df_train["classe"].value_counts()
    nb_total = len(df_train)
    nb_classes = len(classes)
    poids = [nb_total / (nb_classes * effectifs[c]) for c in classes]
    return torch.tensor(poids, dtype=torch.float32)


def formater_nombre(n):
    return f"{n:,}".replace(",", " ")


def compter_parametres(model):
    """Renvoie (nombre total de paramètres, nombre de paramètres entraînables)."""
    total = sum(p.numel() for p in model.parameters())
    entrainables = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, entrainables


def appliquer_regime(model, couche_finale, regime):
    """frozen : seule la couche finale est entraînable ; finetune et scratch : tout le modèle."""
    if regime == "frozen":
        for p in model.parameters():
            p.requires_grad = False
        for p in couche_finale.parameters():
            p.requires_grad = True
    elif regime in ("finetune", "scratch"):
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Régime inconnu : {regime}")


def mettre_parties_gelees_en_mode_eval(model):
    """Passe en mode eval les modules dont tous les paramètres sont gelés.

    requires_grad=False ne suffit pas : en mode train, les BatchNorm continueraient à
    mettre à jour leurs statistiques et le Dropout (ou le stochastic depth d'EfficientNet)
    resterait actif dans la partie gelée.
    """
    for module in model.modules():
        parametres = list(module.parameters())
        if len(parametres) > 0 and not any(p.requires_grad for p in parametres):
            module.eval()


def entrainer_une_epoque(model, loader, critere, optimiseur, device):
    """Renvoie (perte moyenne, accuracy) sur l'époque."""
    model.train()
    mettre_parties_gelees_en_mode_eval(model)

    somme_pertes = 0.0
    nb_corrects = 0
    nb_images = 0
    for images, etiquettes, _chemins in loader:
        images = images.to(device)
        etiquettes = etiquettes.to(device)

        optimiseur.zero_grad()
        logits = model(images)
        perte = critere(logits, etiquettes)
        perte.backward()
        optimiseur.step()

        somme_pertes += perte.item() * images.size(0)
        nb_corrects += (logits.argmax(dim=1) == etiquettes).sum().item()
        nb_images += images.size(0)

    return somme_pertes / nb_images, nb_corrects / nb_images


def evaluer(model, loader, critere, device):
    """Renvoie la perte moyenne, les classes vraies et prédites, les probabilités et les chemins."""
    model.eval()
    somme_pertes = 0.0
    liste_etiquettes, liste_predictions, liste_probas, liste_chemins = [], [], [], []

    with torch.no_grad():
        for images, etiquettes, chemins in loader:
            images = images.to(device)
            etiquettes = etiquettes.to(device)
            logits = model(images)
            somme_pertes += critere(logits, etiquettes).item() * images.size(0)

            probas = torch.softmax(logits, dim=1)
            liste_probas.append(probas.cpu())
            liste_predictions.append(logits.argmax(dim=1).cpu())
            liste_etiquettes.append(etiquettes.cpu())
            liste_chemins.extend(chemins)

    y_true = torch.cat(liste_etiquettes).numpy()
    return {
        "perte": somme_pertes / len(y_true),
        "y_true": y_true,
        "y_pred": torch.cat(liste_predictions).numpy(),
        "probas": torch.cat(liste_probas).numpy(),
        "chemins": liste_chemins,
    }


def entrainer_avec_arret_anticipe(model, loaders, critere_train, critere_eval, optimiseur,
                                  device, nb_epoques, classes, chemin_checkpoint):
    """Entraîne jusqu'à PATIENCE époques sans amélioration, puis recharge la meilleure époque.

    Renvoie (historique par époque, numéro de la meilleure époque).
    """
    meilleur_score = None
    meilleure_epoque = 0
    epoques_sans_amelioration = 0
    historique = []

    print(f"\nEntraînement : {nb_epoques} époques max, patience {PATIENCE} "
          f"(critère : {CRITERE_ARRET} de validation)")
    for epoque in range(1, nb_epoques + 1):
        debut = time.perf_counter()
        perte_train, acc_train = entrainer_une_epoque(model, loaders["train"], critere_train,
                                                      optimiseur, device)
        resultat_val = evaluer(model, loaders["val"], critere_eval, device)
        metriques_val = calculer_metriques(resultat_val["y_true"], resultat_val["y_pred"], classes)
        duree = time.perf_counter() - debut

        # Score à maximiser dans les deux cas.
        if CRITERE_ARRET == "perte":
            score = -resultat_val["perte"]
        else:
            score = metriques_val["f1_macro"]

        if meilleur_score is None or score > meilleur_score:
            meilleur_score = score
            meilleure_epoque = epoque
            epoques_sans_amelioration = 0
            torch.save(model.state_dict(), chemin_checkpoint)
            remarque = "  *"
        else:
            epoques_sans_amelioration += 1
            remarque = ""

        print(f"Époque {epoque:3d}/{nb_epoques} | "
              f"train : perte {perte_train:.4f}, acc {100 * acc_train:5.1f} % | "
              f"val : perte {resultat_val['perte']:.4f}, acc {100 * metriques_val['accuracy']:5.1f} %, "
              f"F1 macro {metriques_val['f1_macro']:.3f} | {duree:5.1f} s{remarque}")

        historique.append({
            "epoque": epoque,
            "perte_train": perte_train,
            "acc_train": acc_train,
            "perte_val": resultat_val["perte"],
            "acc_val": metriques_val["accuracy"],
            "f1_macro_val": metriques_val["f1_macro"],
            "duree_s": round(duree, 1),
        })

        if epoques_sans_amelioration >= PATIENCE:
            print(f"Arrêt anticipé après {PATIENCE} époques sans amélioration.")
            break

    print(f"Meilleure époque : {meilleure_epoque}")
    model.load_state_dict(torch.load(chemin_checkpoint, map_location=device, weights_only=True))
    return pd.DataFrame(historique), meilleure_epoque


def calculer_metriques(y_true, y_pred, classes):
    """Accuracy, F1 macro, rappel par classe et matrice de confusion."""
    numeros = list(range(len(classes)))
    rappels = recall_score(y_true, y_pred, labels=numeros, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=numeros, average="macro", zero_division=0)),
        "rappel_par_classe": {c: float(r) for c, r in zip(classes, rappels)},
        "matrice_confusion": confusion_matrix(y_true, y_pred, labels=numeros),
    }


def afficher_metriques(metriques, classes, nom_partie):
    print(f"\n--- Résultats sur {nom_partie} ---")
    print(f"Accuracy : {metriques['accuracy']:.4f}")
    print(f"F1 macro : {metriques['f1_macro']:.4f}")
    print("Rappel par classe :")
    for classe in classes:
        print(f"  {classe:<12} {metriques['rappel_par_classe'][classe]:.3f}")
    print("Matrice de confusion (lignes : classe vraie, colonnes : classe prédite) :")
    print(pd.DataFrame(metriques["matrice_confusion"], index=classes, columns=classes))


def enregistrer_resultats(run_id, infos_run, resultats, metriques, classes):
    """Ajoute une ligne à runs.csv et écrit les prédictions image par image.

    Renvoie le chemin du fichier de prédictions.
    """
    ligne = dict(infos_run)
    for partie in resultats:
        m = metriques[partie]
        ligne[f"{partie}_accuracy"] = round(m["accuracy"], 4)
        ligne[f"{partie}_f1_macro"] = round(m["f1_macro"], 4)
        for classe in classes:
            ligne[f"{partie}_rappel_{classe}"] = round(m["rappel_par_classe"][classe], 4)

    nouvelle_ligne = pd.DataFrame([ligne])
    if FICHIER_RUNS.exists():
        tableau = pd.concat([pd.read_csv(FICHIER_RUNS), nouvelle_ligne], ignore_index=True)
    else:
        tableau = nouvelle_ligne
    try:
        tableau.to_csv(FICHIER_RUNS, index=False)
    except PermissionError:
        # Fichier verrouillé, typiquement ouvert dans Excel.
        secours = DOSSIER_RESULTATS / f"runs_secours_{run_id}.csv"
        nouvelle_ligne.to_csv(secours, index=False)
        print(f"Impossible d'écrire {FICHIER_RUNS} ; ligne sauvegardée dans {secours}")

    lignes = []
    for partie in resultats:
        r = resultats[partie]
        for k in range(len(r["y_true"])):
            ligne_image = {
                "chemin": r["chemins"][k],
                "partie": partie,
                "classe_vraie": classes[r["y_true"][k]],
                "classe_predite": classes[r["y_pred"][k]],
                "correct": int(r["y_true"][k] == r["y_pred"][k]),
            }
            for numero, classe in enumerate(classes):
                ligne_image[f"proba_{classe}"] = round(float(r["probas"][k, numero]), 5)
            lignes.append(ligne_image)
    fichier_predictions = DOSSIER_RESULTATS / f"predictions_{run_id}.csv"
    pd.DataFrame(lignes).to_csv(fichier_predictions, index=False)
    return fichier_predictions


def lancer_experience(model, nom_modele, args, couche_finale, lr_backbone, device, classes):
    """Exécute un run complet : données, entraînement, évaluation et sauvegardes.

    lr_backbone s'applique à toutes les couches entraînables autres que couche_finale.
    """
    horodatage = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = (f"{nom_modele}_{args.regime}_seed{args.seed}"
              f"_aug{int(args.augment)}_pond{int(args.ponderation)}_{horodatage}")
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    DOSSIER_CHECKPOINTS.mkdir(exist_ok=True)
    chemin_checkpoint = DOSSIER_CHECKPOINTS / f"{run_id}.pt"

    print("\n" + "=" * 78)
    print(f"RUN : {run_id}")
    print("=" * 78)
    print(f"Modèle : {nom_modele} | régime : {args.regime} | graine : {args.seed}")
    print(f"Augmentation : {'oui' if args.augment else 'non'} | "
          f"pondération des classes : {'oui' if args.ponderation else 'non'}")
    print(f"Époques max : {args.epochs} | patience : {PATIENCE} | taille de lot : {args.batch_size}")
    if args.note:
        print(f"Note : {args.note}")
    if args.final_test:
        print("Évaluation finale sur le jeu de test activée (--final-test)")

    df_split = lire_split()
    loaders = creer_dataloaders(df_split, classes, args.batch_size, args.augment,
                                args.seed, args.final_test)
    df_train = df_split[df_split["partie"] == "train"]
    print(f"\nImages : train {len(loaders['train'].dataset)} | val {len(loaders['val'].dataset)}"
          + (f" | test {len(loaders['test'].dataset)}" if args.final_test else ""))
    print("Images d'entraînement par classe :")
    for classe in classes:
        print(f"  {classe:<12} {int((df_train['classe'] == classe).sum())}")

    model = model.to(device)
    total, entrainables = compter_parametres(model)
    print(f"\nParamètres : {formater_nombre(total)} au total, "
          f"{formater_nombre(entrainables)} entraînables ({100 * entrainables / total:.2f} %)")

    if args.ponderation:
        poids = calculer_poids_classes(df_train, classes)
        print("Poids des classes :")
        for classe, p in zip(classes, poids.tolist()):
            print(f"  {classe:<12} {p:.2f}")
        critere_train = nn.CrossEntropyLoss(weight=poids.to(device))
    else:
        critere_train = nn.CrossEntropyLoss()
    # Perte d'évaluation toujours non pondérée, pour rester comparable entre les runs.
    critere_eval = nn.CrossEntropyLoss()

    # Deux groupes de paramètres : la couche finale (args.lr) et le reste (lr_backbone).
    ids_couche_finale = {id(p) for p in couche_finale.parameters()}
    params_finale = [p for p in model.parameters()
                     if p.requires_grad and id(p) in ids_couche_finale]
    params_autres = [p for p in model.parameters()
                     if p.requires_grad and id(p) not in ids_couche_finale]
    groupes = [{"params": params_finale, "lr": args.lr}]
    if len(params_autres) > 0:
        groupes.append({"params": params_autres, "lr": lr_backbone})
    optimiseur = torch.optim.Adam(groupes)

    nb_finale = sum(p.numel() for p in params_finale)
    nb_autres = sum(p.numel() for p in params_autres)
    print("Optimiseur : Adam")
    print(f"  couche finale  : {formater_nombre(nb_finale)} paramètres, lr {args.lr:g}")
    if len(params_autres) > 0:
        print(f"  autres couches : {formater_nombre(nb_autres)} paramètres, lr {lr_backbone:g}")
    else:
        print("  autres couches : gelées")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    debut = time.perf_counter()
    historique, meilleure_epoque = entrainer_avec_arret_anticipe(
        model, loaders, critere_train, critere_eval, optimiseur, device,
        args.epochs, classes, chemin_checkpoint)
    temps_entrainement = time.perf_counter() - debut
    print(f"Temps d'entraînement : {temps_entrainement:.0f} s")
    if device.type == "cuda":
        memoire_max = torch.cuda.max_memory_allocated() / 1024**3
        print(f"Mémoire GPU maximale : {memoire_max:.2f} Go")

    resultats = {}
    metriques = {}
    resultats["val"] = evaluer(model, loaders["val"], critere_eval, device)
    metriques["val"] = calculer_metriques(resultats["val"]["y_true"], resultats["val"]["y_pred"], classes)
    afficher_metriques(metriques["val"], classes, "la validation")

    if args.final_test:
        resultats["test"] = evaluer(model, loaders["test"], critere_eval, device)
        metriques["test"] = calculer_metriques(resultats["test"]["y_true"],
                                               resultats["test"]["y_pred"], classes)
        afficher_metriques(metriques["test"], classes, "le test")

    infos_run = {
        "run_id": run_id,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "modele": nom_modele,
        "regime": args.regime,
        "graine": args.seed,
        "augmentation": "oui" if args.augment else "non",
        "ponderation": "oui" if args.ponderation else "non",
        "note": args.note,
        "optimiseur": "Adam",
        "lr_couche_finale": args.lr,
        "lr_autres_couches": lr_backbone if len(params_autres) > 0 else None,
        "batch_size": args.batch_size,
        "epoques_max": args.epochs,
        "epoques_effectuees": len(historique),
        "meilleure_epoque": meilleure_epoque,
        "patience": PATIENCE,
        "critere_arret": CRITERE_ARRET,
        "n_params_total": total,
        "n_params_entrainables": entrainables,
        "temps_entrainement_s": round(temps_entrainement, 1),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    fichier_predictions = enregistrer_resultats(run_id, infos_run, resultats, metriques, classes)
    fichier_historique = DOSSIER_RESULTATS / f"historique_{run_id}.csv"
    historique.to_csv(fichier_historique, index=False)

    print("\n" + "=" * 78)
    print(f"Terminé : {run_id}")
    print(f"  Validation : accuracy {metriques['val']['accuracy']:.4f}, "
          f"F1 macro {metriques['val']['f1_macro']:.4f}")
    if args.final_test:
        print(f"  Test       : accuracy {metriques['test']['accuracy']:.4f}, "
              f"F1 macro {metriques['test']['f1_macro']:.4f}")
    print("Fichiers écrits :")
    print(f"  {chemin_checkpoint.relative_to(DOSSIER_PROJET)}")
    print(f"  {FICHIER_RUNS.relative_to(DOSSIER_PROJET)}")
    print(f"  {fichier_predictions.relative_to(DOSSIER_PROJET)}")
    print(f"  {fichier_historique.relative_to(DOSSIER_PROJET)}")
    print("=" * 78)
