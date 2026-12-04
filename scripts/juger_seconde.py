import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from outils import lire_vibration, caracteristiques_une_seconde

racine = Path(r"C:\SmartPredict")

nom_fichier = "2Nm_Misalign_05.mat"
seconde = 10
if len(sys.argv) == 3:
    nom_fichier = sys.argv[1]
    seconde = int(sys.argv[2])

mesures, pas = lire_vibration(racine / "data" / "vibration" / nom_fichier)
taille = round(1 / pas)
morceau = mesures[seconde * taille:(seconde + 1) * taille, :]
print("Fichier :", nom_fichier, "| seconde :", seconde, "| mesures lues :", morceau.shape)

valeurs = pd.DataFrame([caracteristiques_une_seconde(morceau)])

tableau = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
ligne = tableau[(tableau["fichier"] == nom_fichier) & (tableau["fenetre"] == seconde)]

for nom in ["modele_12", "modele_6"]:
    paquet = joblib.load(racine / "modeles" / (nom + ".joblib"))
    modele = paquet["modele"]
    colonnes = paquet["colonnes"]
    seuil = paquet["seuil"]

    score = modele.decision_function(valeurs[colonnes])[0]
    if score < seuil:
        verdict = "ALERTE"
    else:
        verdict = "normal"
    print(nom, "| score :", round(score, 3), "| seuil :", round(seuil, 3), "|", verdict)

    if len(ligne) == 1:
        ecart = np.abs(valeurs[colonnes].values - ligne[colonnes].values).max()
        print("   écart maximal avec le tableau de la Phase 3 :", ecart)