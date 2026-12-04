from pathlib import Path
import numpy as np
import pandas as pd
from outils import lire_vibration, spectre_une_seconde, decrire_fichier, amplitude_bande

racine = Path(r"C:\SmartPredict")
dossier = racine / "data" / "vibration"
f_rot = 50.0

lignes = []
for fichier in sorted(dossier.glob("*.mat")):
    print("Lecture de", fichier.name)
    charge, etat, gravite = decrire_fichier(fichier.name)
    mesures, pas = lire_vibration(fichier)
    taille = round(1 / pas)
    nombre = mesures.shape[0] // taille

    for s in range(nombre):
        ligne = {"fichier": fichier.name, "charge_Nm": charge, "etat": etat,
                 "gravite": gravite, "fenetre": s}
        for voie in range(4):
            morceau = mesures[s * taille:(s + 1) * taille, voie]
            frequences, amplitude = spectre_une_seconde(morceau, pas)
            numero = str(voie + 1)
            ligne["amp_1x_v" + numero] = amplitude_bande(frequences, amplitude, f_rot)
            ligne["amp_2x_v" + numero] = amplitude_bande(frequences, amplitude, 2 * f_rot)
        lignes.append(ligne)

fft = pd.DataFrame(lignes)
fft.to_csv(racine / "resultats" / "caracteristiques_fft.csv", index=False)
print()
print("Forme du tableau :", fft.shape)
print("Valeurs manquantes :", int(fft.isna().sum().sum()))