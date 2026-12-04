import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import loadmat
from scipy.stats import kurtosis

dossier = Path(r"C:\SmartPredict\data\vibration")
noms = {"sain": "2Nm_Normal", "desequilibre": "2Nm_Unbalalnce_3318mg"}

caracteristiques = {}

for etiquette, nom in noms.items():
    contenu = loadmat(dossier / (nom + ".mat"), squeeze_me=True, struct_as_record=False)
    signal = contenu["Signal"]
    mesures = signal.y_values.values
    pas = signal.x_values.increment
    taille = round(1 / pas)
    nombre = mesures.shape[0] // taille

    for voie in range(4):
        fenetres = mesures[:nombre * taille, voie].reshape(nombre, taille)
        maximum_absolu = np.abs(fenetres).max(axis=1)
        rms = np.sqrt((fenetres ** 2).mean(axis=1))
        caracteristiques[(etiquette, voie + 1)] = {
            "ecart_type": fenetres.std(axis=1),
            "facteur_crete": maximum_absolu / rms,
            "kurtosis": kurtosis(fenetres, axis=1),
        }
    print(nom, ":", nombre, "fenêtres")

lignes = []
for voie in range(1, 5):
    for nom_car in ["ecart_type", "facteur_crete", "kurtosis"]:
        sain = caracteristiques[("sain", voie)][nom_car]
        des = caracteristiques[("desequilibre", voie)][nom_car]
        separes = sain.max() < des.min() or des.max() < sain.min()
        lignes.append({"voie": voie, "caracteristique": nom_car,
                       "sain_min": sain.min(), "sain_max": sain.max(),
                       "des_min": des.min(), "des_max": des.max(),
                       "separes": separes})

tableau = pd.DataFrame(lignes).round(3)
print(tableau.to_string(index=False))