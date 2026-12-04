import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import loadmat
from scipy.stats import kurtosis

dossier = Path(r"C:\SmartPredict\data\vibration")

morceaux_tableau = []
for fichier in sorted(dossier.glob("*.mat")):
    print("Lecture de", fichier.name)
    parties = fichier.stem.split("_")
    charge = int(parties[0].replace("Nm", ""))
    etat = parties[1]
    if etat == "Unbalalnce":
        etat = "Unbalance"
    if len(parties) > 2:
        gravite = parties[2]
    else:
        gravite = "aucune"

    contenu = loadmat(fichier, squeeze_me=True, struct_as_record=False)
    signal = contenu["Signal"]
    mesures = signal.y_values.values
    pas = signal.x_values.increment
    taille = round(1 / pas)
    nombre = mesures.shape[0] // taille

    colonnes = {
        "fichier": fichier.name,
        "charge_Nm": charge,
        "etat": etat,
        "gravite": gravite,
        "fenetre": np.arange(nombre),
    }
    for voie in range(4):
        fenetres = mesures[:nombre * taille, voie].reshape(nombre, taille)
        maximum_absolu = np.abs(fenetres).max(axis=1)
        rms = np.sqrt((fenetres ** 2).mean(axis=1))
        numero = voie + 1
        colonnes["ecart_type_v" + str(numero)] = fenetres.std(axis=1)
        colonnes["facteur_crete_v" + str(numero)] = maximum_absolu / rms
        colonnes["kurtosis_v" + str(numero)] = kurtosis(fenetres, axis=1)

    morceaux_tableau.append(pd.DataFrame(colonnes))

tout = pd.concat(morceaux_tableau, ignore_index=True)
tout.to_csv(r"C:\SmartPredict\resultats\caracteristiques_vibration.csv", index=False)

print("Forme du tableau :", tout.shape)
print(tout["etat"].value_counts())
print("Valeurs manquantes au total :", int(tout.isna().sum().sum()))
print(tout.head(3).to_string())