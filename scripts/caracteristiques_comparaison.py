import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import loadmat
from scipy.stats import kurtosis

dossier = Path(r"C:\SmartPredict\data\vibration")
noms = ["2Nm_Normal", "2Nm_BPFI_30"]

resultats = []
for nom in noms:
    contenu = loadmat(dossier / (nom + ".mat"), squeeze_me=True, struct_as_record=False)
    signal = contenu["Signal"]
    mesures = signal.y_values.values
    pas = signal.x_values.increment

    taille = round(1 / pas)
    nombre = mesures.shape[0] // taille
    fenetres = mesures[:nombre * taille, 0].reshape(nombre, taille)

    maximum_absolu = np.abs(fenetres).max(axis=1)
    rms = np.sqrt((fenetres ** 2).mean(axis=1))

    caracteristiques = pd.DataFrame({
        "fichier": nom,
        "ecart_type": fenetres.std(axis=1),
        "maximum_absolu": maximum_absolu,
        "facteur_crete": maximum_absolu / rms,
        "kurtosis": kurtosis(fenetres, axis=1),
    })
    resultats.append(caracteristiques)
    print(nom, ":", nombre, "fenêtres")

tout = pd.concat(resultats, ignore_index=True)
resume = tout.groupby("fichier").agg(["min", "mean", "max"]).round(3)
print(resume.T.to_string())