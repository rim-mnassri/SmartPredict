from pathlib import Path
import pandas as pd
import joblib
from outils import lire_vibration, Surveillant

racine = Path(r"C:\SmartPredict")
paquet = joblib.load(racine / "modeles" / "smartpredict_v2.joblib")
fichiers = ["2Nm_Normal.mat", "4Nm_Normal.mat", "0Nm_BPFI_03.mat", "4Nm_BPFO_30.mat",
            "2Nm_Misalign_01.mat", "0Nm_Unbalance_0583mg.mat", "4Nm_Unbalance_3318mg.mat"]

for nom in fichiers:
    mesures, pas = lire_vibration(racine / "data" / "vibration" / nom)
    taille = round(1 / pas)
    nombre = mesures.shape[0] // taille
    debut_test = round(nombre * 0.7)
    surveillant = Surveillant(paquet)
    diagnostics = []
    for s in range(nombre):
        valeurs, jugement = surveillant.analyser(mesures[s * taille:(s + 1) * taille, :], pas)
        if s >= debut_test:
            diagnostics.append(jugement["diagnostic"] if jugement["diagnostic"] else "(pas d'alerte)")
    print(nom, "| secondes de test :", len(diagnostics))
    print(pd.Series(diagnostics).value_counts().to_string())
    print()