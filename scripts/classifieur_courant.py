from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

pd.set_option("display.width", 220)
racine = Path(r"C:\SmartPredict")

ancien = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
fft = pd.read_csv(racine / "resultats" / "caracteristiques_fft.csv", dtype={"gravite": str})
ct = pd.read_csv(racine / "resultats" / "caracteristiques_courant_temp.csv", dtype={"gravite": str})
colonnes_fft = [c for c in fft.columns if c.startswith("amp_")]
colonnes_ct = [c for c in ct.columns if c.startswith(("courant_", "temperature_"))]
tout = (ancien.merge(fft[["fichier", "fenetre"] + colonnes_fft], on=["fichier", "fenetre"])
              .merge(ct[["fichier", "fenetre"] + colonnes_ct], on=["fichier", "fenetre"]))

temporelles = [c for c in ancien.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]
vibration = temporelles + colonnes_fft
temperatures = [c for c in colonnes_ct if c.startswith("temperature_")]
variantes = {
    "V : vibration seule": vibration,
    "V+C : vibration + courant": vibration + ["courant_rms_1"],
    "V+C+T : vibration + courant + température": vibration + ["courant_rms_1"] + temperatures,
}
classes = [c for c in ["Normal", "BPFI", "BPFO", "Misalign", "Unbalance"] if c in set(tout["etat"])]
print("Secondes communes aux trois tableaux :", len(tout), "| classes :", classes)
print()

nombre_secondes = tout.groupby("fichier")["fenetre"].transform("max") + 1
debut = tout["fenetre"] < (nombre_secondes * 0.7).round()
decoupages = {"test 1 (fin de fichier)": (debut, ~debut)}
for charge in [0, 2, 4]:
    sans = tout["charge_Nm"] != charge
    decoupages["test 2 (" + str(charge) + " Nm jamais vue)"] = (sans, ~sans)

lignes = []
for nom_variante, colonnes in variantes.items():
    for nom_decoupage, (apprendre, tester) in decoupages.items():
        modele = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
        modele.fit(tout.loc[apprendre, colonnes], tout.loc[apprendre, "etat"])
        prediction = modele.predict(tout.loc[tester, colonnes])
        verite = tout.loc[tester, "etat"].values
        ligne = {"variante": nom_variante, "decoupage": nom_decoupage,
                 "exactitude_equilibree_%": round(balanced_accuracy_score(verite, prediction) * 100, 1)}
        for c in classes:
            ligne[c + "_%"] = round(float((prediction[verite == c] == c).mean() * 100), 1)
        lignes.append(ligne)

tableau = pd.DataFrame(lignes)
for nom_decoupage in decoupages:
    print(nom_decoupage)
    print(tableau[tableau["decoupage"] == nom_decoupage].drop(columns="decoupage").to_string(index=False))
    print()

modele = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
modele.fit(tout.loc[debut, variantes["V+C+T : vibration + courant + température"]], tout.loc[debut, "etat"])
importances = pd.Series(modele.feature_importances_, index=variantes["V+C+T : vibration + courant + température"])
print("Importance du courant et des températures dans la variante V+C+T (test 1) :")
print(importances[["courant_rms_1"] + temperatures].round(3).to_string())
print("Rang du courant :", int(importances.rank(ascending=False)["courant_rms_1"]), "sur", len(importances))