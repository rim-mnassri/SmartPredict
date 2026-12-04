from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

pd.set_option("display.width", 200)
racine = Path(r"C:\SmartPredict")

fft = pd.read_csv(racine / "resultats" / "caracteristiques_fft.csv", dtype={"gravite": str})
ancien = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
tout = fft.merge(ancien[["fichier", "fenetre", "ensemble"]], on=["fichier", "fenetre"], how="left")
print("Secondes sans ensemble après la fusion :", int(tout["ensemble"].isna().sum()))

colonnes_1x = ["amp_1x_v1", "amp_1x_v2", "amp_1x_v3", "amp_1x_v4"]

print()
print("Amplitude médiane à 1x (g), par charge et par masse de déséquilibre :")
choix = tout[tout["etat"].isin(["Normal", "Unbalance"])]
mediane = choix.groupby(["charge_Nm", "gravite"])[colonnes_1x].median().round(4)
print(mediane.to_string())

test = tout[tout["ensemble"] == "test"]
sain = test[test["etat"] == "Normal"]

lignes = []
for charge in [0, 2, 4]:
    for etat in ["Unbalance", "Misalign"]:
        defauts = test[(test["etat"] == etat) & (test["charge_Nm"] == charge)]
        sains = sain[sain["charge_Nm"] == charge]
        verite = [1] * len(defauts) + [0] * len(sains)
        ligne = {"charge_Nm": charge, "etat": etat}
        for col in colonnes_1x + ["amp_2x_v1"]:
            valeurs = np.concatenate([defauts[col].values, sains[col].values])
            ligne["auc_" + col.replace("amp_", "")] = round(roc_auc_score(verite, valeurs), 3)
        lignes.append(ligne)

print()
print("AUC d'une seule caractéristique, défaut contre sain de test, à charge égale :")
print("(au-dessus de 0,5 : plus haut dans le défaut ; en dessous : plus haut dans le sain)")
print(pd.DataFrame(lignes).to_string(index=False))