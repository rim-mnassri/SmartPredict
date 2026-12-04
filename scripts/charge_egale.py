import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

pd.set_option("display.width", 200)

tout = pd.read_csv(r"C:\SmartPredict\resultats\caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
colonnes = [c for c in tout.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]
retirees = ["ecart_type_v2", "kurtosis_v1", "ecart_type_v1", "kurtosis_v4", "ecart_type_v3", "kurtosis_v3"]
gardees = [c for c in colonnes if c not in retirees]

entrainement = tout[tout["ensemble"] == "entrainement"]
test = tout[tout["ensemble"] == "test"].copy()

for nom, liste in [("score_12", colonnes), ("score_6", gardees)]:
    modele = IsolationForest(n_estimators=100, random_state=42)
    modele.fit(entrainement[liste])
    test[nom] = modele.decision_function(test[liste])

sain = test[test["etat"] == "Normal"]

print("Score médian (modèle à 12 caractéristiques), par charge :")
mediane = pd.DataFrame({
    "sain_test": sain.groupby("charge_Nm")["score_12"].median(),
    "unbalance": test[test["etat"] == "Unbalance"].groupby("charge_Nm")["score_12"].median(),
    "misalign": test[test["etat"] == "Misalign"].groupby("charge_Nm")["score_12"].median(),
}).round(3)
print(mediane)
print()

lignes = []
for charge in [0, 2, 4]:
    for etat in ["Unbalance", "Misalign"]:
        defauts = test[(test["etat"] == etat) & (test["charge_Nm"] == charge)]
        sains = sain[sain["charge_Nm"] == charge]
        verite = [1] * len(defauts) + [0] * len(sains)
        ligne = {"charge_Nm": charge, "etat": etat,
                 "secondes_defaut": len(defauts), "secondes_saines": len(sains)}
        for nom in ["score_12", "score_6"]:
            scores = np.concatenate([defauts[nom].values, sains[nom].values])
            ligne["auc_" + nom] = round(roc_auc_score(verite, -scores), 3)
        lignes.append(ligne)

print("Séparation défaut contre sain, à charge égale (AUC : 0,5 = aucune, 1,0 = parfaite) :")
print(pd.DataFrame(lignes).to_string(index=False))