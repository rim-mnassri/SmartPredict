import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

pd.set_option("display.width", 200)

tout = pd.read_csv(r"C:\SmartPredict\resultats\caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
colonnes = [c for c in tout.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]

entrainement = tout[tout["ensemble"] == "entrainement"]
test = tout[tout["ensemble"] == "test"].copy()

derives = []
for charge in [0, 2, 4]:
    groupe = entrainement[entrainement["charge_Nm"] == charge].sort_values("fenetre")
    moitie = len(groupe) // 2
    premiere = groupe.iloc[:moitie][colonnes]
    seconde = groupe.iloc[moitie:][colonnes]
    derives.append(((seconde.mean() - premiere.mean()) / groupe[colonnes].std(ddof=0)).abs())
derive = pd.concat(derives, axis=1).mean(axis=1).sort_values(ascending=False)
print("Dérive moyenne dans l'entraînement (en écarts-types), de la plus instable à la plus stable :")
print(derive.round(2))
print()

resultats = []
for retirees in [0, 2, 4, 6]:
    a_retirer = list(derive.index[:retirees])
    gardees = [c for c in colonnes if c not in a_retirer]

    modele = IsolationForest(n_estimators=100, random_state=42)
    modele.fit(entrainement[gardees])
    seuil = np.percentile(modele.decision_function(entrainement[gardees]), 5)
    test["alerte"] = modele.decision_function(test[gardees]) < seuil

    sain = test[test["etat"] == "Normal"]
    resultats.append({
        "retirees": retirees,
        "gardees": len(gardees),
        "fausses_alertes_%": round(sain["alerte"].mean() * 100, 1),
        "fausses_alertes_4Nm_%": round(sain.loc[sain["charge_Nm"] == 4, "alerte"].mean() * 100, 1),
        "roulements_%": round(test.loc[test["etat"].isin(["BPFI", "BPFO"]), "alerte"].mean() * 100, 1),
        "misalign_%": round(test.loc[test["etat"] == "Misalign", "alerte"].mean() * 100, 1),
        "unbalance_%": round(test.loc[test["etat"] == "Unbalance", "alerte"].mean() * 100, 1),
    })

print("Comparaison (même seuil à 5 % de l'entraînement pour chaque modèle) :")
print(pd.DataFrame(resultats).to_string(index=False))
print()
print("Les 6 plus instables, dans l'ordre :", list(derive.index[:6]))