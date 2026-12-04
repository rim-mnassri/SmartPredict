import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

pd.set_option("display.width", 200)

tout = pd.read_csv(r"C:\SmartPredict\resultats\caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
colonnes = [c for c in tout.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]

entrainement = tout[tout["ensemble"] == "entrainement"]

modele = IsolationForest(n_estimators=100, random_state=42)
modele.fit(entrainement[colonnes])

tout["score"] = modele.decision_function(tout[colonnes])
seuil = np.percentile(tout.loc[tout["ensemble"] == "entrainement", "score"], 5)
print("Seuil (5 % de l'entraînement) :", round(float(seuil), 3))
print()

test = tout[tout["ensemble"] == "test"].copy()
test["verite"] = np.where(test["etat"] == "Normal", "sain", "defaut")
test["verdict"] = np.where(test["score"] < seuil, "alerte", "silence")
print("Les quatre cas possibles (test) :")
print(pd.crosstab(test["verite"], test["verdict"]))
print()

sain = tout[tout["etat"] == "Normal"]
tableau = sain.groupby(["charge_Nm", "ensemble"])["score"].agg(["count", "median"]).round(3)
alertes = (sain["score"] < seuil).groupby([sain["charge_Nm"], sain["ensemble"]]).mean() * 100
tableau["pct_alerte"] = alertes.round(1)
print("Sain : score médian et % d'alertes, par charge et par ensemble :")
print(tableau)
print()

print("Décalage entre le début (entraînement) et la fin (test) de chaque fichier sain :")
for charge in [0, 2, 4]:
    groupe = sain[sain["charge_Nm"] == charge]
    debut = groupe[groupe["ensemble"] == "entrainement"][colonnes]
    fin = groupe[groupe["ensemble"] == "test"][colonnes]
    decalage = (fin.mean() - debut.mean()) / debut.std(ddof=0)
    pire = decalage.abs().idxmax()
    print(charge, "Nm | plus grand décalage :", pire, round(float(decalage[pire]), 2),
          "écarts-types | décalage moyen (valeur absolue) :", round(float(decalage.abs().mean()), 2))