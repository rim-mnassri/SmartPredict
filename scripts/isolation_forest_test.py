import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

tout = pd.read_csv(r"C:\SmartPredict\resultats\caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
colonnes = [c for c in tout.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]

entrainement = tout[tout["ensemble"] == "entrainement"]
test = tout[tout["ensemble"] == "test"].copy()

modele = IsolationForest(n_estimators=100, random_state=42)
modele.fit(entrainement[colonnes])

scores_entrainement = modele.decision_function(entrainement[colonnes])
test["score"] = modele.decision_function(test[colonnes])

seuils = {
    "seuil_0_defaut": 0.0,
    "seuil_1pct": np.percentile(scores_entrainement, 1),
    "seuil_5pct": np.percentile(scores_entrainement, 5),
}
print("Seuils :", {nom: round(float(valeur), 3) for nom, valeur in seuils.items()})
print()
print("Score médian par état :")
print(test.groupby("etat")["score"].median().round(3))
print()

pourcentages = {}
for nom, seuil in seuils.items():
    alerte = test["score"] < seuil
    pourcentages[nom] = (alerte.groupby(test["etat"]).mean() * 100).round(1)
print("Pourcentage de secondes signalées anomalies, par état :")
print(pd.DataFrame(pourcentages))
print()

sain_test = test[test["etat"] == "Normal"]
par_charge = {}
for nom, seuil in seuils.items():
    alerte = sain_test["score"] < seuil
    par_charge[nom] = (alerte.groupby(sain_test["charge_Nm"]).mean() * 100).round(1)
print("Test sain : pourcentage de fausses alertes, par charge :")
print(pd.DataFrame(par_charge))

donnees = pd.concat([
    pd.DataFrame({"groupe": "Entraînement (sain)", "score": scores_entrainement}),
    pd.DataFrame({"groupe": test["etat"].replace("Normal", "Test sain").values, "score": test["score"].values}),
])
ordre = ["Entraînement (sain)", "Test sain", "BPFI", "BPFO", "Misalign", "Unbalance"]

plt.figure(figsize=(10, 6))
sns.boxplot(data=donnees, x="groupe", y="score", order=ordre)
plt.axhline(0, linestyle="--", color="gray", label="seuil par défaut (0)")
plt.axhline(seuils["seuil_5pct"], linestyle=":", color="red", label="seuil à 5 % de l'entraînement")
plt.ylabel("Score d'Isolation Forest (bas = anomalie)")
plt.xlabel("")
plt.title("Scores selon l'état du moteur")
plt.legend()
plt.tight_layout()
plt.savefig(r"C:\SmartPredict\graphiques\scores_par_etat.png")
plt.show()