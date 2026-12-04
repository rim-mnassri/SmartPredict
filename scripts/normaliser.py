import pandas as pd
from sklearn.preprocessing import StandardScaler

tout = pd.read_csv(r"C:\SmartPredict\resultats\caracteristiques_avec_ensemble.csv", dtype={"gravite": str})

colonnes = [c for c in tout.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]
print("Nombre de caractéristiques :", len(colonnes))

entrainement = tout[tout["ensemble"] == "entrainement"]
test = tout[tout["ensemble"] == "test"]

scaler = StandardScaler()
scaler.fit(entrainement[colonnes])

entrainement_norm = pd.DataFrame(scaler.transform(entrainement[colonnes]), columns=colonnes)
test_norm = pd.DataFrame(scaler.transform(test[colonnes]), columns=colonnes)

print()
print("Entraînement normalisé : moyennes entre",
      round(entrainement_norm.mean().min(), 3), "et", round(entrainement_norm.mean().max(), 3),
      "| écarts-types entre",
      round(entrainement_norm.std(ddof=0).min(), 3), "et", round(entrainement_norm.std(ddof=0).max(), 3))
print()

resume = pd.DataFrame({
    "moyenne_entrainement": entrainement[colonnes].mean(),
    "ecart_type_entrainement": entrainement[colonnes].std(ddof=0),
    "moyenne_test_normalise": test_norm.mean(),
    "ecart_type_test_normalise": test_norm.std(ddof=0),
}).round(3)
print(resume.to_string())