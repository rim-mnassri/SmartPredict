import pandas as pd

tout = pd.read_csv(r"C:\SmartPredict\resultats\caracteristiques_vibration.csv", dtype={"gravite": str})

nombre_secondes = tout.groupby("fichier")["fenetre"].transform("max") + 1
seuil = (nombre_secondes * 0.7).round()

tout["ensemble"] = "test"
est_entrainement = (tout["etat"] == "Normal") & (tout["fenetre"] < seuil)
tout.loc[est_entrainement, "ensemble"] = "entrainement"

print(pd.crosstab(tout["etat"], tout["ensemble"]))
print()
sain = tout[tout["etat"] == "Normal"]
print(sain.groupby(["fichier", "ensemble"]).size())

tout.to_csv(r"C:\SmartPredict\resultats\caracteristiques_avec_ensemble.csv", index=False)
print("Forme :", tout.shape)