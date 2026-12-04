import pandas as pd

tout = pd.read_csv(r"C:\SmartPredict\resultats\caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
colonnes = [c for c in tout.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]

entrainement = tout[tout["ensemble"] == "entrainement"].copy()

groupes = entrainement.groupby("fichier")[colonnes]
moyennes = groupes.transform("mean")
ecarts = groupes.transform(lambda s: s.std(ddof=0))
z = (entrainement[colonnes] - moyennes) / ecarts
extremes = z.abs()

print("Secondes d'entraînement :", len(entrainement))
print("Valeurs au-delà de 3 écarts-types :", int((extremes > 3).sum().sum()), "sur", extremes.size)
print("Valeurs au-delà de 4 écarts-types :", int((extremes > 4).sum().sum()))
print()
print("Secondes avec au moins 3 caractéristiques au-delà de 3 :", int(((extremes > 3).sum(axis=1) >= 3).sum()))
print()

resume = pd.DataFrame({
    "fichier": entrainement["fichier"],
    "fenetre": entrainement["fenetre"],
    "pire_ecart": extremes.max(axis=1).round(2),
    "caracteristique": extremes.idxmax(axis=1),
})
print(resume.sort_values("pire_ecart", ascending=False).head(10).to_string(index=False))