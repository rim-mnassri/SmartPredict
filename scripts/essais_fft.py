from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

pd.set_option("display.width", 220)
racine = Path(r"C:\SmartPredict")

ancien = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
fft = pd.read_csv(racine / "resultats" / "caracteristiques_fft.csv", dtype={"gravite": str})
colonnes_fft = [c for c in fft.columns if c.startswith("amp_")]
colonnes_1x = [c for c in colonnes_fft if "1x" in c]
tout = ancien.merge(fft[["fichier", "fenetre"] + colonnes_fft], on=["fichier", "fenetre"], how="left")
tout = tout.sort_values(["fichier", "fenetre"]).reset_index(drop=True)

temporelles = [c for c in ancien.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]
retirees = ["ecart_type_v2", "kurtosis_v1", "ecart_type_v1", "kurtosis_v4", "ecart_type_v3", "kurtosis_v3"]
stables = [c for c in temporelles if c not in retirees]

est_entrainement = tout["ensemble"] == "entrainement"
entrainement = tout[est_entrainement]

print("Sain à 4 Nm : décalage des caractéristiques FFT entre l'entraînement et le test (en écarts-types) :")
sain4 = tout[(tout["etat"] == "Normal") & (tout["charge_Nm"] == 4)]
debut = sain4[sain4["ensemble"] == "entrainement"][colonnes_fft]
fin = sain4[sain4["ensemble"] == "test"][colonnes_fft]
print(((fin.mean() - debut.mean()) / debut.std(ddof=0)).round(2).sort_values().to_string())
print()


def alertes_isolation(liste):
    modele = IsolationForest(n_estimators=300, random_state=42)
    modele.fit(entrainement[liste])
    seuil = np.percentile(modele.decision_function(entrainement[liste]), 5)
    return pd.Series(modele.decision_function(tout[liste]) < seuil, index=tout.index)


seuil_1x = np.percentile(entrainement["amp_1x_v1"], 99)
regle_1x = tout["amp_1x_v1"] > seuil_1x
print("Seuil de la règle sur amp_1x_v1 (99 % de l'entraînement) :", round(float(seuil_1x), 4), "g")
print()

variantes = {
    "B_6_stables": alertes_isolation(stables),
    "D_6_plus_8fft": alertes_isolation(stables + colonnes_fft),
    "E_6_plus_4x1x": alertes_isolation(stables + colonnes_1x),
    "F_6_plus_1x_v1": alertes_isolation(stables + ["amp_1x_v1"]),
}
variantes["H_hybride_B_ou_regle"] = variantes["B_6_stables"] | regle_1x

test = tout["ensemble"] == "test"
lignes = []
for nom, alerte in variantes.items():
    alerte_3_5 = alerte.groupby(tout["fichier"]).transform(
        lambda x: x.rolling(5, min_periods=1).sum() >= 3)
    for regle, valeurs in [("1 s", alerte), ("3/5", alerte_3_5)]:
        t = tout[test].assign(a=valeurs[test])
        sain = t[t["etat"] == "Normal"]
        ligne = {"modele": nom, "regle": regle,
                 "fausses_%": round(sain["a"].mean() * 100, 1)}
        for charge in [0, 2, 4]:
            ligne["fausses_" + str(charge) + "Nm_%"] = round(sain.loc[sain["charge_Nm"] == charge, "a"].mean() * 100, 1)
        for etat in ["BPFI", "BPFO", "Misalign", "Unbalance"]:
            ligne[etat + "_%"] = round(t.loc[t["etat"] == etat, "a"].mean() * 100, 1)
        lignes.append(ligne)

print("Bilan sur le test :")
print(pd.DataFrame(lignes).to_string(index=False))