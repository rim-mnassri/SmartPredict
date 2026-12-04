from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

pd.set_option("display.width", 220)
racine = Path(r"C:\SmartPredict")

ancien = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
fft = pd.read_csv(racine / "resultats" / "caracteristiques_fft.csv", dtype={"gravite": str})
colonnes_fft = [c for c in fft.columns if c.startswith("amp_")]
tout = ancien.merge(fft[["fichier", "fenetre"] + colonnes_fft], on=["fichier", "fenetre"], how="left")
print("Secondes sans FFT après la fusion :", int(tout[colonnes_fft].isna().any(axis=1).sum()))

temporelles = [c for c in ancien.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]
retirees = ["ecart_type_v2", "kurtosis_v1", "ecart_type_v1", "kurtosis_v4", "ecart_type_v3", "kurtosis_v3"]
stables = [c for c in temporelles if c not in retirees]

entrainement = tout[tout["ensemble"] == "entrainement"]
test = tout[tout["ensemble"] == "test"].copy()

derives = []
for charge in [0, 2, 4]:
    groupe = entrainement[entrainement["charge_Nm"] == charge].sort_values("fenetre")
    moitie = len(groupe) // 2
    premiere = groupe.iloc[:moitie][colonnes_fft]
    seconde = groupe.iloc[moitie:][colonnes_fft]
    derives.append(((seconde.mean() - premiere.mean()) / groupe[colonnes_fft].std(ddof=0)).abs())
print()
print("Dérive des caractéristiques FFT dans l'entraînement (en écarts-types, à comparer à la Phase 4) :")
print(pd.concat(derives, axis=1).mean(axis=1).sort_values(ascending=False).round(2).to_string())

ensembles = {
    "A_12_temporelles": temporelles,
    "B_6_stables": stables,
    "C_12_plus_fft": temporelles + colonnes_fft,
    "D_6_plus_fft": stables + colonnes_fft,
}

bilan = []
aucs = []
for nom, liste in ensembles.items():
    modele = IsolationForest(n_estimators=300, random_state=42)
    modele.fit(entrainement[liste])
    seuil = np.percentile(modele.decision_function(entrainement[liste]), 5)
    test["score"] = modele.decision_function(test[liste])
    test["alerte"] = test["score"] < seuil

    test = test.sort_values(["fichier", "fenetre"])
    test["alerte_3_sur_5"] = test.groupby("fichier")["alerte"].transform(
        lambda x: x.rolling(5, min_periods=1).sum() >= 3)

    sain = test[test["etat"] == "Normal"]
    ligne = {"modele": nom, "nb": len(liste)}
    for regle in ["alerte", "alerte_3_sur_5"]:
        suffixe = "" if regle == "alerte" else " (3/5)"
        ligne["fausses_alertes_%" + suffixe] = round(sain[regle].mean() * 100, 1)
        ligne["fausses_4Nm_%" + suffixe] = round(sain.loc[sain["charge_Nm"] == 4, regle].mean() * 100, 1)
        for etat in ["BPFI", "BPFO", "Misalign", "Unbalance"]:
            ligne[etat + "_%" + suffixe] = round(test.loc[test["etat"] == etat, regle].mean() * 100, 1)
    bilan.append(ligne)

    ligne_auc = {"modele": nom}
    for charge in [0, 2, 4]:
        defauts = test[(test["etat"] == "Unbalance") & (test["charge_Nm"] == charge)]
        sains = sain[sain["charge_Nm"] == charge]
        verite = [1] * len(defauts) + [0] * len(sains)
        scores = np.concatenate([defauts["score"].values, sains["score"].values])
        ligne_auc["auc_unbalance_" + str(charge) + "Nm"] = round(roc_auc_score(verite, -scores), 3)
    aucs.append(ligne_auc)

bilan = pd.DataFrame(bilan).set_index("modele")
print()
print("Bilan seconde par seconde (seuil à 5 % de l'entraînement) :")
print(bilan[[c for c in bilan.columns if "(3/5)" not in c]].to_string())
print()
print("Bilan avec la règle « 3 alertes sur les 5 dernières secondes » :")
print(bilan[[c for c in bilan.columns if "(3/5)" in c]].to_string())
print()
print("AUC du déséquilibre contre le sain de test, à charge égale (à comparer à l'étape 4.7) :")
print(pd.DataFrame(aucs).to_string(index=False))