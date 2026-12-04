from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, balanced_accuracy_score

pd.set_option("display.width", 220)
racine = Path(r"C:\SmartPredict")

ancien = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
fft = pd.read_csv(racine / "resultats" / "caracteristiques_fft.csv", dtype={"gravite": str})
colonnes_fft = [c for c in fft.columns if c.startswith("amp_")]
tout = ancien.merge(fft[["fichier", "fenetre"] + colonnes_fft], on=["fichier", "fenetre"], how="left")

temporelles = [c for c in ancien.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]
colonnes = temporelles + colonnes_fft
classes = ["Normal", "BPFI", "BPFO", "Misalign", "Unbalance"]

print("Secondes par classe :")
print(tout["etat"].value_counts().reindex(classes).to_string())
print()


def evaluer(entrainement, test, titre):
    modele = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
    modele.fit(entrainement[colonnes], entrainement["etat"])
    prediction = modele.predict(test[colonnes])
    matrice = pd.DataFrame(confusion_matrix(test["etat"], prediction, labels=classes),
                           index=["vrai_" + c for c in classes], columns=["predit_" + c for c in classes])
    rappel = (np.diag(matrice.values) / matrice.values.sum(axis=1) * 100).round(1)
    matrice["bien_classes_%"] = rappel
    print(titre)
    print(matrice.to_string())
    print("Exactitude équilibrée :", round(balanced_accuracy_score(test["etat"], prediction) * 100, 1), "%")
    print()
    return modele


nombre_secondes = tout.groupby("fichier")["fenetre"].transform("max") + 1
debut = tout["fenetre"] < (nombre_secondes * 0.7).round()
modele = evaluer(tout[debut], tout[~debut],
                 "TEST 1 : début de chaque fichier pour apprendre, fin de chaque fichier pour tester")

importances = pd.Series(modele.feature_importances_, index=colonnes).sort_values(ascending=False)
print("Les 10 caractéristiques les plus utilisées par la forêt :")
print(importances.head(10).round(3).to_string())
print()

for charge in [0, 2, 4]:
    evaluer(tout[tout["charge_Nm"] != charge], tout[tout["charge_Nm"] == charge],
            "TEST 2 : apprendre sans la charge " + str(charge) + " Nm, tester sur " + str(charge) + " Nm")