import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

tout = pd.read_csv(r"C:\SmartPredict\resultats\caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
colonnes = [c for c in tout.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]

entrainement = tout[tout["ensemble"] == "entrainement"]
test = tout[tout["ensemble"] == "test"]

modele = IsolationForest(n_estimators=100, random_state=42)
modele.fit(entrainement[colonnes])
print("Modèle entraîné sur", len(entrainement), "secondes et", len(colonnes), "caractéristiques")

scores = modele.decision_function(entrainement[colonnes])
print("Scores de l'entraînement : min", round(scores.min(), 3),
      "| moyenne", round(scores.mean(), 3), "| max", round(scores.max(), 3))
anomalies = int((modele.predict(entrainement[colonnes]) == -1).sum())
print("Secondes d'entraînement jugées anomalies :", anomalies, "sur", len(entrainement))
print()

exemples = [("2Nm_Normal.mat", 100), ("2Nm_BPFI_03.mat", 0), ("2Nm_BPFO_10.mat", 0),
            ("2Nm_Misalign_05.mat", 0), ("2Nm_Unbalalnce_3318mg.mat", 0)]
for fichier, seconde in exemples:
    ligne = tout[(tout["fichier"] == fichier) & (tout["fenetre"] == seconde)]
    score = modele.decision_function(ligne[colonnes])[0]
    if modele.predict(ligne[colonnes])[0] == 1:
        verdict = "normal"
    else:
        verdict = "anomalie"
    print(fichier, "| seconde", seconde, "| score :", round(score, 3), "|", verdict)

scaler = StandardScaler().fit(entrainement[colonnes])
modele_norm = IsolationForest(n_estimators=100, random_state=42)
modele_norm.fit(scaler.transform(entrainement[colonnes]))
ecart = np.abs(modele.decision_function(test[colonnes])
               - modele_norm.decision_function(scaler.transform(test[colonnes]))).max()
print()
print("Écart maximal des scores avec et sans normalisation :", ecart)