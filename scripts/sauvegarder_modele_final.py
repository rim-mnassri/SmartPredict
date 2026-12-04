from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.ensemble import IsolationForest

racine = Path(r"C:\SmartPredict")
ancien = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
fft = pd.read_csv(racine / "resultats" / "caracteristiques_fft.csv", dtype={"gravite": str})
colonnes_fft = [c for c in fft.columns if c.startswith("amp_")]
tout = ancien.merge(fft[["fichier", "fenetre"] + colonnes_fft], on=["fichier", "fenetre"], how="left")

stables = ["facteur_crete_v1", "facteur_crete_v2", "kurtosis_v2",
           "facteur_crete_v3", "ecart_type_v4", "facteur_crete_v4"]
entrainement = tout[tout["ensemble"] == "entrainement"]

modele = IsolationForest(n_estimators=300, random_state=42)
modele.fit(entrainement[stables])
seuil = float(np.percentile(modele.decision_function(entrainement[stables]), 5))
regle_seuil = float(np.percentile(entrainement["amp_1x_v1"], 99))

paquet = {
    "nom": "SmartPredict v1 - hybride (Isolation Forest + règle 1x)",
    "modele": modele,
    "colonnes": stables,
    "seuil": seuil,
    "regle_colonne": "amp_1x_v1",
    "regle_seuil": regle_seuil,
    "f_rot": 50.0,
    "persistance": (3, 5),
    "noms_voies": {"v1": "palier A, x", "v2": "palier A, y", "v3": "palier B, x", "v4": "palier B, y"},
    "version_sklearn": sklearn.__version__,
    "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "secondes_entrainement": len(entrainement),
}

dossier = racine / "modeles"
dossier.mkdir(exist_ok=True)
chemin = dossier / "smartpredict_v1.joblib"
joblib.dump(paquet, chemin)

print(paquet["nom"])
print("Caractéristiques du modèle :", stables)
print("Seuil du modèle :", round(seuil, 3), "| seuil de la règle :", round(regle_seuil, 4), "g")
print("Fichier :", chemin, "|", round(chemin.stat().st_size / 1024), "Ko")