from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.ensemble import IsolationForest

racine = Path(r"C:\SmartPredict")
tout = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
colonnes = [c for c in tout.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]
retirees = ["ecart_type_v2", "kurtosis_v1", "ecart_type_v1", "kurtosis_v4", "ecart_type_v3", "kurtosis_v3"]
gardees = [c for c in colonnes if c not in retirees]

entrainement = tout[tout["ensemble"] == "entrainement"]

dossier_modeles = racine / "modeles"
dossier_modeles.mkdir(exist_ok=True)

for nom, liste in [("modele_12", colonnes), ("modele_6", gardees)]:
    modele = IsolationForest(n_estimators=100, random_state=42)
    modele.fit(entrainement[liste])
    seuil = float(np.percentile(modele.decision_function(entrainement[liste]), 5))

    paquet = {
        "modele": modele,
        "colonnes": liste,
        "seuil": seuil,
        "version_sklearn": sklearn.__version__,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "secondes_entrainement": len(entrainement),
    }
    chemin = dossier_modeles / (nom + ".joblib")
    joblib.dump(paquet, chemin)
    print(nom, "| caractéristiques :", len(liste), "| seuil :", round(seuil, 3),
          "| fichier :", chemin.name, "|", round(chemin.stat().st_size / 1024), "Ko")

print("Version de scikit-learn :", sklearn.__version__)