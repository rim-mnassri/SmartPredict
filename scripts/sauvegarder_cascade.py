from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.ensemble import IsolationForest, RandomForestClassifier

racine = Path(r"C:\SmartPredict")
ancien = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
fft = pd.read_csv(racine / "resultats" / "caracteristiques_fft.csv", dtype={"gravite": str})
colonnes_fft = [c for c in fft.columns if c.startswith("amp_")]
tout = ancien.merge(fft[["fichier", "fenetre"] + colonnes_fft], on=["fichier", "fenetre"], how="left")
temporelles = [c for c in ancien.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]

stables = ["facteur_crete_v1", "facteur_crete_v2", "kurtosis_v2",
           "facteur_crete_v3", "ecart_type_v4", "facteur_crete_v4"]
entrainement = tout[tout["ensemble"] == "entrainement"]
detecteur = IsolationForest(n_estimators=300, random_state=42)
detecteur.fit(entrainement[stables])
seuil = float(np.percentile(detecteur.decision_function(entrainement[stables]), 5))
regle_seuil = float(np.percentile(entrainement["amp_1x_v1"], 99))

colonnes_classifieur = temporelles + colonnes_fft
nombre_secondes = tout.groupby("fichier")["fenetre"].transform("max") + 1
debut = tout["fenetre"] < (nombre_secondes * 0.7).round()
classifieur = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=1)
classifieur.fit(tout.loc[debut, colonnes_classifieur], tout.loc[debut, "etat"])

paquet = {
    "nom": "SmartPredict v2 - détection hybride + diagnostic Random Forest",
    "modele": detecteur,
    "colonnes": stables,
    "seuil": seuil,
    "regle_colonne": "amp_1x_v1",
    "regle_seuil": regle_seuil,
    "f_rot": 50.0,
    "persistance": (3, 5),
    "classifieur": classifieur,
    "colonnes_classifieur": colonnes_classifieur,
    "seuil_confiance": 0.8,
    "noms_defauts": {"Normal": "aucun défaut connu", "BPFI": "roulement, bague intérieure",
                     "BPFO": "roulement, bague extérieure", "Misalign": "désalignement",
                     "Unbalance": "déséquilibre"},
    "noms_voies": {"v1": "palier A, x", "v2": "palier A, y", "v3": "palier B, x", "v4": "palier B, y"},
    "domaine_valide": "charges de 0 à 4 Nm, 3010 tr/min",
    "version_sklearn": sklearn.__version__,
    "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
}

chemin = racine / "modeles" / "smartpredict_v2.joblib"
joblib.dump(paquet, chemin)
print(paquet["nom"])
print("Détecteur : seuil", round(seuil, 3), "| règle 1x :", round(regle_seuil, 4), "g")
print("Classifieur : appris sur", int(debut.sum()), "secondes (début de chaque fichier) |",
      len(colonnes_classifieur), "caractéristiques | classes :", list(classifieur.classes_))
print("Seuil de confiance :", paquet["seuil_confiance"])
print("Fichier :", chemin, "|", round(chemin.stat().st_size / 1024), "Ko")