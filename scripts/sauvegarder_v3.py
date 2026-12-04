from pathlib import Path
from datetime import datetime
import pandas as pd
import joblib

racine = Path(r"C:\SmartPredict")
paquet = joblib.load(racine / "modeles" / "smartpredict_v2.joblib")
ct = pd.read_csv(racine / "resultats" / "caracteristiques_courant_temp.csv", dtype={"gravite": str})

plages = ct.groupby("charge_Nm")["courant_rms_1"].agg(["min", "max"])
paquet["domaine"] = {
    "courant_min": float(ct["courant_rms_1"].min()),
    "courant_max": float(ct["courant_rms_1"].max()),
    "marge": 0.05,
    "frontiere_0_2": float((plages.loc[0, "max"] + plages.loc[2, "min"]) / 2),
    "frontiere_2_4": float((plages.loc[2, "max"] + plages.loc[4, "min"]) / 2),
}
paquet["temperature"] = {"seuil_absolu": 40.0, "seuil_pente_par_min": 2.0}
paquet["nom"] = "SmartPredict v3 - détection + diagnostic + contrôle de domaine (courant) + température"
paquet["date"] = datetime.now().strftime("%Y-%m-%d %H:%M")

chemin = racine / "modeles" / "smartpredict_v3.joblib"
joblib.dump(paquet, chemin)
print(paquet["nom"])
print("Courant de la phase 1 vu à l'apprentissage :", round(paquet["domaine"]["courant_min"], 3), "à",
      round(paquet["domaine"]["courant_max"], 3), "A (marge ±", paquet["domaine"]["marge"], "A)")
print("Frontières de charge estimée :", round(paquet["domaine"]["frontiere_0_2"], 3), "A (0/2 Nm) et",
      round(paquet["domaine"]["frontiere_2_4"], 3), "A (2/4 Nm)")
print("Température : alerte au-dessus de", paquet["temperature"]["seuil_absolu"], "°C ou de",
      paquet["temperature"]["seuil_pente_par_min"], "°C/min")
print("Fichier :", chemin)